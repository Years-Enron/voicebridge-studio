#!/usr/bin/env python3
"""Official VITS/RVC v2 48 kHz Adaptive Trainer (with PosteriorEncoder `enc_q` + Pretrained `f0D48k.pth`
+ 45x Log-Mel L1 + KL Divergence + Feature Matching + MPD/MSD LSGAN).

Matches official `RVC-Project` (`configs/v2/48k.json` & `train/train.py`) so fine-tuning NEVER
introduces scratch-discriminator GAN buzz or random-latent vocoder artifacts:
  - Loads BOTH `f0G48k.pth` (including all 103 `enc_q.*` layers!) AND `f0D48k.pth` (165 tensors!).
  - Trains `dec` on CLEAN ground-truth posterior latents `z ~ enc_q(spec, g)` while aligning
    `flow(z, g)` to `enc_p(phone, pitch)` via exact VITS `kl_loss`.
  - Uses official 48 kHz linear spec (`n_fft=2048, hop=480`) + 128-bin Slaney Log-Mel (`45.0 * L1`).
  - Regime C (35s - 3min): freezes `enc_p.*` to preserve phonetic generalization on few-shot targets.
  - Regime D (3 - 10+ min): differential LR (`0.2x` on `enc_p`, `1.0x` on `emb_g + flow + dec + enc_q`).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import resample_poly

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from contentvec_768 import ContentVec768
from discriminators import (
    MultiPeriodDiscriminatorV2,
    discriminator_loss,
    feature_matching_loss,
    generator_loss,
    kl_loss,
)
from rmvpe_net import RmvpeNet
from rvc_v2_synth import PosteriorEncoder48k, RvcV2Synthesizer48k

SR_48K = 48000
N_FFT = 2048
HOP_48K = 480
WIN_LEN = 2048
N_MELS = 128
SEGMENT_FRAMES = 36  # 36 * 480 = 17280 samples (exact official 48k.json segment_size!)


def _try_directml_device() -> Optional[torch.device]:
    try:
        import torch_directml  # type: ignore

        return torch_directml.device()
    except Exception:
        return None


def _has_intel_xpu() -> bool:
    return hasattr(torch, "xpu") and bool(torch.xpu.is_available())


def _pick_device(req: str) -> torch.device:
    req = (req or "auto").strip().lower()
    if req in {"cuda", "rocm"} and torch.cuda.is_available():
        return torch.device("cuda")
    if req == "xpu" and _has_intel_xpu():
        return torch.device("xpu")
    if req in {"dml", "directml"}:
        dml = _try_directml_device()
        if dml is not None:
            return dml
    if req == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if _has_intel_xpu():
            return torch.device("xpu")
        dml = _try_directml_device()
        if dml is not None:
            return dml
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
    return torch.device("cpu")


def _describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        hip_ver = getattr(torch.version, "hip", None)
        name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "GPU"
        return f"AMD ROCm {hip_ver} ({name})" if hip_ver else f"NVIDIA CUDA ({name})"
    if device.type == "xpu":
        name = torch.xpu.get_device_name(0) if _has_intel_xpu() else "Intel GPU"
        return f"Intel XPU ({name})"
    if device.type == "privateuseone":
        return "DirectML GPU (Windows AMD/NVIDIA/Intel/Adreno)"
    if device.type == "mps":
        return "Apple Silicon MPS"
    return "CPU"


def _build_slaney_mel_basis(
    sr: int = SR_48K, n_fft: int = N_FFT, n_mels: int = N_MELS, fmin: float = 0.0, fmax: float = 24000.0
) -> torch.Tensor:
    """Exact librosa Slaney Mel filterbank (zero librosa dependency)."""
    def hz_to_mel(hz: float) -> float:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        if hz >= min_log_hz:
            return min_log_mel + math.log(hz / min_log_hz) / logstep
        return hz / f_sp

    def mel_to_hz(m: float) -> float:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        if m >= min_log_mel:
            return min_log_hz * math.exp(logstep * (m - min_log_mel))
        return f_sp * m

    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = np.array([mel_to_hz(m) for m in mels], dtype=np.float64)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)

    mel_fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = hz[i], hz[i + 1], hz[i + 2]
        up = (fft_freqs - left) / max(center - left, 1e-6)
        down = (right - fft_freqs) / max(right - center, 1e-6)
        enorm = 2.0 / max(right - left, 1e-6)
        mel_fb[i] = np.maximum(0.0, np.minimum(up, down)) * enorm
    return torch.from_numpy(mel_fb)


def _compute_linear_spec(wav: torch.Tensor, hann_win: torch.Tensor) -> torch.Tensor:
    """Exact official RVC v2 linear spectrogram (`center=False` with reflect pad `(2048-480)//2 = 784`)."""
    use_cpu = wav.device.type in {"mps", "privateuseone"}
    w_in = wav.float().cpu() if use_cpu else wav.float()
    win = hann_win.cpu() if use_cpu else hann_win
    pad = (N_FFT - HOP_48K) // 2
    y = F.pad(w_in.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    stft = torch.stft(
        y,
        n_fft=N_FFT,
        hop_length=HOP_48K,
        win_length=WIN_LEN,
        window=win,
        center=False,
        return_complex=True,
    )
    mag = torch.sqrt(stft.real.pow(2) + stft.imag.pow(2) + 1e-6)  # [B, 1025, T]
    return mag.to(wav.device)


def _spec_to_log_mel(spec: torch.Tensor, mel_basis: torch.Tensor) -> torch.Tensor:
    mel = torch.matmul(mel_basis.to(spec.device), spec)
    return torch.log(torch.clamp(mel, min=1e-5))


def _load_rvc_trainable(base_pth: Path, init_sid: int = 12) -> RvcV2Synthesizer48k:
    """Load official f0G48k.pth WITH weight_norm intact for stable VITS/GAN fine-tuning."""
    obj = torch.load(str(base_pth), map_location="cpu", weights_only=False)
    raw_sd: Dict[str, torch.Tensor] = obj.get("weight") or obj.get("model") or obj
    spk_dim = int(raw_sd["emb_g.weight"].shape[0])
    model = RvcV2Synthesizer48k(spk_embed_dim=spk_dim, default_sid=0)
    filtered = {k: v for k, v in raw_sd.items() if not k.startswith("enc_q.")}
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    non_buf = [k for k in missing if k != "custom_g"]
    if non_buf or unexpected:
        raise RuntimeError(f"Base RVC mismatch: missing={non_buf[:6]} unexpected={unexpected[:6]}")
    if 0 <= init_sid < spk_dim and init_sid != 0:
        with torch.no_grad():
            model.emb_g.weight[0].copy_(model.emb_g.weight[init_sid])
    return model


def _preextract_features(
    seg_paths: List[Path],
    hubert_pt: Path,
    rmvpe_pt: Path,
    min_frames: int = 64,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Extract (feats [F, 768], f0 [F], spec [1025, F], wav48 [F*480]) tuples once before training."""
    hubert = ContentVec768.from_fairseq_checkpoint(hubert_pt)
    rmvpe = RmvpeNet.from_checkpoint(rmvpe_pt)
    hann_win = torch.hann_window(WIN_LEN)
    samples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    min_samples = min_frames * HOP_48K

    with torch.no_grad():
        for p in seg_paths:
            wav48, sr = sf.read(str(p), dtype="float32")
            if wav48.ndim > 1:
                wav48 = np.mean(wav48, axis=1).astype(np.float32)
            if sr != SR_48K:
                g = math.gcd(int(sr), SR_48K)
                wav48 = resample_poly(wav48, SR_48K // g, int(sr) // g).astype(np.float32)
            if len(wav48) < min_samples:
                continue
            n_frames = len(wav48) // HOP_48K
            wav48 = wav48[: n_frames * HOP_48K]
            wav16 = resample_poly(wav48, 1, 3).astype(np.float32)
            x16 = torch.from_numpy(wav16).unsqueeze(0)
            feats = hubert(x16).squeeze(0)  # [F', 768]
            f0 = rmvpe(x16).squeeze(0)      # [F'',]
            wav_t = torch.from_numpy(wav48).unsqueeze(0)
            spec = _compute_linear_spec(wav_t, hann_win).squeeze(0)  # [1025, F''']
            f_min = min(feats.shape[0], f0.shape[0], spec.shape[1], n_frames)
            if f_min < min_frames:
                continue
            samples.append(
                (
                    feats[:f_min].contiguous(),
                    f0[:f_min].contiguous(),
                    spec[:, :f_min].contiguous(),
                    torch.from_numpy(wav48[: f_min * HOP_48K]).contiguous(),
                )
            )
    return samples


def _build_and_save_vbidx(
    dataset: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    out_vbidx: Path,
    max_centroids: int = 2048,
) -> int:
    """Build a compact zero-dependency `.vbidx` ContentVec-768 kNN index (50 Hz native frames).

    Uses fast MiniBatch K-Means when > `max_centroids` frames exist so C++20 `FeatureIndex`
    runs exact k=8 inverse-sq-L2 retrieval in < 0.5 ms per hop.
    """
    vecs_50 = [item[0][::2].detach().cpu().numpy() for item in dataset if item[0].shape[0] >= 2]
    if not vecs_50:
        return 0
    bank = np.concatenate(vecs_50, axis=0).astype(np.float32)  # [N, 768]
    n_total, dim = bank.shape
    if n_total > max_centroids:
        rng = np.random.default_rng(42)
        centroids = bank[rng.choice(n_total, max_centroids, replace=False)].copy()
        c_norm2 = np.sum(centroids * centroids, axis=1)
        batch_n = min(4096, n_total)
        for _ in range(12):
            batch = bank[rng.choice(n_total, batch_n, replace=False)]
            d2 = np.sum(batch * batch, axis=1, keepdims=True) + c_norm2[None, :] - 2.0 * (batch @ centroids.T)
            labels = np.argmin(d2, axis=1)
            for ci in np.unique(labels):
                pts = batch[labels == ci]
                centroids[ci] = 0.7 * centroids[ci] + 0.3 * pts.mean(axis=0)
            c_norm2 = np.sum(centroids * centroids, axis=1)
        bank = centroids.astype(np.float32)
    norms_sq = np.sum(bank * bank, axis=1).astype(np.float32)
    n_out = int(bank.shape[0])
    out_vbidx.parent.mkdir(parents=True, exist_ok=True)
    with open(out_vbidx, "wb") as f:
        f.write(b"VBI1")
        f.write(struct.pack("<II", n_out, int(dim)))
        f.write(np.ascontiguousarray(bank, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(norms_sq, dtype="<f4").tobytes())
    return n_out


def main() -> int:
    parser = argparse.ArgumentParser(description="Official VITS/RVC v2 48 kHz Adaptive Trainer (enc_q + f0D48k + 45x Mel + KL).")
    parser.add_argument("--curated-dir", type=Path, required=True, help="Directory generated by target_curator.py")
    parser.add_argument("--base-pth", type=Path, default=Path("models/sota_bases/pretrained_v2/f0G48k.pth"))
    parser.add_argument("--base-d-pth", type=Path, default=Path("models/sota_bases/pretrained_v2/f0D48k.pth"))
    parser.add_argument("--hubert-pt", type=Path, default=Path("models/sota_bases/hubert_base.pt"))
    parser.add_argument("--rmvpe-pt", type=Path, default=Path("models/sota_bases/rmvpe.pt"))
    parser.add_argument("--regime", type=str, default="auto", choices=["auto", "fewshot", "fulltune"])
    parser.add_argument("--epochs", type=int, default=0, help="0 = auto from curated_manifest.json")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--crop-frames", type=int, default=96, help="Context crop frames for enc_p/enc_q/flow (default 96 = 960 ms)")
    parser.add_argument("--segment-frames", type=int, default=SEGMENT_FRAMES, help="Decoder slice frames (official 48k.json = 36 = 17280 samples)")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "rocm", "xpu", "dml", "directml", "mps", "cpu"])
    parser.add_argument("--out-pth", type=Path, default=Path("runs/adaptive_rvc_v2.pth"))
    parser.add_argument("--export-onnx-dir", type=Path, default=None, help="Auto-export ONNX after training")
    parser.add_argument("--alignment-pt", type=Path, default=None, help="Optional alignment_adapter.pt to fuse into ONNX")
    parser.add_argument("--profile-json", type=Path, default=None, help="Optional profile JSON to bind exported ONNX")
    args = parser.parse_args()

    manifest_path = args.curated_dir / "curated_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}. Run target_curator.py first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    regime = args.regime
    if regime == "auto":
        m_reg = manifest.get("regime", "regime_C_fewshot")
        regime = "fulltune" if m_reg == "regime_D_fulltune" else "fewshot"

    freeze_enc_p = regime == "fewshot"
    epochs = args.epochs if args.epochs > 0 else (30 if regime == "fewshot" else 80)

    seg_paths = [Path(item["path"]) for item in manifest.get("segments", []) if Path(item["path"]).exists()]
    if not seg_paths:
        raise RuntimeError(f"No curated segment WAVs found in {args.curated_dir}")

    tgt_centroid = float(manifest.get("target_profile", {}).get("centroid_hz", 1600.0))
    init_sid = 102 if tgt_centroid >= 1750.0 else (7 if tgt_centroid >= 1550.0 else 12)

    device = _pick_device(args.device)
    seg_frames = max(24, min(args.segment_frames, args.crop_frames))
    print(
        f"[TRAIN-VITS] regime={regime} | freeze_enc_p={freeze_enc_p} | segments={len(seg_paths)} "
        f"| epochs={epochs} | crop={args.crop_frames}f -> dec_seg={seg_frames}f | init_sid={init_sid} "
        f"| device={device} ({_describe_device(device)})",
        flush=True,
    )

    t0 = time.perf_counter()
    dataset = _preextract_features(seg_paths, args.hubert_pt, args.rmvpe_pt, min_frames=seg_frames)
    if not dataset:
        raise RuntimeError("No segments long enough after feature extraction.")
    print(f"[CACHE] Extracted ContentVec-768 + RMVPE + 1025-bin Spec for {len(dataset)} clips in {time.perf_counter() - t0:.1f}s", flush=True)

    net_g = _load_rvc_trainable(args.base_pth, init_sid=init_sid).to(device)
    enc_q = PosteriorEncoder48k.from_rvc_checkpoint(args.base_pth).to(device)
    if args.base_d_pth.exists():
        net_d = MultiPeriodDiscriminatorV2.from_pretrained(args.base_d_pth).to(device)
        print(f"[LOAD-D] Loaded official pretrained discriminator {args.base_d_pth} (strict=True, 165 tensors)", flush=True)
    else:
        net_d = MultiPeriodDiscriminatorV2().to(device)
        print(f"[WARN-D] Pretrained {args.base_d_pth} not found — run download_sota_bases.py for best quality!", flush=True)

    mel_basis = _build_slaney_mel_basis().to(device)
    hann_win = torch.hann_window(WIN_LEN, device=device)

    if freeze_enc_p:
        for p in net_g.enc_p.parameters():
            p.requires_grad = False
        g_params = [p for p in net_g.parameters() if p.requires_grad] + list(enc_q.parameters())
        opt_g = torch.optim.AdamW(g_params, lr=1.0e-4, betas=(0.8, 0.99), eps=1e-9)
    else:
        opt_g = torch.optim.AdamW(
            [
                {"params": net_g.enc_p.parameters(), "lr": 2.0e-5},
                {
                    "params": list(net_g.emb_g.parameters())
                    + list(net_g.flow.parameters())
                    + list(net_g.dec.parameters())
                    + list(enc_q.parameters()),
                    "lr": 1.0e-4,
                },
            ],
            betas=(0.8, 0.99),
            eps=1e-9,
        )
    opt_d = torch.optim.AdamW(net_d.parameters(), lr=1.0e-4, betas=(0.8, 0.99), eps=1e-9)
    sched_g = torch.optim.lr_scheduler.ExponentialLR(opt_g, gamma=0.999)
    sched_d = torch.optim.lr_scheduler.ExponentialLR(opt_d, gamma=0.999)

    trainable_n = sum(p.numel() for p in net_g.parameters() if p.requires_grad) + sum(p.numel() for p in enc_q.parameters())
    print(f"[PARAMS] Trainable G+enc_q: {trainable_n / 1e6:.2f}M | D (f0D48k): {sum(p.numel() for p in net_d.parameters()) / 1e6:.2f}M", flush=True)

    sid_zero = torch.zeros(1, device=device, dtype=torch.long)
    best_mel = 1e9

    for ep in range(1, epochs + 1):
        net_g.train()
        enc_q.train()
        net_d.train()
        random.shuffle(dataset)
        ep_mel, ep_kl, ep_fm, ep_g, ep_d = 0.0, 0.0, 0.0, 0.0, 0.0
        n_batches = 0

        for b_start in range(0, len(dataset), args.batch_size):
            batch = dataset[b_start : b_start + args.batch_size]
            min_len_b = min(item[0].shape[0] for item in batch)
            win_f = min(args.crop_frames, min_len_b)
            if win_f < seg_frames:
                continue

            feats_b, f0_b, spec_b, wav_b = [], [], [], []
            for feats, f0, spec, wav48 in batch:
                max_off = feats.shape[0] - win_f
                off = random.randint(0, max_off) if max_off > 0 else 0
                feats_b.append(feats[off : off + win_f])
                f0_b.append(f0[off : off + win_f])
                spec_b.append(spec[:, off : off + win_f])
                wav_b.append(wav48[off * HOP_48K : (off + win_f) * HOP_48K])

            x_feat = torch.stack(feats_b, dim=0).to(device)   # [B, W, 768]
            x_f0 = torch.stack(f0_b, dim=0).to(device)        # [B, W]
            x_spec = torch.stack(spec_b, dim=0).to(device)    # [B, 1025, W]
            y_full = torch.stack(wav_b, dim=0).to(device)     # [B, W*480]

            bsz = x_feat.shape[0]
            g = net_g.emb_g(sid_zero.expand(bsz)).unsqueeze(-1)  # [B, 256, 1]

            # Official VITS forward pass: clean posterior enc_q -> dec(z_slice), flow(z) -> kl_loss(enc_p)
            pitch_coarse = net_g._f0_hz_to_coarse_pitch(x_f0)
            m_p, logs_p = net_g.enc_p(x_feat, pitch_coarse, skip_head=0)
            z, _, logs_q = enc_q(x_spec, g)
            z_p = net_g.flow.forward_train(z, g)

            # Random decoder segment slice (official 48k.json: 36 frames = 17280 samples)
            s_off = random.randint(0, win_f - seg_frames) if win_f > seg_frames else 0
            z_slice = z[:, :, s_off : s_off + seg_frames]
            f0_slice = x_f0[:, s_off : s_off + seg_frames]
            y_real = y_full[:, s_off * HOP_48K : (s_off + seg_frames) * HOP_48K]  # [B, 17280]
            y_mel = _spec_to_log_mel(x_spec[:, :, s_off : s_off + seg_frames], mel_basis)

            y_fake = net_g.dec(z_slice, f0_slice, g)  # [B, 17280]
            y_fake_spec = _compute_linear_spec(y_fake, hann_win)
            y_hat_mel = _spec_to_log_mel(y_fake_spec[:, :, :seg_frames], mel_basis)

            y_real_3d = y_real.unsqueeze(1)
            y_fake_3d = y_fake.unsqueeze(1)

            # 1. Discriminator step (official pretrained f0D48k)
            opt_d.zero_grad(set_to_none=True)
            y_d_r, y_d_g, _, _ = net_d(y_real_3d, y_fake_3d.detach())
            loss_d = discriminator_loss(y_d_r, y_d_g)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(net_d.parameters(), 10.0)
            opt_d.step()

            # 2. Generator + enc_q step (exact official 45*Mel + 1*KL + 2*FM + 1*Adv)
            opt_g.zero_grad(set_to_none=True)
            _, y_d_g_for_g, fmap_r, fmap_g = net_d(y_real_3d, y_fake_3d)
            loss_mel = F.l1_loss(y_mel, y_hat_mel) * 45.0
            loss_kl = kl_loss(z_p, logs_q, m_p, logs_p) * 1.0
            loss_fm = feature_matching_loss(fmap_r, fmap_g)
            loss_adv = generator_loss(y_d_g_for_g)
            loss_g = loss_adv + loss_fm + loss_mel + loss_kl
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(list(net_g.parameters()) + list(enc_q.parameters()), 10.0)
            opt_g.step()

            ep_mel += float(loss_mel.item())
            ep_kl += float(loss_kl.item())
            ep_fm += float(loss_fm.item())
            ep_g += float(loss_g.item())
            ep_d += float(loss_d.item())
            n_batches += 1

        sched_g.step()
        sched_d.step()
        if n_batches == 0:
            continue
        ep_mel /= n_batches
        ep_kl /= n_batches
        ep_fm /= n_batches
        ep_g /= n_batches
        ep_d /= n_batches

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"[EPOCH {ep:03d}/{epochs:03d}] mel45={ep_mel:.3f} | kl={ep_kl:.3f} | fm={ep_fm:.3f} | G={ep_g:.3f} | D={ep_d:.3f}",
                flush=True,
            )
        ep_score = ep_mel + ep_kl
        if ep_score < best_mel or (ep == epochs and ep_score <= best_mel * 1.08):
            best_mel = min(best_mel, ep_score)
            args.out_pth.parent.mkdir(parents=True, exist_ok=True)
            sd_cpu = {k: v.detach().cpu() for k, v in net_g.state_dict().items() if k != "custom_g"}
            for k, v in enc_q.state_dict().items():
                sd_cpu[f"enc_q.{k}"] = v.detach().cpu()
            torch.save(
                {
                    "weight": sd_cpu,
                    "regime": regime,
                    "freeze_enc_p": freeze_enc_p,
                    "best_mel_loss": round(ep_mel, 4),
                    "best_kl_loss": round(ep_kl, 4),
                    "target_profile": manifest.get("target_profile", {}),
                },
                str(args.out_pth),
            )

    print(f"[DONE] Saved official-VITS RVC v2 checkpoint -> {args.out_pth} (best_mel_plus_kl={best_mel:.3f})", flush=True)

    # Always build compact target-speaker ContentVec-768 kNN feature index (`.vbidx`)
    vbidx_path = args.out_pth.with_suffix(".vbidx")
    n_idx = _build_and_save_vbidx(dataset, vbidx_path, max_centroids=2048)
    print(f"[INDEX] Built {n_idx}x768 target-speaker kNN index -> {vbidx_path}", flush=True)

    if args.export_onnx_dir is not None:
        exp_cmd = [
            sys.executable,
            str(SCRIPT_DIR / "export_rvc_v2_onnx.py"),
            "--hubert-pt", str(args.hubert_pt),
            "--rmvpe-pt", str(args.rmvpe_pt),
            "--rvc-pth", str(args.out_pth),
            "--speaker-id", "0",
            "--skip-shared",
            "--out-dir", str(args.export_onnx_dir),
        ]
        if args.alignment_pt is not None and args.alignment_pt.exists():
            exp_cmd.extend(["--alignment-pt", str(args.alignment_pt)])
        if args.profile_json is not None and args.profile_json.exists():
            exp_cmd.extend(["--profile-json", str(args.profile_json)])
        print(f"[AUTO-EXPORT] {' '.join(exp_cmd)}", flush=True)
        subprocess.run(exp_cmd, check=True)
        if vbidx_path.exists():
            dst_idx = args.export_onnx_dir / "feature_index.vbidx"
            dst_idx.write_bytes(vbidx_path.read_bytes())
            print(f"[INDEX] Bundled feature index -> {dst_idx}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
