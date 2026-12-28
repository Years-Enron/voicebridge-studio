#!/usr/bin/env python3
"""Adaptive Pretrained-Base SOTA RVC v2 Trainer (1-Minute Few-Shot Frozen-enc_p & 10-Minute Full-Tune).

Loads official 48 kHz pretrained `f0G48k.pth` (SynthesizerTrnMs768NSFsid) + ContentVec-768 + RMVPE
and fine-tunes cleanly on Apple Silicon (MPS), NVIDIA RTX 5070 Ti (CUDA sm_120), or CPU:
  - Regime C (35s - 3min, e.g. 1 minute target):
      FREEZES `enc_p.*` (all 6 Transformer layers + phone/pitch embeddings) so unseen phonemes NEVER collapse,
      trains ONLY `emb_g` + `flow` + `dec` with Multi-Res STFT L1 + MPD/MSD GAN + Feature Matching!
  - Regime D (3 - 10+ min target):
      Unfreezes `enc_p.*` at 0.2x differential LR while fine-tuning `emb_g + flow + dec`!

Saves a standard RVC v2 48 kHz `.pth` checkpoint and optionally auto-exports ONNX with fused
source->target alignment adapter straight into the active VoiceBridge config.
"""

from __future__ import annotations

import argparse
import json
import math
import random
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
from discriminators import MultiPeriodDiscriminator, MultiScaleDiscriminator, discriminator_loss, feature_matching_loss, generator_loss
from rmvpe_net import RmvpeNet
from rvc_v2_synth import RvcV2Synthesizer48k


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
        # 1. NVIDIA CUDA or Linux AMD ROCm (HIP builds expose torch.cuda)
        if torch.cuda.is_available():
            return torch.device("cuda")
        # 2. Intel Arc A/B-series & Intel Core Ultra Arc iGPU (PyTorch 2.5+ native XPU)
        if _has_intel_xpu():
            return torch.device("xpu")
        # 3. Windows AMD Radeon / Intel Arc·Iris / Qualcomm Adreno / general NVIDIA via torch-directml
        dml = _try_directml_device()
        if dml is not None:
            return dml
        # 4. Apple Silicon M1/M2/M3/M4 via MPS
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


class MultiResStftLoss(nn.Module):
    """Multi-resolution log-magnitude + linear STFT loss for crisp 48 kHz voice harmonics."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.configs = [(512, 128, 512), (1024, 256, 1024), (2048, 512, 2048)]
        self.windows = [torch.hann_window(w, device=device) for _, _, w in self.configs]

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = torch.tensor(0.0, device=pred.device)
        # Run STFT on CPU when backend lacks complex FFT kernels (Apple MPS & Windows DirectML)
        use_cpu = pred.device.type in {"mps", "privateuseone"}
        p = pred.float().cpu() if use_cpu else pred.float()
        t = target.float().cpu() if use_cpu else target.float()
        for (n_fft, hop, win_len), win in zip(self.configs, self.windows):
            w = win.cpu() if use_cpu else win
            sp = torch.stft(p, n_fft=n_fft, hop_length=hop, win_length=win_len, window=w, return_complex=True).abs() + 1e-6
            st = torch.stft(t, n_fft=n_fft, hop_length=hop, win_length=win_len, window=w, return_complex=True).abs() + 1e-6
            sc = torch.norm(st - sp, p="fro") / (torch.norm(st, p="fro") + 1e-6)
            mag = F.l1_loss(torch.log(sp), torch.log(st))
            loss = loss + (sc + mag).to(pred.device)
        return loss / float(len(self.configs))


def _load_rvc_trainable(base_pth: Path, init_sid: int = 12) -> RvcV2Synthesizer48k:
    """Load official f0G48k.pth WITH weight_norm intact for stable GAN fine-tuning."""
    obj = torch.load(str(base_pth), map_location="cpu", weights_only=False)
    raw_sd: Dict[str, torch.Tensor] = obj.get("weight") or obj.get("model") or obj
    spk_dim = int(raw_sd["emb_g.weight"].shape[0])
    model = RvcV2Synthesizer48k(spk_embed_dim=spk_dim, default_sid=0)
    filtered = {k: v for k, v in raw_sd.items() if not k.startswith("enc_q.")}
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    non_buf = [k for k in missing if k != "custom_g"]
    if non_buf or unexpected:
        raise RuntimeError(f"Base RVC mismatch: missing={non_buf[:6]} unexpected={unexpected[:6]}")
    # Initialize speaker slot 0 from the closest verified VCTK anchor so fine-tuning converges rapidly
    if 0 <= init_sid < spk_dim and init_sid != 0:
        with torch.no_grad():
            model.emb_g.weight[0].copy_(model.emb_g.weight[init_sid])
    return model


def _preextract_features(
    seg_paths: List[Path],
    hubert_pt: Path,
    rmvpe_pt: Path,
    crop_frames: int = 32,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Extract (feats [F, 768], f0 [F], wav48 [F*480]) tuples once before training."""
    hubert = ContentVec768.from_fairseq_checkpoint(hubert_pt)
    rmvpe = RmvpeNet.from_checkpoint(rmvpe_pt)
    samples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    min_samples = crop_frames * 480

    with torch.no_grad():
        for p in seg_paths:
            wav48, sr = sf.read(str(p), dtype="float32")
            if wav48.ndim > 1:
                wav48 = np.mean(wav48, axis=1).astype(np.float32)
            if sr != 48000:
                g = math.gcd(int(sr), 48000)
                wav48 = resample_poly(wav48, 48000 // g, int(sr) // g).astype(np.float32)
            if len(wav48) < min_samples:
                continue
            # Trim to exact multiple of 480 samples (10 ms)
            n_frames = len(wav48) // 480
            wav48 = wav48[: n_frames * 480]
            wav16 = resample_poly(wav48, 1, 3).astype(np.float32)
            x16 = torch.from_numpy(wav16).unsqueeze(0)
            feats = hubert(x16).squeeze(0)  # [F', 768]
            f0 = rmvpe(x16).squeeze(0)      # [F'',]
            f_min = min(feats.shape[0], f0.shape[0], n_frames)
            if f_min < crop_frames:
                continue
            samples.append(
                (
                    feats[:f_min].contiguous(),
                    f0[:f_min].contiguous(),
                    torch.from_numpy(wav48[: f_min * 480]).contiguous(),
                )
            )
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Adaptive SOTA RVC v2 Few-Shot (1min) & Full-Tune (10min) Trainer.")
    parser.add_argument("--curated-dir", type=Path, required=True, help="Directory generated by target_curator.py")
    parser.add_argument("--base-pth", type=Path, default=Path("models/sota_bases/pretrained_v2/f0G48k.pth"))
    parser.add_argument("--hubert-pt", type=Path, default=Path("models/sota_bases/hubert_base.pt"))
    parser.add_argument("--rmvpe-pt", type=Path, default=Path("models/sota_bases/rmvpe.pt"))
    parser.add_argument("--regime", type=str, default="auto", choices=["auto", "fewshot", "fulltune"])
    parser.add_argument("--epochs", type=int, default=0, help="0 = auto from curated_manifest.json")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--crop-frames", type=int, default=32, help="32 frames = 320 ms (15360 samples @ 48 kHz)")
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

    # Determine regime automatically if requested
    regime = args.regime
    if regime == "auto":
        m_reg = manifest.get("regime", "regime_C_fewshot")
        regime = "fulltune" if m_reg == "regime_D_fulltune" else "fewshot"

    freeze_enc_p = regime == "fewshot"
    epochs = args.epochs if args.epochs > 0 else (20 if regime == "fewshot" else 60)

    seg_paths = [Path(item["path"]) for item in manifest.get("segments", []) if Path(item["path"]).exists()]
    if not seg_paths:
        raise RuntimeError(f"No curated segment WAVs found in {args.curated_dir}")

    # Pick closest VCTK anchor by target centroid to warm-start speaker embedding 0
    tgt_centroid = float(manifest.get("target_profile", {}).get("centroid_hz", 1600.0))
    init_sid = 102 if tgt_centroid >= 1750.0 else (7 if tgt_centroid >= 1550.0 else 12)

    device = _pick_device(args.device)
    print(
        f"[TRAIN-RVC] regime={regime} | freeze_enc_p={freeze_enc_p} | segments={len(seg_paths)} "
        f"| epochs={epochs} | init_anchor_sid={init_sid} | device={device} ({_describe_device(device)})",
        flush=True,
    )

    t0 = time.perf_counter()
    dataset = _preextract_features(seg_paths, args.hubert_pt, args.rmvpe_pt, crop_frames=args.crop_frames)
    if not dataset:
        raise RuntimeError("No segments long enough after feature extraction.")
    print(f"[CACHE] Extracted ContentVec-768 + RMVPE for {len(dataset)} clips in {time.perf_counter() - t0:.1f}s", flush=True)

    net_g = _load_rvc_trainable(args.base_pth, init_sid=init_sid).to(device)
    mpd = MultiPeriodDiscriminator().to(device)
    msd = MultiScaleDiscriminator().to(device)
    stft_loss_fn = MultiResStftLoss(device)

    # Configure regime-specific trainable parameters
    if freeze_enc_p:
        for p in net_g.enc_p.parameters():
            p.requires_grad = False
        g_params = [p for p in net_g.parameters() if p.requires_grad]
        opt_g = torch.optim.AdamW(g_params, lr=1.2e-4, betas=(0.8, 0.99), weight_decay=1e-4)
    else:
        opt_g = torch.optim.AdamW(
            [
                {"params": net_g.enc_p.parameters(), "lr": 2.0e-5},
                {"params": list(net_g.emb_g.parameters()) + list(net_g.flow.parameters()) + list(net_g.dec.parameters()), "lr": 1.0e-4},
            ],
            betas=(0.8, 0.99),
            weight_decay=1e-4,
        )
    opt_d = torch.optim.AdamW(
        list(mpd.parameters()) + list(msd.parameters()),
        lr=1.0e-4,
        betas=(0.8, 0.99),
    )

    trainable_n = sum(p.numel() for p in net_g.parameters() if p.requires_grad)
    total_n = sum(p.numel() for p in net_g.parameters())
    print(f"[PARAMS] Trainable G params: {trainable_n / 1e6:.2f}M / {total_n / 1e6:.2f}M", flush=True)

    zero_fmt = torch.zeros(1, device=device, dtype=torch.float32)
    steps_per_epoch = max(1, math.ceil(len(dataset) / max(1, args.batch_size)))
    best_stft = 1e9

    for ep in range(1, epochs + 1):
        net_g.train()
        mpd.train()
        msd.train()
        random.shuffle(dataset)
        ep_stft = 0.0
        ep_g = 0.0
        ep_d = 0.0
        n_batches = 0

        for b_start in range(0, len(dataset), args.batch_size):
            batch = dataset[b_start : b_start + args.batch_size]
            feats_b, f0_b, wav_b = [], [], []
            for feats, f0, wav48 in batch:
                max_off = feats.shape[0] - args.crop_frames
                off = random.randint(0, max_off) if max_off > 0 else 0
                feats_b.append(feats[off : off + args.crop_frames])
                f0_b.append(f0[off : off + args.crop_frames])
                wav_b.append(wav48[off * 480 : (off + args.crop_frames) * 480])

            x_feat = torch.stack(feats_b, dim=0).to(device)
            x_f0 = torch.stack(f0_b, dim=0).to(device)
            y_real = torch.stack(wav_b, dim=0).to(device)  # [B, T48]

            # Forward Generator (speaker_id=0)
            y_fake = net_g(x_feat, x_f0, zero_fmt)  # [B, T48]
            y_real_3d = y_real.unsqueeze(1)
            y_fake_3d = y_fake.unsqueeze(1)

            # 1. Discriminator step (MPD + MSD)
            opt_d.zero_grad(set_to_none=True)
            mpd_r, mpd_f, _, _ = mpd(y_real_3d, y_fake_3d.detach())
            msd_r, msd_f, _, _ = msd(y_real_3d, y_fake_3d.detach())
            loss_d = discriminator_loss(mpd_r, mpd_f) + discriminator_loss(msd_r, msd_f)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(msd.parameters()), 5.0)
            opt_d.step()

            # 2. Generator step (Multi-Res STFT + Feature Matching + Adversarial)
            opt_g.zero_grad(set_to_none=True)
            _, mpd_f_g, fmap_mpd_r, fmap_mpd_g = mpd(y_real_3d, y_fake_3d)
            _, msd_f_g, fmap_msd_r, fmap_msd_g = msd(y_real_3d, y_fake_3d)
            loss_stft = stft_loss_fn(y_fake, y_real)
            loss_fm = feature_matching_loss(fmap_mpd_r, fmap_mpd_g) + feature_matching_loss(fmap_msd_r, fmap_msd_g)
            loss_adv = generator_loss(mpd_f_g) + generator_loss(msd_f_g)
            # Strong spectral anchor keeps few-shot adaptation clean and artifact-free
            loss_g = 20.0 * loss_stft + 2.0 * loss_fm + 1.0 * loss_adv
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(net_g.parameters(), 5.0)
            opt_g.step()

            ep_stft += float(loss_stft.item())
            ep_g += float(loss_g.item())
            ep_d += float(loss_d.item())
            n_batches += 1

        ep_stft /= max(n_batches, 1)
        ep_g /= max(n_batches, 1)
        ep_d /= max(n_batches, 1)
        if ep == 1 or ep % max(1, epochs // 5) == 0 or ep == epochs:
            print(f"[EPOCH {ep:03d}/{epochs:03d}] stft={ep_stft:.4f} | G={ep_g:.4f} | D={ep_d:.4f}", flush=True)
        if ep_stft < best_stft:
            best_stft = ep_stft
            args.out_pth.parent.mkdir(parents=True, exist_ok=True)
            sd_cpu = {k: v.detach().cpu() for k, v in net_g.state_dict().items() if k != "custom_g"}
            torch.save(
                {
                    "weight": sd_cpu,
                    "regime": regime,
                    "freeze_enc_p": freeze_enc_p,
                    "best_stft_loss": round(best_stft, 4),
                    "target_profile": manifest.get("target_profile", {}),
                },
                str(args.out_pth),
            )

    print(f"[DONE] Saved adaptive RVC v2 checkpoint -> {args.out_pth} (best_stft={best_stft:.4f})", flush=True)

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

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
