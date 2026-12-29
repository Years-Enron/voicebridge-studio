#!/usr/bin/env python3
"""VoiceBridge Studio — Production Seed-VC Real-Time & Studio Zero-Shot Engine.

Powered by Apache-2.0 Seed-VC (Whisper-small semantic encoder + CAM++ speaker encoder
+ U-ViT Flow-Matching DiT + NVIDIA BigVGAN v2), integrated natively with VoiceBridge Studio's
line-based stdin IPC & JSON telemetry protocol (100% compatible with `avb_host`).

Modes:
  --mode wav       : Zero-shot WAV conversion (studio full-context or --streaming-sim)
  --mode benchmark : Real-time streaming chunk latency benchmark (prints [BENCH] line)
  --mode live --ipc: Real-time microphone -> virtual mic/speaker streaming with SOLA + VAD + live tuning
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Optional, Tuple

warnings.simplefilter("ignore")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
VENDOR_DIR = SCRIPT_DIR / "seed_vc_vendor"

def _resolve_cache_dir() -> Path:
    cwd_cache = Path.cwd() / "models" / "seed_vc" / "checkpoints"
    if cwd_cache.exists():
        return cwd_cache
    repo_cache = REPO_ROOT / "models" / "seed_vc" / "checkpoints"
    if repo_cache.exists():
        return repo_cache
    return cwd_cache

DEFAULT_CACHE_DIR = _resolve_cache_dir()
DEFAULT_HF_CACHE = DEFAULT_CACHE_DIR / "hf_cache"
os.environ.setdefault("HF_HUB_CACHE", str(DEFAULT_HF_CACHE))

if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
import yaml
from scipy.signal import resample_poly


def _pick_device(req: str = "auto") -> torch.device:
    r = (req or "auto").strip().lower()
    if r == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if r == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if r == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if r == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def _compute_rms_dbfs(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))
    return float(max(-120.0, 20.0 * math.log10(max(rms, 1e-6))))


def _soft_limit_gain(x: np.ndarray, gain_db: float = 0.0, ceiling: float = 0.96) -> np.ndarray:
    g = float(10.0 ** (gain_db / 20.0))
    c = float(max(0.1, min(1.0, ceiling)))
    y = np.nan_to_num(x, nan=0.0, posinf=c, neginf=-c).astype(np.float32) * g
    return (c * np.tanh(y / c)).astype(np.float32)


def _resample_np(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or x.size == 0:
        return x.astype(np.float32, copy=False)
    g = math.gcd(int(src_sr), int(dst_sr))
    return resample_poly(x, int(dst_sr) // g, int(src_sr) // g).astype(np.float32)


class SolaCrossfaderPy:
    """Normalized cross-correlation SOLA stitcher with constant-power Hann^2 crossfade."""

    def __init__(self, overlap_samples: int, search_samples: int) -> None:
        self.overlap = max(64, int(overlap_samples))
        self.search = max(0, int(search_samples))
        t = np.linspace(0.0, 1.0, self.overlap, dtype=np.float32)
        self.fade_in = np.square(np.sin(0.5 * math.pi * t)).astype(np.float32)
        self.fade_out = np.square(np.cos(0.5 * math.pi * t)).astype(np.float32)
        self.prev_tail = np.zeros(self.overlap, dtype=np.float32)
        self.has_prev = False

    def reset(self) -> None:
        self.prev_tail.fill(0.0)
        self.has_prev = False

    def stitch(self, candidate: np.ndarray, hop_samples: int) -> np.ndarray:
        need = hop_samples + self.overlap
        if candidate.size < need:
            pad = np.zeros(need - candidate.size, dtype=np.float32)
            candidate = np.concatenate([candidate, pad])
        max_lag = min(self.search, max(0, candidate.size - need))
        best_lag = 0
        if self.has_prev and max_lag > 0:
            prev_energy = float(np.dot(self.prev_tail, self.prev_tail))
            if prev_energy > 1e-8:
                best_score = -1e9
                step = 2 if max_lag > 128 else 1
                for lag in range(0, max_lag + 1, step):
                    seg = candidate[lag : lag + self.overlap]
                    e = float(np.dot(seg, seg))
                    if e > 1e-8:
                        score = float(np.dot(self.prev_tail, seg)) / math.sqrt(prev_energy * e + 1e-12)
                        if score > best_score:
                            best_score = score
                            best_lag = lag
        aligned = candidate[best_lag:]
        out = aligned[:hop_samples].copy()
        if self.has_prev:
            blend = min(self.overlap, hop_samples)
            out[:blend] = self.prev_tail[:blend] * self.fade_out[:blend] + aligned[:blend] * self.fade_in[:blend]
        else:
            self.has_prev = True
        self.prev_tail = aligned[hop_samples : hop_samples + self.overlap].copy()
        return out


class SeedVcRuntime:
    """Self-contained Seed-VC (Whisper-small + CAM++ + U-ViT DiT + BigVGAN v2) runtime."""

    def __init__(self, device_req: str = "auto", fp16: bool = True) -> None:
        self.device = _pick_device(device_req)
        self.fp16 = bool(fp16 and self.device.type in {"cuda", "mps"})
        self.model = None
        self.semantic_fn = None
        self.vocoder_fn = None
        self.campplus_model = None
        self.to_mel = None
        self.sr = 22050
        self.hop_length = 256
        self.ref_lock = threading.Lock()
        self.ref_path_loaded: str = ""
        self.ref_max_sec: float = 0.0
        self.prompt_condition: Optional[torch.Tensor] = None
        self.mel2: Optional[torch.Tensor] = None
        self.style2: Optional[torch.Tensor] = None

    def _download_cached(self, repo_id: str, filename: str) -> str:
        from huggingface_hub import hf_hub_download

        DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        # Try offline cache first for instant zero-network startup
        try:
            return hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                cache_dir=str(DEFAULT_CACHE_DIR),
                local_files_only=True,
            )
        except Exception:
            return hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                cache_dir=str(DEFAULT_CACHE_DIR),
            )

    def load(self) -> None:
        from modules.audio import mel_spectrogram
        from modules.bigvgan import bigvgan
        from modules.campplus.DTDNN import CAMPPlus
        from modules.commons import build_model, load_checkpoint, recursive_munch
        from transformers import AutoFeatureExtractor, WhisperModel

        dit_ckpt = self._download_cached(
            "Plachta/Seed-VC", "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth"
        )
        dit_cfg = self._download_cached(
            "Plachta/Seed-VC", "config_dit_mel_seed_uvit_whisper_small_wavenet.yml"
        )
        config = yaml.safe_load(open(dit_cfg, "r", encoding="utf-8"))
        model_params = recursive_munch(config["model_params"])
        model_params.dit_type = "DiT"
        model = build_model(model_params, stage="DiT")
        self.sr = int(config["preprocess_params"]["sr"])
        self.hop_length = int(config["preprocess_params"]["spect_params"]["hop_length"])
        model, _, _, _ = load_checkpoint(
            model, None, dit_ckpt, load_only_params=True, ignore_modules=[], is_distributed=False
        )
        for key in model:
            model[key].eval()
            model[key].to(self.device)
        model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
        self.model = model

        # CAM++ speaker encoder (local bundled or HF cache)
        local_camp_cwd = Path.cwd() / "models" / "seed_vc" / "campplus_cn_common.bin"
        local_camp_repo = REPO_ROOT / "models" / "seed_vc" / "campplus_cn_common.bin"
        local_camp = local_camp_cwd if local_camp_cwd.exists() else local_camp_repo
        camp_ckpt = str(local_camp) if local_camp.exists() else self._download_cached(
            "funasr/campplus", "campplus_cn_common.bin"
        )
        campplus = CAMPPlus(feat_dim=80, embedding_size=192)
        campplus.load_state_dict(torch.load(camp_ckpt, map_location="cpu", weights_only=False))
        campplus.eval().to(self.device)
        self.campplus_model = campplus

        # BigVGAN v2 22.05 kHz vocoder
        bigvgan_name = model_params.vocoder.name
        try:
            bv = bigvgan.BigVGAN.from_pretrained(bigvgan_name, use_cuda_kernel=False, local_files_only=True)
        except Exception:
            bv = bigvgan.BigVGAN.from_pretrained(bigvgan_name, use_cuda_kernel=False)
        bv.remove_weight_norm()
        self.vocoder_fn = bv.eval().to(self.device)

        # Whisper-small encoder (semantic tokens, zero male vocal-tract leakage)
        whisper_name = model_params.speech_tokenizer.name
        try:
            w_model = WhisperModel.from_pretrained(
                whisper_name, torch_dtype=torch.float16 if self.fp16 else torch.float32, local_files_only=True
            ).to(self.device)
            w_fe = AutoFeatureExtractor.from_pretrained(whisper_name, local_files_only=True)
        except Exception:
            w_model = WhisperModel.from_pretrained(
                whisper_name, torch_dtype=torch.float16 if self.fp16 else torch.float32
            ).to(self.device)
            w_fe = AutoFeatureExtractor.from_pretrained(whisper_name)
        del w_model.decoder
        w_model.eval()
        dev = self.device
        use_fp16 = self.fp16

        def _semantic_fn(waves_16k: torch.Tensor) -> torch.Tensor:
            ori = w_fe(
                [waves_16k.squeeze(0).detach().cpu().numpy()],
                return_tensors="pt",
                return_attention_mask=True,
                sampling_rate=16000,
            )
            feats = w_model._mask_input_features(ori.input_features, attention_mask=ori.attention_mask).to(dev)
            if use_fp16:
                feats = feats.half()
            with torch.no_grad():
                enc_out = w_model.encoder(feats, head_mask=None, output_attentions=False, output_hidden_states=False, return_dict=True)
            s = enc_out.last_hidden_state.to(torch.float32)
            s = s[:, : waves_16k.size(-1) // 320 + 1]
            return s

        self.semantic_fn = _semantic_fn
        mel_args = {
            "n_fft": config["preprocess_params"]["spect_params"]["n_fft"],
            "num_mels": config["preprocess_params"]["spect_params"]["n_mels"],
            "sampling_rate": self.sr,
            "hop_size": self.hop_length,
            "win_size": config["preprocess_params"]["spect_params"]["win_length"],
            "fmin": config["preprocess_params"]["spect_params"]["fmin"],
            "fmax": None if config["preprocess_params"]["spect_params"]["fmax"] == "None" else config["preprocess_params"]["spect_params"]["fmax"],
            "center": False,
        }
        self.to_mel = lambda x: mel_spectrogram(x, **mel_args)

    @torch.no_grad()
    def set_reference_wav(self, ref_wav_path: Path, max_prompt_sec: float = 4.0) -> None:
        resolved = str(ref_wav_path.resolve())
        with self.ref_lock:
            if resolved == self.ref_path_loaded and abs(max_prompt_sec - self.ref_max_sec) < 0.05:
                return
            wav, sr_in = sf.read(resolved, dtype="float32")
            if wav.ndim > 1:
                wav = np.mean(wav, axis=1).astype(np.float32)
            wav_sr = _resample_np(wav, int(sr_in), self.sr)
            max_samples = int(self.sr * max_prompt_sec)
            if wav_sr.size > max_samples:
                wav_sr = wav_sr[:max_samples]
            peak = float(np.max(np.abs(wav_sr))) if wav_sr.size else 0.0
            if peak > 1e-4:
                wav_sr = (wav_sr / peak * 0.92).astype(np.float32)

            ref_t = torch.from_numpy(wav_sr).to(self.device)
            ref_16k = torchaudio.functional.resample(ref_t, self.sr, 16000)
            s_ori = self.semantic_fn(ref_16k.unsqueeze(0))
            feat2 = torchaudio.compliance.kaldi.fbank(
                ref_16k.unsqueeze(0).cpu(), num_mel_bins=80, dither=0, sample_frequency=16000
            ).to(self.device)
            feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
            style2 = self.campplus_model(feat2.unsqueeze(0))
            mel2 = self.to_mel(ref_t.unsqueeze(0).cpu()).to(self.device)
            target2_lengths = torch.LongTensor([mel2.size(2)]).to(self.device)
            prompt_cond = self.model.length_regulator(s_ori, ylens=target2_lengths, n_quantizers=3, f0=None)[0]

            self.prompt_condition = prompt_cond
            self.mel2 = mel2
            self.style2 = style2
            self.ref_path_loaded = resolved
            self.ref_max_sec = max_prompt_sec

    def _sync_device(self) -> None:
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()

    @torch.no_grad()
    def infer_stream_block(
        self,
        audio_16k_np: np.ndarray,
        skip_head_f50: int,
        return_len_f50: int,
        skip_tail_f50: int,
        ce_dit_diff_sec: float = 0.8,
        diffusion_steps: int = 6,
        cfg_rate: float = 0.7,
    ) -> np.ndarray:
        """Exact official Seed-VC low-latency streaming block inference."""
        with self.ref_lock:
            prompt_cond = self.prompt_condition
            mel2 = self.mel2
            style2 = self.style2
        if prompt_cond is None or mel2 is None or style2 is None:
            raise RuntimeError("Reference voice not loaded. Call set_reference_wav first.")

        waves_16k = torch.from_numpy(audio_16k_np).to(self.device).unsqueeze(0)
        s_alt = self.semantic_fn(waves_16k)
        ce_diff_f50 = min(int(ce_dit_diff_sec * 50), max(0, s_alt.size(1) - (return_len_f50 + skip_tail_f50 + 4)))
        s_alt = s_alt[:, ce_diff_f50:]
        active_f50 = max(4, (skip_head_f50 + return_len_f50 + skip_tail_f50) - ce_diff_f50)
        target_len_mel = max(4, int(round(active_f50 / 50.0 * self.sr / self.hop_length)))
        cond = self.model.length_regulator(
            s_alt, ylens=torch.LongTensor([target_len_mel]).to(self.device), n_quantizers=3, f0=None
        )[0]
        cat_cond = torch.cat([prompt_cond, cond], dim=1)
        ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.float16)
            if self.fp16
            else torch.no_grad()
        )
        with ctx:
            vc_target = self.model.cfm.inference(
                cat_cond,
                torch.LongTensor([cat_cond.size(1)]).to(self.device),
                mel2,
                style2,
                None,
                n_timesteps=max(2, int(diffusion_steps)),
                inference_cfg_rate=float(cfg_rate),
            )
            vc_target = vc_target[:, :, mel2.size(-1) :]
        out_len = int(round(return_len_f50 * self.sr / 50.0))
        tail_len = int(round(skip_tail_f50 * self.sr / 50.0))
        # Slice Mel to only needed trailing frames + 8-frame left receptive-field margin before BigVGAN
        need_mel = int(math.ceil((out_len + tail_len) / float(self.hop_length))) + 8
        vc_slice = vc_target[:, :, -need_mel:] if vc_target.size(-1) > need_mel else vc_target
        vc_wave = self.vocoder_fn(vc_slice.float()).squeeze()

        wav_np = vc_wave.detach().float().cpu().numpy()
        if tail_len > 0 and wav_np.size > out_len + tail_len:
            return wav_np[-out_len - tail_len : -tail_len].astype(np.float32)
        if wav_np.size >= out_len:
            return wav_np[-out_len:].astype(np.float32)
        return np.pad(wav_np, (0, out_len - wav_np.size)).astype(np.float32)

    @torch.no_grad()
    def convert_full_wav(
        self,
        wav_48k: np.ndarray,
        diffusion_steps: int = 10,
        cfg_rate: float = 0.7,
        dry_wet: float = 1.0,
        gain_db: float = 0.0,
    ) -> np.ndarray:
        """Full-context studio-grade zero-shot conversion (chunked at 22s max if very long)."""
        with self.ref_lock:
            prompt_cond = self.prompt_condition
            mel2 = self.mel2
            style2 = self.style2
        if prompt_cond is None or mel2 is None or style2 is None:
            raise RuntimeError("Reference voice not loaded.")

        wav_16k = _resample_np(wav_48k, 48000, 16000)
        max_chunk_16k = 16000 * 20
        out_chunks = []
        for start in range(0, max(1, wav_16k.size), max_chunk_16k):
            chunk_16k = wav_16k[start : start + max_chunk_16k]
            if chunk_16k.size < 1600:
                continue
            x16 = torch.from_numpy(chunk_16k).to(self.device).unsqueeze(0)
            s_alt = self.semantic_fn(x16)
            target_len_mel = max(4, int(round(chunk_16k.size / 16000.0 * self.sr / self.hop_length)))
            cond = self.model.length_regulator(
                s_alt, ylens=torch.LongTensor([target_len_mel]).to(self.device), n_quantizers=3, f0=None
            )[0]
            cat_cond = torch.cat([prompt_cond, cond], dim=1)
            ctx = (
                torch.autocast(device_type=self.device.type, dtype=torch.float16)
                if self.fp16
                else torch.no_grad()
            )
            with ctx:
                vc_target = self.model.cfm.inference(
                    cat_cond,
                    torch.LongTensor([cat_cond.size(1)]).to(self.device),
                    mel2,
                    style2,
                    None,
                    n_timesteps=max(2, int(diffusion_steps)),
                    inference_cfg_rate=float(cfg_rate),
                )
                vc_target = vc_target[:, :, mel2.size(-1) :]
                vc_wave = self.vocoder_fn(vc_target.float()).squeeze()
            out_chunks.append(vc_wave.detach().float().cpu().numpy())

        if not out_chunks:
            return np.zeros_like(wav_48k, dtype=np.float32)
        wet_22k = np.concatenate(out_chunks, axis=0)
        wet_48k = _resample_np(wet_22k, self.sr, 48000)
        if wet_48k.size < wav_48k.size:
            wet_48k = np.pad(wet_48k, (0, wav_48k.size - wet_48k.size))
        else:
            wet_48k = wet_48k[: wav_48k.size]

        # Match natural RMS envelope gently (rms_mix_rate=0.25)
        in_rms = float(np.sqrt(np.mean(np.square(wav_48k, dtype=np.float64)) + 1e-12))
        wet_rms = float(np.sqrt(np.mean(np.square(wet_48k, dtype=np.float64)) + 1e-12))
        if wet_rms > 1e-4 and in_rms > 1e-5:
            scale = float(np.clip((in_rms / wet_rms) ** 0.75, 0.25, 2.5))
            wet_48k = wet_48k * scale

        dw = float(np.clip(dry_wet, 0.0, 1.0))
        mixed = dw * wet_48k + (1.0 - dw) * wav_48k
        return _soft_limit_gain(mixed, gain_db=gain_db, ceiling=0.96)


def _resolve_default_ref(target_ref: Optional[Path]) -> Path:
    if target_ref is not None and target_ref.exists():
        return target_ref
    for root in (REPO_ROOT, Path.cwd()):
        for fname in ("ref_natural_female_zh_48k.wav", "preset_female_zh_48k.wav"):
            cand = root / "assets" / "presets" / fname
            if cand.exists():
                return cand
    raise FileNotFoundError("No Seed-VC target reference WAV found. Specify --target-ref.")


def _run_wav_mode(rt: SeedVcRuntime, args: argparse.Namespace) -> int:
    ref_p = _resolve_default_ref(args.target_ref)
    rt.set_reference_wav(ref_p, max_prompt_sec=2.2 if args.streaming_sim else 6.0)
    wav, sr_in = sf.read(str(args.in_wav), dtype="float32")
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1).astype(np.float32)
    wav_48k = _resample_np(wav, int(sr_in), 48000)

    t0 = time.perf_counter()
    if args.streaming_sim:
        block_s = float(args.block_time)
        hop_48 = int(round(block_s * 48000))
        overlap_48 = int(round(0.05 * 48000))
        search_48 = int(round(0.02 * 48000))
        extra_left_s = 1.2
        extra_right_s = 0.06
        total_win_16 = int(round((extra_left_s + block_s + 0.07 + extra_right_s) * 16000))
        skip_head_f50 = int(round(extra_left_s * 50))
        return_len_f50 = int(round((block_s + 0.07) * 50))
        skip_tail_f50 = int(round(extra_right_s * 50))

        sola = SolaCrossfaderPy(overlap_48, search_48)
        ring_16 = np.zeros(total_win_16, dtype=np.float32)
        out_hops = []
        hop_times = []
        for pos in range(0, wav_48k.size, hop_48):
            blk_48 = wav_48k[pos : pos + hop_48]
            if blk_48.size < hop_48:
                blk_48 = np.pad(blk_48, (0, hop_48 - blk_48.size))
            blk_16 = _resample_np(blk_48, 48000, 16000)
            ring_16 = np.roll(ring_16, -blk_16.size)
            ring_16[-blk_16.size :] = blk_16
            ht0 = time.perf_counter()
            cand_22 = rt.infer_stream_block(
                ring_16,
                skip_head_f50=skip_head_f50,
                return_len_f50=return_len_f50,
                skip_tail_f50=skip_tail_f50,
                ce_dit_diff_sec=0.8,
                diffusion_steps=args.diffusion_steps,
                cfg_rate=args.cfg_rate,
            )
            rt._sync_device()
            hop_times.append((time.perf_counter() - ht0) * 1000.0)
            cand_48 = _resample_np(cand_22, rt.sr, 48000)
            stitched = sola.stitch(cand_48, hop_48)
            dw = float(np.clip(args.dry_wet, 0.0, 1.0))
            mixed = _soft_limit_gain(dw * stitched + (1.0 - dw) * blk_48, gain_db=args.gain)
            out_hops.append(mixed)
        out_48k = np.concatenate(out_hops)[: wav_48k.size]
        wall_ms = (time.perf_counter() - t0) * 1000.0
        avg_hop = float(np.mean(hop_times)) if hop_times else wall_ms
        max_hop = float(np.max(hop_times)) if hop_times else wall_ms
    else:
        out_48k = rt.convert_full_wav(
            wav_48k,
            diffusion_steps=args.diffusion_steps,
            cfg_rate=args.cfg_rate,
            dry_wet=args.dry_wet,
            gain_db=args.gain,
        )
        rt._sync_device()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        avg_hop = wall_ms
        max_hop = wall_ms

    args.out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.out_wav), out_48k, 48000, subtype="PCM_16")
    audio_ms = (wav_48k.size * 1000.0) / 48000.0
    rtf = wall_ms / max(audio_ms, 1.0)
    print(
        f"[WAV_DONE] backend=SeedVC[{rt.device.type}] audio_ms={audio_ms:.0f} "
        f"wall_ms={wall_ms:.2f} rtf={rtf:.4f} avg_hop_ms={avg_hop:.2f} max_hop_ms={max_hop:.2f} "
        f"out='{args.out_wav}'",
        flush=True,
    )
    return 0


def _run_benchmark_mode(rt: SeedVcRuntime, args: argparse.Namespace) -> int:
    ref_p = _resolve_default_ref(args.target_ref)
    rt.set_reference_wav(ref_p, max_prompt_sec=2.2)
    block_s = float(args.block_time)
    hop_budget_ms = block_s * 1000.0
    extra_left_s = 1.2
    extra_right_s = 0.06
    total_win_16 = int(round((extra_left_s + block_s + 0.07 + extra_right_s) * 16000))
    skip_head_f50 = int(round(extra_left_s * 50))
    return_len_f50 = int(round((block_s + 0.07) * 50))
    skip_tail_f50 = int(round(extra_right_s * 50))

    t_axis = np.arange(total_win_16, dtype=np.float32) / 16000.0
    synth = (0.25 * np.sin(2 * math.pi * 160.0 * t_axis) + 0.12 * np.sin(2 * math.pi * 320.0 * t_axis)).astype(np.float32)
    n_hops = max(6, int(args.hops))
    times_ms = []
    for h in range(n_hops):
        t0 = time.perf_counter()
        _ = rt.infer_stream_block(
            synth,
            skip_head_f50=skip_head_f50,
            return_len_f50=return_len_f50,
            skip_tail_f50=skip_tail_f50,
            ce_dit_diff_sec=0.8,
            diffusion_steps=args.diffusion_steps,
            cfg_rate=args.cfg_rate,
        )
        rt._sync_device()
        dt = (time.perf_counter() - t0) * 1000.0
        if h >= 2:
            times_ms.append(dt)

    times_ms.sort()
    avg_ms = float(np.mean(times_ms))
    p95_ms = float(times_ms[int(0.95 * (len(times_ms) - 1))])
    max_ms = float(times_ms[-1])
    rtf = avg_ms / hop_budget_ms
    ok = (p95_ms < hop_budget_ms * 0.95) and (rtf < 1.0)
    print(
        f"[BENCH] backend=SeedVC[{rt.device.type}] hops={n_hops} hop_budget_ms={hop_budget_ms:.1f} "
        f"avg_hop_ms={avg_ms:.3f} p95_hop_ms={p95_ms:.3f} max_hop_ms={max_ms:.3f} "
        f"rtf={rtf:.4f} realtime_verdict={'PASS' if ok else 'OVER_BUDGET'}",
        flush=True,
    )
    return 0 if ok else 1


def _find_sd_device(match: str, is_input: bool) -> Optional[int]:
    if not match or match.lower() == "default":
        return None
    import sounddevice as sd

    m_low = match.lower()
    for idx, d in enumerate(sd.query_devices()):
        ch = d["max_input_channels"] if is_input else d["max_output_channels"]
        if ch > 0 and m_low in str(d["name"]).lower():
            return idx
    return None


def _run_live_ipc_mode(rt: SeedVcRuntime, args: argparse.Namespace) -> int:
    import sounddevice as sd

    ref_p = _resolve_default_ref(args.target_ref)
    rt.set_reference_wav(ref_p, max_prompt_sec=2.2)

    state = {
        "dry_wet": float(args.dry_wet),
        "gain_db": float(args.gain),
        "bypass": False,
        "steps": int(args.diffusion_steps),
        "cfg_rate": float(args.cfg_rate),
        "pitch": float(args.pitch),
        "formant": float(args.formant),
        "reset_req": False,
        "stop": False,
    }
    state_lock = threading.Lock()

    def _stdin_loop() -> None:
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            cmd = parts[0].upper()
            val = parts[1].strip() if len(parts) > 1 else ""
            if cmd == "QUIT":
                with state_lock:
                    state["stop"] = True
                break
            elif cmd == "RESET":
                with state_lock:
                    state["reset_req"] = True
            elif cmd == "SET_BYPASS":
                with state_lock:
                    state["bypass"] = val in {"1", "true", "True"}
            elif cmd == "SET_DRYWET":
                with state_lock:
                    state["dry_wet"] = float(val)
            elif cmd == "SET_GAIN":
                with state_lock:
                    state["gain_db"] = float(val)
            elif cmd == "SET_PITCH":
                with state_lock:
                    state["pitch"] = float(val)
            elif cmd == "SET_FORMANT":
                with state_lock:
                    state["formant"] = float(val)
            elif cmd == "SET_STEPS":
                with state_lock:
                    state["steps"] = max(2, min(35, int(float(val))))
            elif cmd == "SET_TARGET_REF" and val:
                p = Path(val)
                if p.exists():
                    try:
                        rt.set_reference_wav(p, max_prompt_sec=3.0)
                    except Exception:
                        pass

    threading.Thread(target=_stdin_loop, daemon=True).start()

    sr_io = 48000
    block_s = float(args.block_time)
    hop_48 = int(round(block_s * sr_io))
    io_blk = 480
    overlap_48 = int(round(0.05 * sr_io))
    search_48 = int(round(0.02 * sr_io))
    extra_left_s = 1.2
    extra_right_s = 0.06
    total_win_16 = int(round((extra_left_s + block_s + 0.07 + extra_right_s) * 16000))
    skip_head_f50 = int(round(extra_left_s * 50))
    return_len_f50 = int(round((block_s + 0.07) * 50))
    skip_tail_f50 = int(round(extra_right_s * 50))

    in_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=64)
    out_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=64)
    out_buf = np.zeros(0, dtype=np.float32)
    overruns = 0
    underruns = 0

    def _callback(indata, outdata, frames, _time_info, _status) -> None:
        nonlocal out_buf, overruns, underruns
        mono = indata[:, 0].copy() if indata.ndim > 1 else indata.copy()
        try:
            in_q.put_nowait(mono)
        except queue.Full:
            overruns += 1
        while out_buf.size < frames:
            try:
                nxt = out_q.get_nowait()
                out_buf = np.concatenate([out_buf, nxt])
            except queue.Empty:
                underruns += 1
                out_buf = np.concatenate([out_buf, np.zeros(frames - out_buf.size, dtype=np.float32)])
                break
        chunk = out_buf[:frames]
        out_buf = out_buf[frames:]
        if outdata.ndim > 1:
            for ch in range(outdata.shape[1]):
                outdata[:, ch] = chunk
        else:
            outdata[:] = chunk

    in_dev = _find_sd_device(args.input_device, True)
    out_dev = _find_sd_device(args.output_device, False)
    sola = SolaCrossfaderPy(overlap_48, search_48)
    ring_16 = np.zeros(total_win_16, dtype=np.float32)
    acc_in = np.zeros(0, dtype=np.float32)
    hops = 0
    vad_skipped = 0
    avg_hop_ms = 0.0
    max_hop_ms = 0.0
    hangover_hops = 0

    print(json.dumps({"type": "ready", "backend": f"SeedVC[{rt.device.type}]"}), flush=True)

    with sd.Stream(
        samplerate=sr_io,
        blocksize=io_blk,
        dtype="float32",
        channels=(1, 1),
        device=(in_dev, out_dev),
        callback=_callback,
    ):
        while True:
            with state_lock:
                if state["stop"]:
                    break
                if state["reset_req"]:
                    sola.reset()
                    ring_16.fill(0.0)
                    state["reset_req"] = False
                bypass = state["bypass"]
                dw = state["dry_wet"]
                gain_db = state["gain_db"]
                steps = state["steps"]
                cfg_rate = state["cfg_rate"]
                pitch_v = state["pitch"]
                formant_v = state["formant"]

            try:
                blk = in_q.get(timeout=0.05)
            except queue.Empty:
                continue
            acc_in = np.concatenate([acc_in, blk])
            if acc_in.size < hop_48:
                continue
            hop_48_in = acc_in[:hop_48]
            acc_in = acc_in[hop_48:]
            hops += 1
            in_db = _compute_rms_dbfs(hop_48_in)

            blk_16 = _resample_np(hop_48_in, sr_io, 16000)
            ring_16 = np.roll(ring_16, -blk_16.size)
            ring_16[-blk_16.size :] = blk_16

            if bypass:
                out_hop = _soft_limit_gain(hop_48_in, gain_db=gain_db)
                vad_active = True
            else:
                if in_db >= -48.0:
                    hangover_hops = 2
                    vad_active = True
                elif hangover_hops > 0:
                    hangover_hops -= 1
                    vad_active = True
                else:
                    vad_active = False

                if not vad_active:
                    vad_skipped += 1
                    sola.reset()
                    out_hop = np.zeros(hop_48, dtype=np.float32)
                else:
                    t0 = time.perf_counter()
                    cand_22 = rt.infer_stream_block(
                        ring_16,
                        skip_head_f50=skip_head_f50,
                        return_len_f50=return_len_f50,
                        skip_tail_f50=skip_tail_f50,
                        ce_dit_diff_sec=0.8,
                        diffusion_steps=steps,
                        cfg_rate=cfg_rate,
                    )
                    rt._sync_device()
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    active_n = max(1, hops - vad_skipped)
                    avg_hop_ms += (dt_ms - avg_hop_ms) / active_n
                    max_hop_ms = max(max_hop_ms, dt_ms)
                    cand_48 = _resample_np(cand_22, rt.sr, sr_io)
                    stitched = sola.stitch(cand_48, hop_48)
                    out_hop = _soft_limit_gain(dw * stitched + (1.0 - dw) * hop_48_in, gain_db=gain_db)

            try:
                out_q.put_nowait(out_hop)
            except queue.Full:
                overruns += 1

            tel = {
                "type": "telemetry",
                "hops": hops,
                "vad_skipped": vad_skipped,
                "vad_active": vad_active,
                "in_dbfs": round(in_db, 2),
                "out_dbfs": round(_compute_rms_dbfs(out_hop), 2),
                "avg_hop_ms": round(avg_hop_ms, 2),
                "max_hop_ms": round(max_hop_ms, 2),
                "rtf": round(avg_hop_ms / (block_s * 1000.0), 4),
                "overruns": overruns,
                "underruns": underruns,
                "pitch": pitch_v,
                "formant": formant_v,
                "dry_wet": dw,
                "gain_db": gain_db,
                "bypass": bypass,
            }
            print(json.dumps(tel), flush=True)

    print(json.dumps({"type": "stopped"}), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="VoiceBridge Studio Seed-VC Real-Time & Studio Engine")
    parser.add_argument("--mode", choices=["wav", "benchmark", "live"], default="wav")
    parser.add_argument("--in-wav", type=Path, default=None)
    parser.add_argument("--out-wav", type=Path, default=None)
    parser.add_argument("--target-ref", type=Path, default=None, help="5-15s clean reference WAV of target human voice")
    parser.add_argument("--diffusion-steps", type=int, default=10, help="6-10 for real-time, 15-25 for studio")
    parser.add_argument("--cfg-rate", type=float, default=0.7)
    parser.add_argument("--block-time", type=float, default=0.0, help="Streaming hop duration in seconds (0 = auto: 0.25s CUDA, 0.55s MPS/CPU)")
    parser.add_argument("--hops", type=int, default=8, help="Benchmark hops count")
    parser.add_argument("--streaming-sim", action="store_true", help="Simulate real-time SOLA streaming in --mode wav")
    parser.add_argument("--input-device", type=str, default="default")
    parser.add_argument("--output-device", type=str, default="default")
    parser.add_argument("--pitch", type=float, default=0.0)
    parser.add_argument("--formant", type=float, default=0.0)
    parser.add_argument("--dry-wet", type=float, default=1.0)
    parser.add_argument("--gain", type=float, default=0.0)
    parser.add_argument("--denoise", type=float, default=0.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--ipc", action="store_true")
    args = parser.parse_args()

    rt = SeedVcRuntime(device_req=args.device, fp16=True)
    rt.load()
    if args.block_time <= 0.0:
        args.block_time = 0.25 if rt.device.type == "cuda" else 0.55
    if args.mode == "wav":
        if args.in_wav is None or args.out_wav is None:
            print("[ERROR] --mode wav requires --in-wav and --out-wav", file=sys.stderr)
            return 1
        return _run_wav_mode(rt, args)
    if args.mode == "benchmark":
        return _run_benchmark_mode(rt, args)
    return _run_live_ipc_mode(rt, args)


if __name__ == "__main__":
    raise SystemExit(main())
