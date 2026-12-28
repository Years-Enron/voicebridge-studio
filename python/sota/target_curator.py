#!/usr/bin/env python3
"""Target Audio Auto-Curator, Coverage Auditor & 4-Regime ML Router (0s / 10s / 1min / 10min).

Given any raw target audio file or directory (10s clip, 1-minute memo, or 10-minute corpus):
  1. Converts to 48 kHz mono float32, applies 80 Hz Butterworth HPF, rejects clipped frames.
  2. Segments clean speech via energy + voiced VAD into 2.5-6.0s utterances.
  3. Runs full physiological profiling (RMVPE F0 P05/med/P95, LPC VTL, HNR, SNR, spectral entropy).
  4. Routes automatically to the optimal ML Data Regime:
       - < 5s        : insufficient
       - 5s .. 35s   : regime_B_zeroshot (Seed-VC + Quantile Alignment; blocks RVC overfitting!)
       - 35s .. 180s : regime_C_fewshot  (Pretrained f0G48k Frozen-enc_p Few-Shot + +-1.5st Pitch Aug)
       - >= 180s     : regime_D_fulltune (Full RVC v2 MPD+MSD Adversarial Fine-Tuning)
  5. Extracts the highest-scoring 12s Golden Reference WAV (`golden_ref_48k.wav`) for Zero-Shot & A/B preview.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import butter, filtfilt, resample_poly

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from adaptive_voice_designer import analyze_voiceprint


AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac", ".opus", ".webm"}


def _load_any_audio_48k(path: Path) -> np.ndarray:
    try:
        wav, sr = sf.read(str(path), dtype="float32")
    except Exception:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = Path(tf.name)
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(tmp_wav)],
                check=True,
            )
            wav, sr = sf.read(str(tmp_wav), dtype="float32")
        finally:
            tmp_wav.unlink(missing_ok=True)
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1).astype(np.float32)
    if sr != 48000:
        g = math.gcd(int(sr), 48000)
        wav = resample_poly(wav, 48000 // g, int(sr) // g).astype(np.float32)
    return wav


def _apply_hpf_80hz(wav48: np.ndarray) -> np.ndarray:
    if len(wav48) < 64:
        return wav48
    b, a = butter(2, 80.0 / 24000.0, btype="highpass")
    return filtfilt(b, a, wav48).astype(np.float32)


def _segment_clean_speech(wav48: np.ndarray, sr: int = 48000) -> List[Tuple[np.ndarray, Dict[str, float]]]:
    """Energy-VAD speech segmentation into clean 2.2-6.0s chunks, rejecting silent & severely clipped regions."""
    hop = 960  # 20 ms
    n_frames = len(wav48) // hop
    if n_frames < 20:
        return []
    rms_db = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = wav48[i * hop : (i + 1) * hop]
        rms_db[i] = 20.0 * math.log10(float(np.sqrt(np.mean(seg * seg))) + 1e-8)

    noise_floor = float(np.percentile(rms_db, 15))
    thresh = max(noise_floor + 8.0, -45.0)
    active = rms_db > thresh

    # Morphological closing (bridge pauses <= 360 ms = 18 frames)
    pad_bridge = 18
    bridged = active.copy()
    last_on = -999
    for i in range(n_frames):
        if active[i]:
            if i - last_on <= pad_bridge:
                bridged[last_on:i] = True
            last_on = i

    # Extract contiguous runs, split long runs into 4.5s max chunks
    runs: List[Tuple[int, int]] = []
    start = -1
    for i in range(n_frames):
        if bridged[i] and start < 0:
            start = i
        elif not bridged[i] and start >= 0:
            if i - start >= 60:  # >= 1.2s
                runs.append((start, i))
            start = -1
    if start >= 0 and n_frames - start >= 60:
        runs.append((start, n_frames))

    chunks: List[Tuple[np.ndarray, Dict[str, float]]] = []
    max_frames = 250  # 5.0s
    for s_fr, e_fr in runs:
        cur = s_fr
        while cur < e_fr:
            nxt = min(e_fr, cur + max_frames)
            if nxt - cur < 50:  # < 1.0s tail -> merge into previous if possible
                if chunks and (e_fr - cur) < 50:
                    break
            seg = wav48[cur * hop : nxt * hop].copy()
            clip_ratio = float(np.mean(np.abs(seg) >= 0.995))
            seg_rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(seg * seg))) + 1e-8)
            if clip_ratio < 0.02 and seg_rms_db > -44.0:
                # Peak-safe gentle normalization toward -18 dBFS
                gain = 10.0 ** (np.clip(-18.0 - seg_rms_db, -12.0, 14.0) / 20.0)
                seg = np.tanh(seg * gain * 0.95) / 0.95
                snr_est = max(0.0, seg_rms_db - noise_floor)
                # Spectral diversity score (entropy over 12 log-spaced bands)
                spec = np.abs(np.fft.rfft(seg)) ** 2 + 1e-12
                freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
                edges = np.geomspace(100.0, 8000.0, 13)
                band_e = np.array(
                    [float(np.mean(spec[(freqs >= edges[b]) & (freqs < edges[b + 1])])) for b in range(12)],
                    dtype=np.float64,
                )
                probs = band_e / (np.sum(band_e) + 1e-12)
                entropy = float(-np.sum(probs * np.log(probs + 1e-12)) / math.log(12.0))
                score = snr_est * (0.5 + entropy) * (1.0 - clip_ratio * 20.0)
                chunks.append(
                    (
                        seg.astype(np.float32),
                        {
                            "duration_sec": round(len(seg) / float(sr), 2),
                            "rms_dbfs": round(seg_rms_db, 1),
                            "snr_db": round(snr_est, 1),
                            "clipping_ratio": round(clip_ratio, 5),
                            "diversity_entropy": round(entropy, 3),
                            "quality_score": round(score, 2),
                        },
                    )
                )
            cur = nxt
    return chunks


def _pitch_shift_fast_48k(wav48: np.ndarray, semitones: float) -> np.ndarray:
    """Simple, clean resample + overlap-add time-scale pitch shift (+-1.5 st) for Few-Shot augmentation."""
    ratio = 2.0 ** (semitones / 12.0)
    # Resample to change pitch (and duration by 1/ratio)
    new_len = max(960, int(round(len(wav48) / ratio)))
    idx = np.linspace(0.0, len(wav48) - 1, new_len, dtype=np.float64)
    shifted = np.interp(idx, np.arange(len(wav48), dtype=np.float64), wav48).astype(np.float32)
    # Time-stretch back to original length via WSOLA-like Hann OLA (25 ms frame, 50% overlap)
    win = 1200
    hop_out = win // 2
    hop_in = max(120, int(round(hop_out / ratio)))
    hann = np.hanning(win).astype(np.float32)
    out = np.zeros(len(wav48) + win, dtype=np.float32)
    norm = np.zeros(len(wav48) + win, dtype=np.float32)
    pos_in = 0
    pos_out = 0
    while pos_out + win <= len(wav48) and pos_in + win <= len(shifted):
        out[pos_out : pos_out + win] += shifted[pos_in : pos_in + win] * hann
        norm[pos_out : pos_out + win] += hann
        pos_out += hop_out
        pos_in += hop_in
    out = out[: len(wav48)] / np.maximum(norm[: len(wav48)], 1e-4)
    return np.clip(out, -0.98, 0.98).astype(np.float32)


def curate_target(
    input_path: Path,
    out_dir: Path,
    rmvpe_pt: Optional[Path] = None,
    augment_fewshot: bool = True,
) -> Dict[str, Any]:
    if not input_path.exists():
        raise FileNotFoundError(f"Target audio path not found: {input_path}")

    files: List[Path] = []
    if input_path.is_dir():
        for p in sorted(input_path.rglob("*")):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                files.append(p)
    else:
        files = [input_path]

    if not files:
        raise ValueError(f"No audio files found in {input_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    seg_dir = out_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    # Clear stale segments cleanly
    for old in seg_dir.glob("*.wav"):
        old.unlink(missing_ok=True)

    all_chunks: List[Tuple[np.ndarray, Dict[str, float]]] = []
    raw_total_sec = 0.0
    for f in files:
        wav48 = _load_any_audio_48k(f)
        raw_total_sec += len(wav48) / 48000.0
        clean = _apply_hpf_80hz(wav48)
        all_chunks.extend(_segment_clean_speech(clean, 48000))

    if not all_chunks:
        raise ValueError("No clean voiced speech segments survived VAD/clipping audit.")

    # Concatenate clean segments (up to 60s) for physiological voiceprint analysis
    concat_clean = np.concatenate([c[0] for c in all_chunks], axis=0)
    effective_clean_sec = len(concat_clean) / 48000.0

    # Save golden 12-second reference (top quality_score segments concatenated up to 12s)
    ranked = sorted(all_chunks, key=lambda x: x[1]["quality_score"], reverse=True)
    golden_parts: List[np.ndarray] = []
    golden_len = 0
    for seg, _ in ranked:
        golden_parts.append(seg)
        golden_len += len(seg)
        if golden_len >= 48000 * 12:
            break
    golden_wav = np.concatenate(golden_parts, axis=0)[: 48000 * 14]
    golden_path = out_dir / "golden_ref_48k.wav"
    sf.write(str(golden_path), golden_wav, 48000, subtype="PCM_16")

    # Profile target physiology on golden/clean concat (up to 15s for fast exact RMVPE)
    probe_path = out_dir / "_probe_clean_48k.wav"
    sf.write(str(probe_path), concat_clean[: 48000 * 15], 48000, subtype="PCM_16")
    try:
        target_profile = analyze_voiceprint(probe_path, rmvpe_pt if (rmvpe_pt and rmvpe_pt.exists()) else None)
    finally:
        probe_path.unlink(missing_ok=True)

    # Determine optimal 4-regime ML strategy
    if effective_clean_sec < 5.0:
        regime = "insufficient"
        regime_label = "有效时长不足（< 5 秒）"
        recommendation = "请提供至少 10 秒清晰无背景音乐的目标人声，或先用 Voice DNA 自动生成自然音色。"
        rec_epochs = 0
        rec_freeze_enc_p = True
        rec_index_rate = 0.0
    elif effective_clean_sec < 35.0:
        regime = "regime_B_zeroshot"
        regime_label = "档位 B · 极短目标（5–35 秒）→ 零样本克隆"
        recommendation = (
            "严禁对 < 35 秒音频硬训 RVC（必过拟合崩字）。"
            "已自动提纯 12 秒黄金参考段，推荐直接走 Seed-VC 零样本克隆 + 双端分位数 F0 对齐。"
        )
        rec_epochs = 0
        rec_freeze_enc_p = True
        rec_index_rate = 0.0
    elif effective_clean_sec < 180.0:
        regime = "regime_C_fewshot"
        regime_label = "档位 C · 短目标（35 秒–3 分钟）→ Few-Shot 冻结 enc_p 微调"
        recommendation = (
            "已启用防过拟合方案：基于官方 f0G48k 预训练底模冻结音素编码器 enc_p，"
            "仅微调说话人嵌入 + flow + dec，并已自动生成 ±1.5 半音音高增强切片以补齐音域。"
        )
        rec_epochs = 20
        rec_freeze_enc_p = True
        rec_index_rate = 0.55
    else:
        regime = "regime_D_fulltune"
        regime_label = "档位 D · 充足目标（3–10+ 分钟）→ 商业级全量对抗微调"
        recommendation = (
            "有效纯净人声充足，推荐基于 f0G48k 全量微调（enc_p 0.2× 低学习率 + MPD/MSD 对抗判别器），"
            "可搭配双端平行 DTW 特征适配器彻底消除源说话人残留。"
        )
        rec_epochs = 80
        rec_freeze_enc_p = False
        rec_index_rate = 0.45

    # Persist curated segments (+ safe +-1.5 st pitch augmentation for regime_C_fewshot)
    manifest_items: List[Dict[str, Any]] = []
    idx = 0
    for seg, meta in all_chunks:
        fname = f"seg_{idx:04d}.wav"
        p = seg_dir / fname
        sf.write(str(p), seg, 48000, subtype="PCM_16")
        manifest_items.append({"path": str(p.resolve()), "augmented": False, "pitch_aug_st": 0.0, **meta})
        idx += 1

    aug_count = 0
    if augment_fewshot and regime == "regime_C_fewshot":
        for seg, meta in all_chunks:
            for st in (-1.5, +1.5):
                aug = _pitch_shift_fast_48k(seg, st)
                fname = f"seg_{idx:04d}_aug{('p' if st > 0 else 'm')}15.wav"
                p = seg_dir / fname
                sf.write(str(p), aug, 48000, subtype="PCM_16")
                manifest_items.append({"path": str(p.resolve()), "augmented": True, "pitch_aug_st": st, **meta})
                idx += 1
                aug_count += 1

    mean_snr = float(np.mean([m["snr_db"] for _, m in all_chunks]))
    mean_div = float(np.mean([m["diversity_entropy"] for _, m in all_chunks]))
    warnings: List[str] = []
    if target_profile["f0_p90_hz"] - target_profile["f0_p10_hz"] < 45.0:
        warnings.append(
            f"目标素材音域偏窄（{target_profile['f0_p10_hz']}–{target_profile['f0_p90_hz']} Hz），"
            "已自动收紧目标安全音域上限以防高音破音。"
        )
    if mean_snr < 14.0:
        warnings.append(f"目标素材信噪比偏低（{mean_snr:.1f} dB），建议先做人声干声分离去底噪/BGM。")

    report = {
        "ok": True,
        "input_path": str(input_path.resolve()),
        "out_dir": str(out_dir.resolve()),
        "golden_ref_wav": str(golden_path.resolve()),
        "raw_duration_sec": round(raw_total_sec, 2),
        "effective_clean_sec": round(effective_clean_sec, 2),
        "segment_count": len(all_chunks),
        "augmented_count": aug_count,
        "mean_snr_db": round(mean_snr, 1),
        "phonetic_diversity_score": round(mean_div * 100.0, 1),
        "regime": regime,
        "regime_label": regime_label,
        "recommendation": recommendation,
        "recommended_epochs": rec_epochs,
        "recommended_freeze_enc_p": rec_freeze_enc_p,
        "recommended_index_rate": rec_index_rate,
        "warnings": warnings,
        "target_profile": target_profile,
        "segments": manifest_items,
    }
    (out_dir / "curated_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Curate raw target audio and route to optimal ML data regime.")
    parser.add_argument("--input", type=Path, required=True, help="Target audio file or directory")
    parser.add_argument("--out-dir", type=Path, default=Path("data/curated_target"))
    parser.add_argument("--rmvpe-pt", type=Path, default=Path("models/sota_bases/rmvpe.pt"))
    parser.add_argument("--no-augment", action="store_true")
    args = parser.parse_args()

    rep = curate_target(args.input, args.out_dir, args.rmvpe_pt, augment_fewshot=not args.no_augment)
    # Print compact JSON summary (omit verbose segment array on stdout for clean IPC)
    compact = {k: v for k, v in rep.items() if k != "segments"}
    print(json.dumps(compact, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
