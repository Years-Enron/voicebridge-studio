#!/usr/bin/env python3
"""User-Adaptive Acoustic Voiceprint Profiler & Natural Timbre Generator (Voice DNA).

Analyzes a 3-10s sample of the user's real voice to measure their physiological baseline:
  - Pitch distribution (RMVPE exact F0 with McLeod autocorrelation fallback)
  - Vocal-tract formants (F1, F2, F3, F4) via order-18 autocorrelation LPC & Levinson-Durbin
  - Estimated Vocal Tract Length (VTL in cm) from Fant's acoustic tube equation
  - Voice quality: HNR (dB), spectral centroid, spectral tilt, speech RMS & room noise floor

Then mathematically synthesizes 7 personalized, natural-sounding voice recipes tailored to
THAT user's exact vocal physiology (zero one-size-fits-all chipmunk/muffled presets!) PLUS
a custom 256-dim RVC v2 manifold speaker blend (`speaker_mix`) from empirically calibrated
VCTK anchors in `vctk_timbre_atlas.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def _load_mono_16k_and_48k(wav_path: Path) -> Tuple[np.ndarray, np.ndarray, int]:
    wav, sr = sf.read(str(wav_path), dtype="float32")
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1).astype(np.float32)
    if len(wav) < int(sr * 0.4):
        raise ValueError(f"Audio too short ({len(wav) / max(sr, 1):.2f}s); need at least 0.5s of speech.")
    if sr == 48000:
        wav48 = wav
        wav16 = resample_poly(wav, 1, 3).astype(np.float32)
    elif sr == 16000:
        wav16 = wav
        wav48 = resample_poly(wav, 3, 1).astype(np.float32)
    else:
        g = math.gcd(int(sr), 16000)
        wav16 = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)
        g48 = math.gcd(int(sr), 48000)
        wav48 = resample_poly(wav, 48000 // g48, int(sr) // g48).astype(np.float32)
    return wav16, wav48, int(sr)


def _extract_f0_mcleod(wav16: np.ndarray, sr: int = 16000) -> Tuple[np.ndarray, float]:
    """Fast McLeod first-peak normalized autocorrelation F0 & HNR estimator (fallback when RMVPE absent)."""
    hop = 160
    win = 1024
    min_lag = int(sr / 520.0)
    max_lag = int(sr / 58.0)
    f0_list: List[float] = []
    hnr_list: List[float] = []
    hann = np.hanning(win).astype(np.float32)
    for start in range(0, len(wav16) - win, hop):
        frame = wav16[start : start + win]
        rms = float(np.sqrt(np.mean(frame * frame)))
        if rms < 0.012:
            f0_list.append(0.0)
            continue
        xw = (frame - np.mean(frame)) * hann
        nfft = 2048
        spec = np.fft.rfft(xw, n=nfft)
        ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[: max_lag + 1]
        if ac[0] <= 1e-8:
            f0_list.append(0.0)
            continue
        norm = ac / ac[0]
        seg = norm[min_lag : max_lag + 1]
        peak_val = float(np.max(seg))
        if peak_val < 0.42:
            f0_list.append(0.0)
            continue
        # First local peak >= 0.85 * global peak avoids subharmonic lock-on
        thresh = 0.85 * peak_val
        chosen = int(np.argmax(seg))
        for idx in range(1, len(seg) - 1):
            if seg[idx] >= thresh and seg[idx] >= seg[idx - 1] and seg[idx] >= seg[idx + 1]:
                chosen = idx
                break
        lag = min_lag + chosen
        f0_list.append(float(sr) / float(lag))
        r_clamped = min(max(peak_val, 0.01), 0.995)
        hnr_list.append(10.0 * math.log10(r_clamped / (1.0 - r_clamped)))
    f0_arr = np.array(f0_list, dtype=np.float32)
    hnr_db = float(np.median(hnr_list)) if hnr_list else 8.0
    return f0_arr, hnr_db


def _extract_f0(wav16: np.ndarray, rmvpe_pt: Optional[Path]) -> Tuple[np.ndarray, float, str]:
    # Always compute fast HNR via autocorrelation; prefer exact RMVPE for F0 when checkpoint exists.
    f0_ac, hnr_db = _extract_f0_mcleod(wav16)
    if rmvpe_pt is not None and rmvpe_pt.exists():
        try:
            import torch
            from rmvpe_net import RmvpeNet

            rmvpe = RmvpeNet.from_checkpoint(rmvpe_pt)
            # Limit to first 12 seconds for fast interactive profiling
            seg = wav16[: 16000 * 12]
            with torch.no_grad():
                f0 = rmvpe(torch.from_numpy(seg).unsqueeze(0)).squeeze(0).numpy().astype(np.float32)
            return f0, hnr_db, "RMVPE-Exact"
        except Exception:
            pass
    return f0_ac, hnr_db, "McLeod-Autocorr"


def _levinson_durbin(r: np.ndarray, order: int) -> np.ndarray:
    a = np.zeros(order + 1, dtype=np.float64)
    a[0] = 1.0
    e = float(r[0])
    if e <= 1e-12:
        return a
    for i in range(1, order + 1):
        acc = float(r[i])
        for j in range(1, i):
            acc += a[j] * float(r[i - j])
        k = -acc / max(e, 1e-12)
        k = max(-0.999, min(0.999, k))
        a_prev = a.copy()
        a[i] = k
        for j in range(1, i):
            a[j] = a_prev[j] + k * a_prev[i - j]
        e *= 1.0 - k * k
        if e <= 1e-12:
            break
    return a


def _estimate_formants_and_vtl(wav16: np.ndarray, f0_100hz: np.ndarray, sr: int = 16000) -> Dict[str, float]:
    """Estimate median F1, F2, F3, F4 (Hz) and Vocal Tract Length (cm) on voiced speech frames."""
    # Pre-emphasis flattens glottal tilt so LPC peaks isolate vocal-tract formants cleanly
    pre = np.append(wav16[0], wav16[1:] - 0.97 * wav16[:-1]).astype(np.float64)
    win_len = 400  # 25 ms @ 16 kHz
    hop = 160
    order = 16  # Canonical 16 kHz LPC order (prevents spurious pole splitting between F3 and F4)
    hann = np.hanning(win_len)

    # Pick voiced frames with good speech energy
    voiced_indices: List[Tuple[float, int]] = []
    n_frames = min(len(f0_100hz), max(0, (len(pre) - win_len) // hop))
    for i in range(n_frames):
        if f0_100hz[i] < 55.0:
            continue
        start = i * hop
        seg = pre[start : start + win_len]
        e = float(np.sqrt(np.mean(seg * seg)))
        if e > 0.008:
            voiced_indices.append((e, start))

    # Sample up to 60 strongest voiced frames evenly for speed (< 30 ms total)
    voiced_indices.sort(reverse=True)
    selected = [s for _, s in voiced_indices[:60]]

    f1s, f2s, f3s, f4s = [], [], [], []
    for start in selected:
        frame = pre[start : start + win_len] * hann
        ac = np.correlate(frame, frame, mode="full")[win_len - 1 : win_len + order]
        if ac[0] <= 1e-10:
            continue
        a = _levinson_durbin(ac, order)
        try:
            roots = np.roots(a)
        except Exception:
            continue
        roots = roots[np.imag(roots) > 1e-6]
        if len(roots) == 0:
            continue
        freqs = np.arctan2(np.imag(roots), np.real(roots)) * (sr / (2.0 * math.pi))
        bws = -0.5 * (sr / (2.0 * math.pi)) * np.log(np.clip(np.abs(roots), 1e-6, 0.9999))
        # Filter genuine vocal-tract resonances (narrow bandwidth, valid speech range)
        valid = [(float(f), float(b)) for f, b in zip(freqs, bws) if 220.0 <= f <= 5200.0 and b < 420.0]
        valid.sort(key=lambda x: x[0])
        fs = [f for f, _ in valid]
        # Band-guided formant assignment avoids F3/F4 pole swapping
        c_f1 = [f for f in fs if 240.0 <= f <= 1000.0]
        c_f2 = [f for f in fs if 900.0 <= f <= 2600.0]
        c_f3 = [f for f in fs if 2100.0 <= f <= 3550.0]
        if c_f1:
            f1s.append(c_f1[0])
        if c_f2:
            f2s.append(c_f2[0])
        if c_f3:
            f3_val = c_f3[0]
            f3s.append(f3_val)
            c_f4 = [f for f in fs if f >= max(3450.0, f3_val + 700.0) and f <= 4900.0]
            if c_f4:
                f4s.append(c_f4[0])

    f1 = float(np.median(f1s)) if f1s else 520.0
    f2 = float(np.median(f2s)) if f2s else 1550.0
    f3 = float(np.median(f3s)) if f3s else 2650.0
    f4 = float(np.median(f4s)) if f4s else min(4800.0, f3 * 1.40)

    # Fant uniform-tube VTL estimate from F3 & F4 (c = 35000 cm/s)
    c_cm_s = 35000.0
    l3 = 5.0 * c_cm_s / (4.0 * f3)
    l4 = 7.0 * c_cm_s / (4.0 * f4)
    vtl_cm = float(np.clip(0.60 * l3 + 0.40 * l4, 12.0, 19.0))

    return {
        "f1_hz": round(f1, 1),
        "f2_hz": round(f2, 1),
        "f3_hz": round(f3, 1),
        "f4_hz": round(f4, 1),
        "vtl_cm": round(vtl_cm, 2),
        "frames_used": len(selected),
    }


def _classify_voice_type(f0_med: float, vtl_cm: float) -> Tuple[str, str]:
    if f0_med < 108.0:
        return "bass_male", "低沉男低音 (Bass)"
    if f0_med < 145.0:
        return "baritone_male", "标准男中音 (Baritone)"
    if f0_med < 178.0:
        if vtl_cm > 15.8:
            return "tenor_male", "清亮男高音 / 少年音 (Tenor)"
        return "alto_neutral", "低沉女中音 / 中性音 (Alto)"
    if f0_med < 218.0:
        return "alto_female", "温润女中音 (Alto / Mezzo)"
    if f0_med < 270.0:
        return "mezzo_female", "自然女声 (Mezzo-Soprano)"
    return "soprano_female", "清亮高女声 (Soprano)"


def analyze_voiceprint(wav_path: Path, rmvpe_pt: Optional[Path] = None) -> Dict[str, Any]:
    wav16, wav48, orig_sr = _load_mono_16k_and_48k(wav_path)
    duration_sec = len(wav48) / 48000.0

    # Frame RMS distribution @ 20 ms to separate active speech RMS vs room noise floor
    frame_len = 960
    n_fr = len(wav48) // frame_len
    frame_dbs = []
    for i in range(n_fr):
        seg = wav48[i * frame_len : (i + 1) * frame_len]
        rms = float(np.sqrt(np.mean(seg * seg)) + 1e-9)
        frame_dbs.append(20.0 * math.log10(rms))
    frame_dbs_arr = np.array(frame_dbs, dtype=np.float32) if frame_dbs else np.array([-60.0])
    noise_floor_dbfs = float(np.percentile(frame_dbs_arr, 15))
    active_mask = frame_dbs_arr > max(noise_floor_dbfs + 8.0, -48.0)
    speech_rms_dbfs = float(np.median(frame_dbs_arr[active_mask])) if np.any(active_mask) else float(np.percentile(frame_dbs_arr, 80))

    # Extract F0 & HNR
    f0, hnr_db, f0_method = _extract_f0(wav16, rmvpe_pt)
    voiced = f0[f0 > 40.0]
    if len(voiced) < 5:
        raise ValueError("No clear voiced human speech detected in sample. Please speak naturally for 3-5 seconds.")

    f0_med = float(np.median(voiced))
    f0_p10 = float(np.percentile(voiced, 10))
    f0_p90 = float(np.percentile(voiced, 90))
    log_f0_st = 12.0 * np.log2(voiced / f0_med)
    f0_std_st = float(np.std(log_f0_st))
    voiced_ratio = float(len(voiced)) / float(max(len(f0), 1))

    # Spectral centroid & tilt on active speech
    spec = np.abs(np.fft.rfft(wav48[: min(len(wav48), 48000 * 10)]))
    freqs = np.fft.rfftfreq(min(len(wav48), 48000 * 10), 1.0 / 48000.0)
    vm = (freqs >= 80.0) & (freqs <= 8000.0)
    centroid_hz = float(np.sum(freqs[vm] * spec[vm]) / (np.sum(spec[vm]) + 1e-9))
    low_e = float(np.mean(spec[(freqs >= 120.0) & (freqs <= 700.0)] ** 2) + 1e-12)
    high_e = float(np.mean(spec[(freqs >= 2000.0) & (freqs <= 6000.0)] ** 2) + 1e-12)
    spectral_tilt_db = float(10.0 * math.log10(high_e / low_e))  # less negative = brighter voice

    # Formants & VTL
    formants = _estimate_formants_and_vtl(wav16, f0)
    voice_class, voice_class_label = _classify_voice_type(f0_med, formants["vtl_cm"])

    # Optimal per-user mic gain & VAD calibration
    rec_gain_db = round(float(np.clip(-18.0 - speech_rms_dbfs, -9.0, 12.0)), 1)
    rec_vad_open = round(float(np.clip(noise_floor_dbfs + 10.0, -52.0, -28.0)), 1)
    rec_vad_close = round(float(max(rec_vad_open - 6.0, -60.0)), 1)

    return {
        "source_wav": str(wav_path),
        "orig_sample_rate": orig_sr,
        "duration_sec": round(duration_sec, 2),
        "f0_method": f0_method,
        "f0_median_hz": round(f0_med, 1),
        "f0_p10_hz": round(f0_p10, 1),
        "f0_p90_hz": round(f0_p90, 1),
        "f0_std_st": round(f0_std_st, 2),
        "voiced_ratio": round(voiced_ratio, 3),
        "f1_hz": formants["f1_hz"],
        "f2_hz": formants["f2_hz"],
        "f3_hz": formants["f3_hz"],
        "f4_hz": formants["f4_hz"],
        "vtl_cm": formants["vtl_cm"],
        "centroid_hz": round(centroid_hz, 1),
        "spectral_tilt_db": round(spectral_tilt_db, 2),
        "hnr_db": round(hnr_db, 1),
        "speech_rms_dbfs": round(speech_rms_dbfs, 1),
        "noise_floor_dbfs": round(noise_floor_dbfs, 1),
        "voice_class": voice_class,
        "voice_class_label": voice_class_label,
        "recommended_gain_db": rec_gain_db,
        "recommended_vad_open_dbfs": rec_vad_open,
        "recommended_vad_close_dbfs": rec_vad_close,
    }


def _load_timbre_atlas() -> List[Dict[str, Any]]:
    atlas_path = SCRIPT_DIR / "vctk_timbre_atlas.json"
    if atlas_path.exists():
        data = json.loads(atlas_path.read_text(encoding="utf-8"))
        return data.get("anchors", [])
    return [
        {"sid": 90, "warmth_db": 28.7, "brightness_db": -21.9},
        {"sid": 12, "warmth_db": 28.9, "brightness_db": -20.5},
        {"sid": 18, "warmth_db": 27.7, "brightness_db": -20.7},
        {"sid": 26, "warmth_db": 23.7, "brightness_db": -18.0},
        {"sid": 7, "warmth_db": 25.0, "brightness_db": -18.1},
        {"sid": 108, "warmth_db": 23.2, "brightness_db": -15.9},
        {"sid": 102, "warmth_db": 23.5, "brightness_db": -15.3},
    ]


def _synthesize_speaker_mix(
    anchors: List[Dict[str, Any]],
    target_warmth_norm: float,
    target_brightness_norm: float,
    top_k: int = 3,
) -> Dict[str, float]:
    """Select and weight top-K empirically verified VCTK anchors in normalized (warmth, brightness) space."""
    w_vals = [float(a["warmth_db"]) for a in anchors]
    b_vals = [float(a["brightness_db"]) for a in anchors]
    w_min, w_max = min(w_vals), max(w_vals)
    b_min, b_max = min(b_vals), max(b_vals)

    scored = []
    for a in anchors:
        wn = (float(a["warmth_db"]) - w_min) / max(w_max - w_min, 1e-6)
        bn = (float(a["brightness_db"]) - b_min) / max(b_max - b_min, 1e-6)
        dist2 = (wn - target_warmth_norm) ** 2 + (bn - target_brightness_norm) ** 2
        # Soft Gaussian RBF kernel favors smooth natural blending of nearby real speakers
        weight = math.exp(-dist2 / 0.14)
        scored.append((weight, int(a["sid"])))

    scored.sort(reverse=True)
    chosen = scored[:top_k]
    s = sum(w for w, _ in chosen)
    return {str(sid): round(w / max(s, 1e-8), 3) for w, sid in chosen}


def generate_personalized_voices(
    profile: Dict[str, Any],
    naturalness: float = 0.85,
    warmth_pref: float = 0.0,
    brightness_pref: float = 0.0,
) -> List[Dict[str, Any]]:
    """Compute 7 user-calibrated natural voice recipes from a measured UserVoiceProfile."""
    user_f0 = float(profile["f0_median_hz"])
    user_vtl = float(profile["vtl_cm"])
    user_std = float(profile["f0_std_st"])
    user_tilt = float(profile["spectral_tilt_db"])
    rec_gain = float(profile["recommended_gain_db"])

    naturalness = float(np.clip(naturalness, 0.0, 1.0))
    warmth_pref = float(np.clip(warmth_pref, -1.0, 1.0))
    brightness_pref = float(np.clip(brightness_pref, -1.0, 1.0))

    # Source timbre compensation: if user's raw voice is darker (< -18 dB tilt), gently boost
    # crisp anchors when targeting female/youth voices; if bright (> -12 dB), add warmth.
    src_bright_comp = float(np.clip((-15.0 - user_tilt) / 14.0, -0.25, 0.25))
    anchors = _load_timbre_atlas()

    # Target biological archetypes: (id, name, cat, cat_label, icon, grad, target_f0_hz, target_vtl_cm, target_std_st, base_warm, base_bright, tagline)
    archetypes = [
        (
            "auto_natural_female",
            "为你定制 · 自然真女声",
            "female",
            "定制女声",
            "🌸",
            "linear-gradient(135deg,#0284c7,#7c3aed)",
            216.0,
            14.7,
            4.0,
            0.42,
            0.72,
            "根据你的真实基频与声道长度精确换算，自然落入真人女声舒适区，杜绝小黄人失真",
        ),
        (
            "auto_warm_mature",
            "为你定制 · 温柔知性御姐",
            "female",
            "定制女声",
            "🌙",
            "linear-gradient(135deg,#4f46e5,#9333ea)",
            192.0,
            15.1,
            3.7,
            0.64,
            0.55,
            "保留胸腔温润质感与呼吸细节，适合长时间连麦、播客与温柔叙事",
        ),
        (
            "auto_sweet_anime",
            "为你定制 · 清亮二次元少女",
            "female",
            "定制二次元",
            "✨",
            "linear-gradient(135deg,#db2777,#9333ea)",
            258.0,
            13.6,
            4.6,
            0.26,
            0.92,
            "按你的音域上限做防破音限幅，高音清亮元气、辅音干净不刺耳",
        ),
        (
            "auto_natural_male",
            "为你定制 · 磁性自然男声",
            "male",
            "定制男声",
            "🎙️",
            "linear-gradient(135deg,#2563eb,#1e40af)",
            118.0,
            17.4,
            3.4,
            0.84,
            0.22,
            "精准匹配成年男中音声道比例，女转男或薄声变厚都浑厚自然",
        ),
        (
            "auto_deep_radio",
            "为你定制 · 低沉电台男低音",
            "male",
            "定制男声",
            "🎬",
            "linear-gradient(135deg,#d97706,#92400e)",
            98.0,
            18.2,
            3.1,
            0.96,
            0.08,
            "强化低频胸腔共鸣并平滑语调起伏，呈现沉稳大气的电影旁白/播音质感",
        ),
        (
            "auto_youth_neutral",
            "为你定制 · 清爽少年 / 中性音",
            "male",
            "定制少年",
            "⚡",
            "linear-gradient(135deg,#0891b2,#2563eb)",
            158.0,
            15.9,
            3.9,
            0.50,
            0.66,
            "介于男女之间的干净少年感声线，跨度小、保真度极高，极难听出变声痕迹",
        ),
        (
            "auto_enhanced_self",
            "为你定制 · 本音大师美化",
            "studio",
            "本音增强",
            "💎",
            "linear-gradient(135deg,#059669,#047857)",
            user_f0 * 1.03,
            max(12.2, user_vtl * 0.99),
            max(2.5, user_std),
            0.58,
            0.58,
            "基于你的原声仅做微米级亮度提纯、底噪门控与播音响度校准，让本音更耐听",
        ),
    ]

    recipes: List[Dict[str, Any]] = []
    for (
        rid,
        name,
        cat,
        cat_label,
        icon,
        grad,
        base_f0,
        base_vtl,
        target_std,
        base_warm,
        base_bright,
        tagline,
    ) in archetypes:
        # Apply user warmth/brightness preference gently (+/- 6% F0, +/- 0.4 cm VTL)
        adj_f0 = base_f0 * (2.0 ** ((brightness_pref * 0.8 - warmth_pref * 0.6) / 12.0))
        adj_vtl = float(np.clip(base_vtl + warmth_pref * 0.35 - brightness_pref * 0.35, 12.2, 18.6))

        raw_pitch_st = 12.0 * math.log2(max(adj_f0, 60.0) / max(user_f0, 60.0))
        # Naturalness envelope prevents extreme unnatural shifts (high naturalness pulls extreme shifts closer)
        max_shift = 12.5 if naturalness >= 0.75 else 15.0
        pitch_st = float(np.clip(raw_pitch_st, -max_shift, max_shift))

        # Exact physical vocal-tract formant ratio: delta_formant = 12 * log2(L_user / L_target)
        raw_formant_st = 12.0 * math.log2(user_vtl / adj_vtl)
        # Anti-chipmunk / anti-monster physiological coupling bound
        formant_cap = 3.2 if naturalness >= 0.75 else 4.6
        if rid == "auto_sweet_anime":
            formant_cap = 3.8
        # Blend physical VTL delta with gentle pitch-coupled formant to stay realistic
        coupled_formant = 0.65 * raw_formant_st + 0.35 * (pitch_st * 0.24)
        formant_st = float(np.clip(coupled_formant, -formant_cap, formant_cap))

        # Round to clean studio fader steps (0.5 st pitch, 0.25 st formant)
        pitch_st = round(pitch_st * 2.0) / 2.0
        formant_st = round(formant_st * 4.0) / 4.0

        # Calibrate prosody variance scale from user's measured intonation variance
        var_scale = float(np.clip(target_std / max(user_std, 1.0), 0.82, 1.28))
        var_scale = round(var_scale, 2)

        # Compute 256-dim RVC v2 speaker manifold mix conditioned on target + user preference + source comp
        w_norm = float(np.clip(base_warm + 0.25 * warmth_pref - 0.15 * src_bright_comp, 0.0, 1.0))
        b_norm = float(np.clip(base_bright + 0.25 * brightness_pref + 0.20 * src_bright_comp, 0.0, 1.0))
        speaker_mix = _synthesize_speaker_mix(anchors, w_norm, b_norm, top_k=3)

        achieved_f0 = round(user_f0 * (2.0 ** (pitch_st / 12.0)), 1)
        # Physiological naturalness score (higher when shift is inside comfortable human range)
        shift_penalty = max(0.0, abs(pitch_st) - 6.0) * 1.8 + max(0.0, abs(formant_st) - 2.2) * 3.5
        nat_score = int(round(float(np.clip(98.0 - shift_penalty, 72.0, 99.0))))

        p_sign = "+" if pitch_st >= 0 else ""
        f_sign = "+" if formant_st >= 0 else ""
        mix_desc = " + ".join(f"#{k}({int(round(v * 100))}%)" for k, v in speaker_mix.items())
        reason = (
            f"基于你的声纹（中心 {user_f0:.0f} Hz / 声道 {user_vtl:.1f} cm）自动换算："
            f"移调 {p_sign}{pitch_st:.1f} st、共振峰 {f_sign}{formant_st:.2f} st、语调表现力 {var_scale:.2f}×，"
            f"目标基频约 {achieved_f0:.0f} Hz；RVC v2 融合声纹 [{mix_desc}]"
        )

        recipes.append(
            {
                "id": rid,
                "name": name,
                "cat": cat,
                "catLabel": cat_label,
                "icon": icon,
                "grad": grad,
                "pitch": pitch_st,
                "formant": formant_st,
                "f0_variance_scale": var_scale,
                "gain_db": rec_gain,
                "target_f0_hz": achieved_f0,
                "target_vtl_cm": round(adj_vtl, 2),
                "naturalness_score": nat_score,
                "speaker_mix": speaker_mix,
                "desc": tagline,
                "reason": reason,
            }
        )

    return recipes


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze user voiceprint and generate personalized natural voices.")
    parser.add_argument("--wav", type=Path, required=True, help="Path to user voice sample WAV (3-10s)")
    parser.add_argument(
        "--rmvpe-pt",
        type=Path,
        default=Path("models/sota_bases/rmvpe.pt"),
        help="Optional path to rmvpe.pt for exact F0 extraction",
    )
    parser.add_argument("--naturalness", type=float, default=0.85, help="Naturalness weight [0..1]")
    parser.add_argument("--warmth", type=float, default=0.0, help="Warmth preference [-1..+1]")
    parser.add_argument("--brightness", type=float, default=0.0, help="Brightness/youth preference [-1..+1]")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional file to persist generated voice pack")
    args = parser.parse_args()

    profile = analyze_voiceprint(args.wav, args.rmvpe_pt if args.rmvpe_pt.exists() else None)
    recipes = generate_personalized_voices(
        profile,
        naturalness=args.naturalness,
        warmth_pref=args.warmth,
        brightness_pref=args.brightness,
    )
    payload = {
        "schema_version": 2,
        "ok": True,
        "profile": profile,
        "voices": recipes,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
