#!/usr/bin/env python3
"""Objective acoustic quality check for anime female voice conversion outputs.

Measures:
  - Sample rate lock (48 kHz), clipping ratio, peak dBFS, RMS dBFS
  - Active speech vs silence floor leakage (verifies VAD + Broadcast denoising chain)
  - Pitch (F0) statistics via autocorrelation (median, p95, max Hz — checks anime female register 220-650+ Hz)
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import struct
import wave
from pathlib import Path
from typing import List, Tuple


def read_wav(path: Path) -> Tuple[List[float], int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if sw != 2:
        raise ValueError("Provide 16-bit PCM WAV for stdlib evaluation.")
    vals = struct.unpack(f"<{nframes * nch}h", raw)
    scale = 1.0 / 32768.0
    if nch == 1:
        return [v * scale for v in vals], sr
    inv = scale / float(nch)
    return [sum(vals[i : i + nch]) * inv for i in range(0, len(vals), nch)], sr


def estimate_f0_autocorr(frame: List[float], sr: int, fmin: float = 55.0, fmax: float = 1200.0) -> float:
    # Stride down to <= 16 kHz for fast pure-Python autocorrelation (Nyquist 8 kHz >> 1200 Hz F0 ceiling).
    step = max(1, sr // 16000)
    ds = frame[::step]
    eff_sr = sr / float(step)
    n = len(ds)
    energy = sum(x * x for x in ds)
    if energy < 1e-4 * n:
        return 0.0
    min_lag = max(1, int(eff_sr / fmax))
    max_lag = min(n // 2, int(eff_sr / fmin))
    if min_lag >= max_lag:
        return 0.0

    corrs: List[Tuple[int, float]] = []
    max_corr = 0.0
    for lag in range(min_lag, max_lag + 1):
        num = 0.0
        den1 = 0.0
        den2 = 0.0
        limit = n - lag
        for i in range(limit):
            a = ds[i]
            b = ds[i + lag]
            num += a * b
            den1 += a * a
            den2 += b * b
        denom = math.sqrt(den1 * den2) + 1e-12
        corr = num / denom
        corrs.append((lag, corr))
        if corr > max_corr:
            max_corr = corr

    if max_corr < 0.55:
        return 0.0

    # First-peak key-maximum selection (prevents subharmonic/octave lock-on at 2T or 3T)
    threshold = 0.85 * max_corr
    for idx in range(1, len(corrs) - 1):
        lag, c = corrs[idx]
        if c >= threshold and c >= corrs[idx - 1][1] and c >= corrs[idx + 1][1]:
            return eff_sr / float(lag)

    best_lag = max(corrs, key=lambda item: item[1])[0]
    return eff_sr / float(best_lag)


def evaluate_wav(path: Path) -> dict:
    samples, sr = read_wav(path)
    if not samples:
        raise ValueError("Empty WAV file")
    peak = max(abs(x) for x in samples)
    clipped = sum(1 for x in samples if abs(x) >= 0.995)
    rms = math.sqrt(sum(x * x for x in samples) / float(len(samples)))

    # 30 ms frames @ 15 ms hop
    win = int(sr * 0.03)
    hop = int(sr * 0.015)
    frame_dbs: List[float] = []
    voiced_f0: List[float] = []

    for start in range(0, max(1, len(samples) - win + 1), hop):
        seg = samples[start : start + win]
        r = math.sqrt(sum(x * x for x in seg) / float(len(seg)))
        db = -120.0 if r <= 1e-6 else 20.0 * math.log10(r)
        frame_dbs.append(db)
        if db > -38.0:
            f0 = estimate_f0_autocorr(seg, sr)
            if f0 > 0.0:
                voiced_f0.append(f0)

    sorted_dbs = sorted(frame_dbs)
    p10_db = sorted_dbs[int(0.10 * (len(sorted_dbs) - 1))]
    p90_db = sorted_dbs[int(0.90 * (len(sorted_dbs) - 1))]

    f0_stats = {}
    if voiced_f0:
        voiced_f0.sort()
        f0_stats = {
            "voiced_frames": len(voiced_f0),
            "median_hz": round(statistics.median(voiced_f0), 1),
            "p95_hz": round(voiced_f0[int(0.95 * (len(voiced_f0) - 1))], 1),
            "max_hz": round(voiced_f0[-1], 1),
        }
    else:
        f0_stats = {"voiced_frames": 0, "median_hz": 0.0, "p95_hz": 0.0, "max_hz": 0.0}

    return {
        "file": str(path),
        "sample_rate": sr,
        "duration_sec": round(len(samples) / float(sr), 3),
        "peak_dbfs": round(-120.0 if peak <= 1e-6 else 20.0 * math.log10(peak), 2),
        "rms_dbfs": round(-120.0 if rms <= 1e-6 else 20.0 * math.log10(rms), 2),
        "clipping_ratio": round(clipped / float(len(samples)), 6),
        "silence_floor_p10_dbfs": round(p10_db, 2),
        "speech_level_p90_dbfs": round(p90_db, 2),
        "f0": f0_stats,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate converted anime voice WAV quality.")
    parser.add_argument("--wav", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_wav(args.wav)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
