#!/usr/bin/env python3
"""Zero-Shot SOTA Voice Conversion CLI Bridge (delegates to built-in Seed-VC DiT + BigVGAN v2 engine)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Run built-in Seed-VC zero-shot voice conversion.")
    parser.add_argument("--source-wav", type=Path, required=True, help="Source speech WAV to convert")
    parser.add_argument("--target-ref-wav", type=Path, required=True, help="5-15s clean reference WAV of target human voice")
    parser.add_argument("--out-wav", type=Path, default=Path("runs/seed_vc_out/converted_48k.wav"))
    parser.add_argument("--diffusion-steps", type=int, default=10, help="6 for real-time, 10-25 for studio realism")
    parser.add_argument("--streaming-sim", action="store_true", help="Simulate real-time SOLA streaming chunks")
    args = parser.parse_args()

    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "seed_vc_engine.py"),
        "--mode", "wav",
        "--in-wav", str(args.source_wav.resolve()),
        "--target-ref", str(args.target_ref_wav.resolve()),
        "--out-wav", str(args.out_wav.resolve()),
        "--diffusion-steps", str(args.diffusion_steps),
    ]
    if args.streaming_sim:
        cmd.append("--streaming-sim")
    print(f"[SEED-VC] {' '.join(cmd)}", flush=True)
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
