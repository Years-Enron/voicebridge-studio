#!/usr/bin/env python3
"""Zero-Shot SOTA Voice Conversion & Dataset Distillation Bridge (Seed-VC: DiT Flow Matching + BigVGAN).

Why Seed-VC matters for top-tier realism:
  1. Zero-shot mode: Give ANY 5-15 second clean reference clip (male/female/actor/cartoon) -> converts
     source speech with SOTA speaker similarity and natural breathing without training.
  2. Teacher-to-Student Distillation: If you only have 10 seconds of a target voice, use Seed-VC to
     synthesize 15 minutes of diverse parallel utterances, then fine-tune our ultra-low-latency (<10 ms)
     ONNX / RTX 5070 Ti TensorRT real-time model on those clean synthetic vocals!
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Seed-VC zero-shot voice conversion bridge.")
    parser.add_argument("--seed-vc-repo", type=Path, required=True, help="Path to local Plachtaa/seed-vc checkout")
    parser.add_argument("--source-wav", type=Path, required=True, help="Source speech WAV to convert")
    parser.add_argument("--target-ref-wav", type=Path, required=True, help="5-15s clean reference WAV of target voice")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/seed_vc_out"))
    parser.add_argument("--diffusion-steps", type=int, default=25, help="10-15 for fast preview, 25-35 for max realism")
    parser.add_argument("--f0-condition", action="store_true", help="Enable F0 conditioning (recommended for singing/expressive cartoon)")
    parser.add_argument("--semi-tone-shift", type=int, default=0)
    args = parser.parse_args()

    infer_py = args.seed_vc_repo / "inference.py"
    if not infer_py.exists():
        print(
            f"[ERROR] Seed-VC inference.py not found at {infer_py}.\n"
            "Clone official Seed-VC first:\n"
            "  git clone https://github.com/Plachtaa/seed-vc.git third_party/seed-vc\n"
            "  .venv/bin/pip install -r third_party/seed-vc/requirements.txt",
            file=sys.stderr,
        )
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(infer_py),
        "--source", str(args.source_wav.resolve()),
        "--target", str(args.target_ref_wav.resolve()),
        "--output", str(args.out_dir.resolve()),
        "--diffusion-steps", str(args.diffusion_steps),
        "--semi-tone-shift", str(args.semi_tone_shift),
    ]
    if args.f0_condition:
        cmd += ["--f0-condition", "True"]

    print(f"[SEED-VC] {' '.join(cmd)}", flush=True)
    return subprocess.call(cmd, cwd=str(args.seed_vc_repo))


if __name__ == "__main__":
    raise SystemExit(main())
