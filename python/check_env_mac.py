#!/usr/bin/env python3
"""Preflight check for macOS Apple Silicon (M2 Max) local development & neural testing."""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys


def main() -> int:
    print(f"[ENV] OS={platform.system()} {platform.mac_ver()[0]} Arch={platform.machine()} Python={sys.version.split()[0]}")
    print(f"[TOOL] ffmpeg={shutil.which('ffmpeg') or 'MISSING'} cmake={shutil.which('cmake') or 'MISSING'}")

    try:
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        print(f"[CPU] {out}")
    except Exception:
        pass

    try:
        import torch  # type: ignore

        mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        print(f"[TORCH] version={torch.__version__} mps_available={mps_ok}")
        if mps_ok:
            a = torch.randn((256, 256), device="mps", dtype=torch.float16)
            b = torch.randn((256, 256), device="mps", dtype=torch.float16)
            c = a @ b
            torch.mps.synchronize()
            print(f"[PASS] Apple Silicon MPS FP16 matmul succeeded (norm={float(c.float().norm()):.2f})")
    except ImportError:
        print("[INFO] PyTorch not installed yet (optional for C++ --dsp-anime; needed for local MPS RVC fine-tuning).")

    try:
        import onnxruntime as ort  # type: ignore

        print(f"[ORT] version={ort.__version__} providers={ort.get_available_providers()}")
    except ImportError:
        print("[INFO] onnxruntime not installed yet (install `onnxruntime` for CoreML neural testing).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
