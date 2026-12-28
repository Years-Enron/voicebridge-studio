#!/usr/bin/env python3
"""Preflight check for RTX 5070 Ti (Blackwell sm_120) + CUDA 12.8+ + TensorRT 10.8+."""

from __future__ import annotations

import platform
import sys


def main() -> int:
    print(f"[ENV] OS={platform.system()} {platform.release()} Python={sys.version.split()[0]}")
    ok = True

    try:
        import torch  # type: ignore

        print(f"[TORCH] version={torch.__version__} cuda_compiled={torch.version.cuda}")
        if not torch.cuda.is_available():
            print("[FAIL] torch.cuda.is_available() is False")
            ok = False
        else:
            dev_name = torch.cuda.get_device_name(0)
            major, minor = torch.cuda.get_device_capability(0)
            sm = f"sm_{major}{minor}"
            arch_list = torch.cuda.get_arch_list()
            print(f"[GPU] device='{dev_name}' compute_capability={sm}")
            print(f"[TORCH] compiled_arches={arch_list}")
            if sm == "sm_120" and "sm_120" not in arch_list:
                print(
                    "[FAIL] Installed PyTorch build does not include sm_120 kernels! "
                    "Reinstall PyTorch >= 2.7 with cu128 index."
                )
                ok = False
            else:
                # Execute an actual FP16 matmul kernel to prove sm_120 execution works.
                a = torch.randn((256, 256), device="cuda", dtype=torch.float16)
                b = torch.randn((256, 256), device="cuda", dtype=torch.float16)
                c = a @ b
                torch.cuda.synchronize()
                print(f"[PASS] FP16 CUDA matmul succeeded on {dev_name} (norm={float(c.float().norm()):.2f})")
    except Exception as exc:
        print(f"[FAIL] PyTorch check failed: {exc}")
        ok = False

    try:
        import tensorrt as trt  # type: ignore

        print(f"[TRT] version={trt.__version__}")
        parts = [int(p) for p in trt.__version__.split(".")[:2]]
        if tuple(parts) < (10, 8):
            print("[WARN] TensorRT < 10.8 may not support Blackwell sm_120 natively; upgrade to >= 10.8.")
    except Exception as exc:
        print(f"[FAIL] TensorRT import failed: {exc}")
        ok = False

    try:
        import onnx  # type: ignore

        print(f"[ONNX] version={onnx.__version__}")
    except Exception as exc:
        print(f"[WARN] onnx not installed: {exc}")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
