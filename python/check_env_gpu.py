#!/usr/bin/env python3
"""Universal GPU & Execution Provider diagnostic for VoiceBridge Studio.

Reports available hardware acceleration across:
  - NVIDIA GPUs (CUDA / TensorRT, RTX 20/30/40/50 & GTX 16xx)
  - AMD Radeon GPUs (Windows DirectML via torch-directml & ONNX DirectML; Linux ROCm/HIP)
  - Intel GPUs (Arc A/B & Core Ultra / Iris Xe via PyTorch XPU, DirectML & OpenVINO)
  - Qualcomm Adreno (Windows ARM64 DirectML)
  - Apple Silicon (M1/M2/M3/M4 via MPS / CoreML)
"""

from __future__ import annotations

import json
import platform
import sys
from typing import Any, Dict


def main() -> int:
    info: Dict[str, Any] = {
        "os": platform.system(),
        "arch": platform.machine(),
        "python": sys.version.split()[0],
        "torch": None,
        "gpu_backend": "cpu",
        "gpu_name": "",
        "onnxruntime_providers": [],
        "tensorrt": None,
    }

    try:
        import torch  # type: ignore

        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            hip = getattr(torch.version, "hip", None)
            info["gpu_name"] = torch.cuda.get_device_name(0)
            if hip:
                info["gpu_backend"] = f"amd_rocm_{hip}"
            else:
                major, minor = torch.cuda.get_device_capability(0)
                info["gpu_backend"] = f"nvidia_cuda_sm_{major}{minor}"
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            info["gpu_backend"] = "intel_xpu"
            info["gpu_name"] = torch.xpu.get_device_name(0)
        else:
            try:
                import torch_directml  # type: ignore

                _ = torch_directml.device()
                info["gpu_backend"] = "directml_gpu"
                info["gpu_name"] = torch_directml.device_name(0) if hasattr(torch_directml, "device_name") else "DirectML GPU"
            except Exception:
                if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    info["gpu_backend"] = "apple_mps"
                    info["gpu_name"] = "Apple Silicon Unified GPU"
    except Exception as exc:
        info["torch_error"] = str(exc)

    try:
        import onnxruntime as ort  # type: ignore

        info["onnxruntime_providers"] = list(ort.get_available_providers())
    except Exception:
        pass

    try:
        import tensorrt as trt  # type: ignore

        info["tensorrt"] = trt.__version__
    except Exception:
        pass

    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
