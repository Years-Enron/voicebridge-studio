#!/usr/bin/env python3
"""Compile fixed-shape streaming ONNX voice conversion models into TensorRT FP16 .engine files
for NVIDIA RTX GPUs (RTX 20/30/40/50 series: sm_75, sm_86, sm_89, sm_120) matching cpp/src/trt_voice_engine.cpp.

Expected tensor contracts (fixed shapes for zero-allocation low-latency inference):
  1. content_encoder.onnx: input  "audio_16k" [1, T16] -> output "feats" [1, F, 768]
  2. rmvpe.onnx:           input  "audio_16k" [1, T16] -> output "f0_hz" [1, F]
  3. vocoder.onnx:         inputs "feats" [1, F, 768], "f0_hz" [1, F], "formant_shift" [1]
                        -> output "audio_48k" [1, T48]

Mirrors NVIDIA Broadcast's .trtpkg philosophy: pre-compile once on target SM, record GPU/TRT
provenance in engine_meta.json, and bind directly into the profile config JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict


def build_trt_engine(onnx_path: Path, engine_path: Path, fp16: bool = True, workspace_gb: int = 2) -> Dict[str, str]:
    import tensorrt as trt  # type: ignore

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    with onnx_path.open("rb") as f:
        if not parser.parse(f.read()):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError(f"ONNX parse failed for {onnx_path}:\n" + "\n".join(errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT build_serialized_network failed for {onnx_path}")

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized))
    return {
        "onnx": str(onnx_path.resolve()),
        "engine": str(engine_path.resolve()),
        "trt_version": trt.__version__,
        "precision": "fp16" if fp16 else "fp32",
    }


def detect_gpu_sm() -> str:
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            return f"sm_{major}{minor}"
    except Exception:
        pass
    return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build TensorRT FP16 .engine package for VoiceBridge Studio.")
    parser.add_argument("--content-onnx", type=Path, required=True)
    parser.add_argument("--f0-onnx", type=Path, required=True)
    parser.add_argument("--vocoder-onnx", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory (e.g. models/sota_rvc_sm120)")
    parser.add_argument("--profile-json", type=Path, default=None, help="Optional profile JSON to update with built paths")
    parser.add_argument("--fp32", action="store_true", help="Disable FP16 and force FP32")
    args = parser.parse_args()

    sm = detect_gpu_sm()
    gpu_name = "NVIDIA GPU"
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass
    print(f"[EXPORT] Detected GPU: {gpu_name} ({sm}) — TensorRT engine is compiled natively for this SM.")

    fp16 = not args.fp32
    content_eng = args.out_dir / f"content_encoder_{sm}.engine"
    f0_eng = args.out_dir / f"rmvpe_{sm}.engine"
    vocoder_eng = args.out_dir / f"vocoder_48k_{sm}.engine"

    meta = {
        "schema_version": 2,
        "gpu_name": gpu_name,
        "gpu_sm": sm,
        "sample_rate": 48000,
        "feature_sample_rate": 16000,
        "engines": {
            "content_encoder": build_trt_engine(args.content_onnx, content_eng, fp16=fp16),
            "f0_extractor": build_trt_engine(args.f0_onnx, f0_eng, fp16=fp16),
            "vocoder_generator": build_trt_engine(args.vocoder_onnx, vocoder_eng, fp16=fp16),
        },
    }

    meta_path = args.out_dir / "engine_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DONE] Built TensorRT engines and metadata at {meta_path}")

    if args.profile_json is not None and args.profile_json.exists():
        cfg = json.loads(args.profile_json.read_text(encoding="utf-8"))
        cfg["schema_version"] = 2
        cfg.setdefault("models", {})
        cfg["models"]["content_encoder_engine"] = str(content_eng.resolve())
        cfg["models"]["f0_extractor_engine"] = str(f0_eng.resolve())
        cfg["models"]["vocoder_generator_engine"] = str(vocoder_eng.resolve())
        cfg["models"]["metadata_json"] = str(meta_path.resolve())
        cfg["models"]["expected_gpu_sm"] = sm
        args.profile_json.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        print(f"[UPDATED] Bound engine paths into {args.profile_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
