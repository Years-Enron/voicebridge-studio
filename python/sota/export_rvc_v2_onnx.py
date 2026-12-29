#!/usr/bin/env python3
"""Export REAL pretrained SOTA RVC v2 (ContentVec-768 + RMVPE + 48 kHz SynthesizerTrnMs768NSFsid)
to fixed-shape streaming ONNX models matching VoiceBridge's C++20 OnnxVoiceEngine & TensorRtVoiceEngine!

Works with BOTH:
  - Official pretrained 109-speaker `models/sota_bases/pretrained_v2/f0G48k.pth` (choose --speaker-id 0..108)
  - ANY community or fine-tuned RVC v2 48 kHz `.pth` voice model (--rvc-pth <your_voice.pth>)

Output files (exact C++20 contract — official skip_head: full 640 ms enc_p + 560 ms flow + 320 ms dec):
  - content_encoder.onnx : audio_16k [1, 10240] -> feats [1, 64, 768]
  - rmvpe.onnx           : audio_16k [1, 10240] -> f0_hz [1, 64]
  - vocoder_48k.onnx     : feats [1, 64, 768], f0_hz [1, 64], formant_shift [1] -> audio_48k [1, 15360]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sota.contentvec_768 import ContentVec768
from sota.rmvpe_net import RmvpeNet
from sota.rvc_v2_synth import RvcV2Synthesizer48k


WINDOW_16K = 10240          # 640 ms @ 16 kHz (64 frames @ 100 Hz; exact multiple of 32 for RMVPE -> zero right padding!)
FRONTEND_FRAMES_100HZ = 64
VOCODER_FRAMES_100HZ = 32   # 320 ms trailing slice synthesized by NSF-HiFiGAN (2x faster with full 640 ms phonetic context)
VOCODER_WINDOW_48K = 15360  # 32 * 480 samples @ 48 kHz


def main() -> int:
    parser = argparse.ArgumentParser(description="Export real SOTA RVC v2 + ContentVec-768 + RMVPE to ONNX.")
    parser.add_argument("--hubert-pt", type=Path, default=Path("models/sota_bases/hubert_base.pt"))
    parser.add_argument("--rmvpe-pt", type=Path, default=Path("models/sota_bases/rmvpe.pt"))
    parser.add_argument("--rvc-pth", type=Path, default=Path("models/sota_bases/pretrained_v2/f0G48k.pth"))
    parser.add_argument("--speaker-id", type=int, default=0, help="Speaker index (0..108 for f0G48k, 0 for single-speaker RVC .pth)")
    parser.add_argument(
        "--speaker-mix",
        type=str,
        default="",
        help='Optional JSON speaker blend map on 256-dim manifold, e.g. \'{"102":0.55,"7":0.30,"26":0.15}\'',
    )
    parser.add_argument(
        "--alignment-pt",
        type=Path,
        default=None,
        help="Optional alignment_adapter.pt (W, b) from source_target_aligner.py to fuse with 0ms runtime cost",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("models/sota_rvc_onnx"))
    parser.add_argument("--profile-json", type=Path, default=None, help="Optional profile JSON to bind exported ONNX bundle")
    parser.add_argument("--skip-shared", action="store_true", help="Skip re-exporting content_encoder.onnx and rmvpe.onnx if already present")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    content_onnx = args.out_dir / "content_encoder.onnx"
    rmvpe_onnx = args.out_dir / "rmvpe.onnx"
    vocoder_onnx = args.out_dir / "vocoder_48k.onnx"

    dummy_16k = torch.randn(1, WINDOW_16K, dtype=torch.float32)
    dummy_feats = torch.randn(1, FRONTEND_FRAMES_100HZ, 768, dtype=torch.float32)
    dummy_f0 = torch.full((1, FRONTEND_FRAMES_100HZ), 220.0, dtype=torch.float32)
    dummy_formant = torch.tensor([0.0], dtype=torch.float32)

    with torch.no_grad():
        if not (args.skip_shared and content_onnx.exists()):
            print(f"[LOAD] ContentVec-768 from {args.hubert_pt}...", flush=True)
            hubert = ContentVec768.from_fairseq_checkpoint(args.hubert_pt)
            y_feat = hubert(dummy_16k)
            assert tuple(y_feat.shape) == (1, FRONTEND_FRAMES_100HZ, 768), f"Unexpected ContentVec shape: {y_feat.shape}"
            print(f"[EXPORT] -> {content_onnx} shape={tuple(y_feat.shape)}", flush=True)
            torch.onnx.export(
                hubert,
                (dummy_16k,),
                str(content_onnx),
                opset_version=17,
                input_names=["audio_16k"],
                output_names=["feats"],
                do_constant_folding=True,
            )

        if not (args.skip_shared and rmvpe_onnx.exists()):
            print(f"[LOAD] RMVPE from {args.rmvpe_pt}...", flush=True)
            rmvpe = RmvpeNet.from_checkpoint(args.rmvpe_pt)
            y_f0 = rmvpe(dummy_16k)
            assert tuple(y_f0.shape) == (1, FRONTEND_FRAMES_100HZ), f"Unexpected RMVPE shape: {y_f0.shape}"
            print(f"[EXPORT] -> {rmvpe_onnx} shape={tuple(y_f0.shape)}", flush=True)
            torch.onnx.export(
                rmvpe,
                (dummy_16k,),
                str(rmvpe_onnx),
                opset_version=17,
                input_names=["audio_16k"],
                output_names=["f0_hz"],
                do_constant_folding=True,
            )

        speaker_weights = None
        if args.speaker_mix.strip():
            raw_mix = json.loads(args.speaker_mix)
            speaker_weights = {int(k): float(v) for k, v in raw_mix.items()}
            print(f"[LOAD] RVC v2 48k Synthesizer from {args.rvc_pth} (personalized speaker_mix={speaker_weights})...", flush=True)
        else:
            print(f"[LOAD] RVC v2 48k Synthesizer from {args.rvc_pth} (speaker_id={args.speaker_id})...", flush=True)
        synth = RvcV2Synthesizer48k.from_rvc_checkpoint(
            args.rvc_pth,
            speaker_id=args.speaker_id,
            speaker_weights=speaker_weights,
            dec_frames=VOCODER_FRAMES_100HZ,
        )
        alignment_mode = None
        if args.alignment_pt is not None and args.alignment_pt.exists():
            ad = torch.load(str(args.alignment_pt), map_location="cpu", weights_only=False)
            synth.fuse_feature_adapter(ad["W"], ad["b"])
            alignment_mode = ad.get("mode", "fused_768")
            print(f"[FUSE] Algebraically fused 768x768 de-leakage adapter ({alignment_mode}) into enc_p.emb_phone (0ms overhead)", flush=True)
        y_wav = synth(dummy_feats, dummy_f0, dummy_formant)
        assert tuple(y_wav.shape) == (1, VOCODER_WINDOW_48K), f"Unexpected RVC vocoder shape: {y_wav.shape}"
        print(f"[EXPORT] -> {vocoder_onnx} shape={tuple(y_wav.shape)}", flush=True)
        torch.onnx.export(
            synth,
            (dummy_feats, dummy_f0, dummy_formant),
            str(vocoder_onnx),
            opset_version=17,
            input_names=["feats", "f0_hz", "formant_shift"],
            output_names=["audio_48k"],
            do_constant_folding=True,
        )

    meta = {
        "schema_version": 2,
        "architecture": "RVC-v2-SOTA-ContentVec768-RMVPE-NSF48k",
        "hubert_source": str(args.hubert_pt.resolve()),
        "rmvpe_source": str(args.rmvpe_pt.resolve()),
        "rvc_source": str(args.rvc_pth.resolve()),
        "speaker_id": args.speaker_id,
        "speaker_mix": speaker_weights,
        "alignment_mode": alignment_mode,
        "window_16k": WINDOW_16K,
        "frames_100hz": FRONTEND_FRAMES_100HZ,
        "vocoder_frames_100hz": VOCODER_FRAMES_100HZ,
        "window_48k": VOCODER_WINDOW_48K,
        "feat_dim": 768,
    }
    meta_path = args.out_dir / "onnx_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DONE] Exported real SOTA RVC v2 ONNX bundle -> {args.out_dir}", flush=True)

    if args.profile_json is not None and args.profile_json.exists():
        cfg = json.loads(args.profile_json.read_text(encoding="utf-8"))
        cfg["schema_version"] = 2
        cfg.setdefault("models", {})
        cfg["models"]["content_encoder_engine"] = str(content_onnx.resolve())
        cfg["models"]["f0_extractor_engine"] = str(rmvpe_onnx.resolve())
        cfg["models"]["vocoder_generator_engine"] = str(vocoder_onnx.resolve())
        cfg["models"]["metadata_json"] = str(meta_path.resolve())
        # Bind 640 ms frontend window (30720 samples @ 48 kHz = 64 frames @ 100 Hz)
        st = cfg.setdefault("streaming", {})
        st["sample_rate"] = 48000
        st["io_frame_samples"] = 480
        st["lookahead_samples"] = 3840
        st["sola_overlap_samples"] = 960
        st["sola_search_samples"] = 480
        if sys.platform == "darwin":
            st["hop_samples"] = 7680
            st["context_samples"] = 19200
        else:
            st["hop_samples"] = 1920
            st["context_samples"] = 24960
        args.profile_json.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        print(f"[UPDATED] Bound SOTA RVC v2 ONNX paths into {args.profile_json}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
