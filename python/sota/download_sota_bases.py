#!/usr/bin/env python3
"""Download SOTA open-source speech foundation weights for studio-grade voice realism.

Downloads into models/sota_bases/ (supports --mirror https://hf-mirror.com for fast China downloads):
  - hubert_base.pt : ContentVec / HuBERT-768 SSL speech encoder (strips source speaker timbre)
  - rmvpe.pt       : RMVPE neural pitch extractor (zero octave jumps on expressive speech/singing)
  - f0G48k.pth     : Pretrained 48 kHz multi-speaker NSF-HiFiGAN Generator base
  - f0D48k.pth     : Pretrained 48 kHz MPD+MSD Discriminator base
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List


ARTIFACTS: Dict[str, Dict[str, str]] = {
    "hubert_base": {
        "repo": "lj1995/VoiceConversionWebUI",
        "file": "hubert_base.pt",
        "dest": "hubert_base.pt",
        "desc": "ContentVec/HuBERT-768 SSL speech foundation encoder",
    },
    "rmvpe": {
        "repo": "lj1995/VoiceConversionWebUI",
        "file": "rmvpe.pt",
        "dest": "rmvpe.pt",
        "desc": "RMVPE neural pitch extractor",
    },
    "f0G48k": {
        "repo": "lj1995/VoiceConversionWebUI",
        "file": "pretrained_v2/f0G48k.pth",
        "dest": "pretrained_v2/f0G48k.pth",
        "desc": "RVC v2 48 kHz pretrained multi-speaker Generator base",
    },
    "f0D48k": {
        "repo": "lj1995/VoiceConversionWebUI",
        "file": "pretrained_v2/f0D48k.pth",
        "dest": "pretrained_v2/f0D48k.pth",
        "desc": "RVC v2 48 kHz pretrained MPD/MSD Discriminator base",
    },
}


def download_file(url: str, dst: Path) -> None:
    import shutil
    import subprocess

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"[GET] {url} -> {dst}", flush=True)

    curl = shutil.which("curl")
    if curl:
        subprocess.run(
            [curl, "-fL", "--retry", "3", "--progress-bar", "-o", str(tmp), url],
            check=True,
        )
    else:
        class Redirect308Handler(urllib.request.HTTPRedirectHandler):
            def http_error_308(self, req, fp, code, msg, headers):
                return self.http_error_302(req, fp, code, msg, headers)

        opener = urllib.request.build_opener(Redirect308Handler())
        opener.addheaders = [("User-Agent", "VoiceBridge/1.0")]
        with opener.open(url, timeout=60) as resp, tmp.open("wb") as out_f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)

    if not tmp.exists() or tmp.stat().st_size < 1024 * 1024:
        raise RuntimeError(f"Downloaded file looks truncated (< 1 MB): {tmp}")
    tmp.replace(dst)
    print(f"[OK] Saved {dst} ({dst.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download SOTA RVC v2 / ContentVec / RMVPE base weights.")
    parser.add_argument("--out-dir", type=Path, default=Path("models/sota_bases"))
    parser.add_argument("--mirror", type=str, default="https://hf-mirror.com", help="HuggingFace host or hf-mirror.com")
    parser.add_argument(
        "--items",
        nargs="+",
        choices=list(ARTIFACTS.keys()) + ["all"],
        default=["all"],
    )
    parser.add_argument("--dry-run", action="store_true", help="Print target URLs without downloading")
    args = parser.parse_args()

    keys: List[str] = list(ARTIFACTS.keys()) if "all" in args.items else args.items
    host = args.mirror.rstrip("/")

    for key in keys:
        info = ARTIFACTS[key]
        url = f"{host}/{info['repo']}/resolve/main/{info['file']}"
        dst = args.out_dir / info["dest"]
        if args.dry_run:
            print(f"[DRY-RUN] {key}: {info['desc']}\n  URL: {url}\n  DST: {dst}")
            continue
        if dst.exists() and dst.stat().st_size >= 1024 * 1024:
            print(f"[SKIP] Already present: {dst} ({dst.stat().st_size / (1024 * 1024):.1f} MB)")
            continue
        try:
            download_file(url, dst)
        except Exception as exc:
            print(f"[ERROR] Failed downloading {key} from {url}: {exc}", file=sys.stderr)
            return 1

    print("[DONE] SOTA foundation weights ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
