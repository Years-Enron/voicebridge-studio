#!/usr/bin/env python3
"""Generate a Tauri v2 `latest.json` auto-updater manifest from signed release assets."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote


def find_single(assets_dir: Path, patterns: list[str]) -> Path | None:
    for pattern in patterns:
        matches = sorted(
            p for p in assets_dir.glob(pattern)
            if p.is_file() and not p.name.endswith((".sig", ".sigstore.json"))
        )
        if matches:
            return matches[0]
    return None


def read_signature(artifact_path: Path) -> str | None:
    sig_path = artifact_path.with_name(f"{artifact_path.name}.sig")
    if not sig_path.is_file():
        return None
    sig = sig_path.read_text(encoding="utf-8").strip()
    return sig if sig else None


def build_manifest(
    assets_dir: Path,
    tag: str,
    repo: str,
    notes: str,
    require_all: bool,
) -> dict:
    version = tag.lstrip("vV").strip()
    if not version:
        raise ValueError(f"Invalid release tag: {tag!r}")

    targets = [
        ("darwin-aarch64", ["*.app.tar.gz"]),
        ("windows-x86_64", ["*-setup.exe", "*.exe"]),
        ("linux-x86_64", ["*.AppImage"]),
    ]

    platforms: dict[str, dict[str, str]] = {}
    missing: list[str] = []

    for target_key, patterns in targets:
        artifact = find_single(assets_dir, patterns)
        if artifact is None:
            missing.append(f"{target_key} (artifact not found)")
            continue
        sig = read_signature(artifact)
        if sig is None:
            missing.append(f"{target_key} ({artifact.name}.sig not found)")
            continue
        url = f"https://github.com/{repo}/releases/download/{tag}/{quote(artifact.name)}"
        platforms[target_key] = {
            "signature": sig,
            "url": url,
        }

    if require_all and missing:
        raise RuntimeError(
            "Missing signed updater artifacts for platforms: " + ", ".join(missing)
        )

    if not platforms:
        raise RuntimeError("No signed updater artifacts found in " + str(assets_dir))

    return {
        "version": version,
        "notes": notes or f"VoiceBridge Studio {tag} — signed cross-platform release.",
        "pub_date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platforms": platforms,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", required=True, help="Directory with flattened release files and .sig files")
    parser.add_argument("--tag", required=True, help="Git release tag (e.g. v2.0.4)")
    parser.add_argument("--repo", default="Years-Enron/voicebridge-studio", help="GitHub owner/repo")
    parser.add_argument("--notes", default="", help="Short release notes summary")
    parser.add_argument("--out", default="", help="Output JSON path (defaults to <assets-dir>/latest.json)")
    parser.add_argument("--require-all", action="store_true", help="Fail if any target platform signature is missing")
    args = parser.parse_args()

    assets_dir = Path(args.assets_dir).resolve()
    out_path = Path(args.out).resolve() if args.out else (assets_dir / "latest.json")

    manifest = build_manifest(
        assets_dir=assets_dir,
        tag=args.tag,
        repo=args.repo,
        notes=args.notes,
        require_all=args.require_all,
    )
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[UPDATER] Wrote {out_path} for version {manifest['version']} ({len(manifest['platforms'])} platforms):")
    for k, v in manifest["platforms"].items():
        print(f"  - {k}: {v['url']} (sig={len(v['signature'])} chars)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
