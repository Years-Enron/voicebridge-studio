#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="/opt/homebrew/opt/rustup/bin:${HOME}/.cargo/bin:${PATH}"

echo "[APP-MAC] Building C++20 avb_host sidecar (CoreAudio + ONNX Runtime CoreML/CPU)..."
"${ROOT_DIR}/scripts/setup_mac.sh"

if ! command -v rustc >/dev/null 2>&1; then
  echo "[ERROR] rustc/cargo not found. Install Rust via: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh"
  exit 1
fi

TRIPLE="$(rustc --print host-tuple)"
BIN_DIR="${ROOT_DIR}/src-tauri/binaries"
mkdir -p "${BIN_DIR}"
SIDECAR_PATH="${BIN_DIR}/avb_host-${TRIPLE}"
cp "${ROOT_DIR}/build/avb_host" "${SIDECAR_PATH}"
chmod +x "${SIDECAR_PATH}"
install_name_tool -delete_rpath "${ROOT_DIR}/third_party/onnxruntime/lib" "${SIDECAR_PATH}" 2>/dev/null || true
echo "[APP-MAC] Staged clean sidecar: ${SIDECAR_PATH}"

cd "${ROOT_DIR}"
if [[ ! -x "${ROOT_DIR}/node_modules/.bin/tauri" ]]; then
  echo "[APP-MAC] Installing @tauri-apps/cli..."
  npm install
fi

echo "[APP-MAC] Building native macOS .app bundle with Tauri v2..."
[ -z "${APPLE_SIGNING_IDENTITY:-}" ] && unset APPLE_SIGNING_IDENTITY || true
npx tauri build --bundles app "$@"

APP_BUNDLE="${ROOT_DIR}/src-tauri/target/release/bundle/macos/VoiceBridgeStudio.app"
if [[ -z "${APPLE_SIGNING_IDENTITY:-}" ]]; then
  codesign --force --deep --sign - "${APP_BUNDLE}"
fi
codesign --verify --deep --strict "${APP_BUNDLE}"
APP_VERSION="$(node -p "require('${ROOT_DIR}/src-tauri/tauri.conf.json').version")"
DMG_DIR="${ROOT_DIR}/src-tauri/target/release/bundle/dmg"
DMG_PATH="${DMG_DIR}/VoiceBridgeStudio_${APP_VERSION}_${TRIPLE%%-*}.dmg"
mkdir -p "${DMG_DIR}"

# Deterministic headless DMG creation (avoids Finder AppleScript Automation timeout -1712)
STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "${STAGE_DIR}"' EXIT
cp -R "${APP_BUNDLE}" "${STAGE_DIR}/VoiceBridgeStudio.app"
ln -s /Applications "${STAGE_DIR}/Applications"
hdiutil create -volname "VoiceBridgeStudio" -srcfolder "${STAGE_DIR}" -ov -format UDZO "${DMG_PATH}" >/dev/null

echo "[APP-MAC] Build complete! Artifacts:"
du -sh "${APP_BUNDLE}"
ls -lh "${DMG_PATH}"
