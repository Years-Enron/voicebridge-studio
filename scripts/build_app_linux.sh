#!/usr/bin/env bash
set -euo pipefail

# Reserved Linux Tauri v2 AppImage / .deb build pipeline.
# Prerequisites on Debian/Ubuntu:
#   sudo apt install -y build-essential cmake libwebkit2gtk-4.1-dev libappindicator3-dev librsvg2-dev patchelf
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="${HOME}/.cargo/bin:${PATH}"

echo "[APP-LINUX] Building C++20 avb_host (Linux PipeWire/ALSA reserved seam)..."
cmake -S "${ROOT_DIR}" -B "${ROOT_DIR}/build" -DCMAKE_BUILD_TYPE=Release -DAVB_ENABLE_ONNXRUNTIME=OFF
cmake --build "${ROOT_DIR}/build" --parallel

TRIPLE="$(rustc --print host-tuple)"
BIN_DIR="${ROOT_DIR}/src-tauri/binaries"
mkdir -p "${BIN_DIR}"
cp "${ROOT_DIR}/build/avb_host" "${BIN_DIR}/avb_host-${TRIPLE}"
chmod +x "${BIN_DIR}/avb_host-${TRIPLE}"

cd "${ROOT_DIR}"
if [[ ! -x "${ROOT_DIR}/node_modules/.bin/tauri" ]]; then
  npm install
fi

npx tauri build "$@"

if [[ -n "${TAURI_SIGNING_PRIVATE_KEY:-}" ]]; then
  APP_VERSION="$(node -p "require('${ROOT_DIR}/src-tauri/tauri.conf.json').version")"
  for img in "${ROOT_DIR}"/src-tauri/target/release/bundle/appimage/*.AppImage; do
    [ -f "${img}" ] || continue
    echo "[APP-LINUX] Ed25519-signing AppImage updater binary ($(basename "${img}"), v${APP_VERSION})..."
    npx --no-install tauri signer sign --app-version "${APP_VERSION}" "${img}"
  done
fi

echo "[APP-LINUX] Build complete! Check src-tauri/target/release/bundle/{appimage,deb}."
