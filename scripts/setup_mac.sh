#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ORT_VERSION="1.20.1"
ARCH="$(uname -m)"
WITH_PYTHON=0

for arg in "$@"; do
  case "$arg" in
    --with-python) WITH_PYTHON=1 ;;
    -h|--help)
      echo "Usage: ./scripts/setup_mac.sh [--with-python]"
      echo "  Downloads official ONNX Runtime ${ORT_VERSION} into third_party/onnxruntime and builds avb_host."
      echo "  Pass --with-python to also create project-local .venv with PyTorch MPS + ONNX dependencies."
      exit 0
      ;;
  esac
done

echo "[SETUP-MAC] Root: ${ROOT_DIR} | Arch: ${ARCH}"

if ! command -v cmake >/dev/null 2>&1; then
  echo "[ERROR] cmake not found. Install via: brew install cmake"
  exit 1
fi

ORT_DIR="${ROOT_DIR}/third_party/onnxruntime"
if [[ ! -f "${ORT_DIR}/include/onnxruntime_cxx_api.h" ]]; then
  if [[ "${ARCH}" == "arm64" ]]; then
    ORT_PKG="onnxruntime-osx-arm64-${ORT_VERSION}"
  else
    ORT_PKG="onnxruntime-osx-x86_64-${ORT_VERSION}"
  fi
  ORT_URL="https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${ORT_PKG}.tgz"
  TMP_TGZ="${ROOT_DIR}/third_party/${ORT_PKG}.tgz"
  mkdir -p "${ROOT_DIR}/third_party"
  echo "[SETUP-MAC] Downloading official Microsoft ONNX Runtime (${ORT_PKG})..."
  curl -fL --retry 3 "${ORT_URL}" -o "${TMP_TGZ}"
  tar -xzf "${TMP_TGZ}" -C "${ROOT_DIR}/third_party"
  rm -rf "${ORT_DIR}"
  mv "${ROOT_DIR}/third_party/${ORT_PKG}" "${ORT_DIR}"
  rm -f "${TMP_TGZ}"
  echo "[SETUP-MAC] Installed ONNX Runtime into ${ORT_DIR}"
else
  echo "[SETUP-MAC] Reusing existing ONNX Runtime in ${ORT_DIR}"
fi

echo "[SETUP-MAC] Configuring & building avb_host (CoreAudio + ONNX Runtime CoreML/CPU + AnimeDSP)..."
cmake -S "${ROOT_DIR}" -B "${ROOT_DIR}/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DAVB_ENABLE_ONNXRUNTIME=ON \
  -DONNXRUNTIME_ROOT="${ORT_DIR}"
cmake --build "${ROOT_DIR}/build" --parallel

if [[ "${WITH_PYTHON}" -eq 1 ]]; then
  VENV_DIR="${ROOT_DIR}/.venv"
  if [[ ! -d "${VENV_DIR}" ]]; then
    echo "[SETUP-MAC] Creating project-local Python venv at ${VENV_DIR}..."
    python3 -m venv "${VENV_DIR}"
  fi
  "${VENV_DIR}/bin/pip" install --upgrade pip
  "${VENV_DIR}/bin/pip" install -r "${ROOT_DIR}/python/requirements_mac.txt"
  "${VENV_DIR}/bin/python" "${ROOT_DIR}/python/check_env_mac.py"
fi

echo "[SETUP-MAC] Build complete. Enumerating CoreAudio endpoints:"
"${ROOT_DIR}/build/avb_host" --list-devices || echo "[SETUP-MAC] No active CoreAudio device detected (normal on headless CI runners)."
echo "[SETUP-MAC] Ready! Build native macOS App with: ./scripts/build_app_mac.sh"
