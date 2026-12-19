#!/usr/bin/env bash
set -euo pipefail

# One-command installer for personal laptop (macOS Intel x86_64, Apple Silicon, or Linux).
# Copies the self-contained plugin into ~/.gemini/config/plugins/studio-backdrop,
# prepares the isolated Python 3.12 environment, and optionally pre-downloads the 14 MB matting model.

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_ROOT="${HOME}/.gemini/config/plugins"
TARGET_DIR="${TARGET_ROOT}/studio-backdrop"

SKIP_DOWNLOAD=0
LINK_MODE=0
for arg in "$@"; do
  case "$arg" in
    --skip-model-download) SKIP_DOWNLOAD=1 ;;
    --symlink) LINK_MODE=1 ;;
    -h|--help)
      echo "Usage: ./install.sh [--symlink] [--skip-model-download]"
      echo "  --symlink              Symlink this folder into ~/.gemini/config/plugins/ instead of copying"
      echo "  --skip-model-download  Skip pre-downloading the 14 MB RVM model (downloads on first render)"
      exit 0
      ;;
  esac
done

echo "==> Installing Studio Backdrop Antigravity plugin..."
mkdir -p "${TARGET_ROOT}"

if [[ "${SRC_DIR}" == "${TARGET_DIR}" ]]; then
  echo "    Already located at ${TARGET_DIR}."
elif [[ "${LINK_MODE}" -eq 1 ]]; then
  rm -rf "${TARGET_DIR}"
  ln -s "${SRC_DIR}" "${TARGET_DIR}"
  echo "    Symlinked ${SRC_DIR} -> ${TARGET_DIR}"
else
  rm -rf "${TARGET_DIR}"
  mkdir -p "${TARGET_DIR}"
  # Copy plugin files while excluding local caches / virtualenvs
  rsync -a \
    --exclude ".venv" \
    --exclude "__pycache__" \
    --exclude "*.pyc" \
    --exclude ".pytest_cache" \
    --exclude ".DS_Store" \
    "${SRC_DIR}/" "${TARGET_DIR}/"
  echo "    Copied plugin bundle -> ${TARGET_DIR}"
fi

chmod +x "${TARGET_DIR}/run.sh" "${TARGET_DIR}/install.sh"

# Ensure uv is available
UV_BIN=""
for candidate in \
  "$(command -v uv 2>/dev/null || true)" \
  "${HOME}/.local/bin/uv" \
  "${HOME}/.cargo/bin/uv" \
  "/usr/local/bin/uv" \
  "/opt/homebrew/bin/uv"
do
  if [[ -n "${candidate}" && -x "${candidate}" ]]; then
    UV_BIN="${candidate}"
    break
  fi
done

if [[ -z "${UV_BIN}" ]]; then
  echo "==> 'uv' not found. Installing uv (fast standalone Python package manager)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  UV_BIN="${HOME}/.local/bin/uv"
fi

echo "==> Provisioning isolated Python 3.12 environment (Intel Mac x86_64 & Apple Silicon compatible)..."
"${UV_BIN}" sync --project "${TARGET_DIR}/engine" --python 3.12

if [[ "${SKIP_DOWNLOAD}" -eq 0 ]]; then
  echo "==> Running preflight check & downloading default RVM MobileNetV3 model (~14 MB)..."
  "${TARGET_DIR}/run.sh" doctor --download-model
else
  echo "==> Running preflight check..."
  "${TARGET_DIR}/run.sh" doctor
fi

echo ""
echo "Studio Backdrop is installed and ready!"
echo "Open Antigravity on this laptop and try:"
echo '  "Preview all studio presets on ~/Movies/my-talk.mp4"'
echo '  "Batch replace the backgrounds for all videos in ~/Movies/raw_clips using warm-minimalist-office"'
