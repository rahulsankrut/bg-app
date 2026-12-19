#!/usr/bin/env bash
set -euo pipefail

PLUGIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="${PLUGIN_DIR}/engine"

# 1. Prefer the plugin's own pre-synced virtualenv if present (zero startup overhead)
if [[ -x "${ENGINE_DIR}/.venv/bin/studio-backdrop" ]]; then
  exec "${ENGINE_DIR}/.venv/bin/studio-backdrop" "$@"
fi

# 2. If system python3 already has onnxruntime + numpy + PIL + ffmpeg (or imageio_ffmpeg),
#    allow instant zero-network execution when STUDIO_BACKDROP_FORCE_UV is not set.
if [[ "${STUDIO_BACKDROP_FORCE_UV:-0}" != "1" ]] && command -v python3 >/dev/null 2>&1; then
  if python3 -c "import onnxruntime, numpy, PIL" >/dev/null 2>&1; then
    if command -v ffmpeg >/dev/null 2>&1 || python3 -c "import imageio_ffmpeg" >/dev/null 2>&1; then
      PYTHONPATH="${ENGINE_DIR}${PYTHONPATH:+:${PYTHONPATH}}" exec python3 -m studio_backdrop.cli "$@"
    fi
  fi
fi

# 3. Otherwise use uv to auto-provision Python 3.12 + Intel Mac x86_64 prebuilt wheels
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

if [[ -n "${UV_BIN}" ]]; then
  exec "${UV_BIN}" run --quiet --project "${ENGINE_DIR}" --python 3.12 studio-backdrop "$@"
fi

echo "Error: Neither 'uv' nor a Python environment with onnxruntime/numpy/Pillow was found." >&2
echo "Run '${PLUGIN_DIR}/install.sh' on your personal Mac, or install uv with:" >&2
echo "  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
exit 1
