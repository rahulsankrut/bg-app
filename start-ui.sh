#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="${REPO_ROOT}/studio-backdrop/engine"
UI_PY="${REPO_ROOT}/ui.py"

# 1. Prefer pre-synced engine virtualenv if present
if [[ -x "${ENGINE_DIR}/.venv/bin/python" ]]; then
  exec "${ENGINE_DIR}/.venv/bin/python" "${UI_PY}" "$@"
fi

# 2. Allow zero-network startup if system python3 already has onnxruntime + numpy + PIL + ffmpeg
if [[ "${STUDIO_BACKDROP_FORCE_UV:-0}" != "1" ]] && command -v python3 >/dev/null 2>&1; then
  if python3 -c "import onnxruntime, numpy, PIL" >/dev/null 2>&1; then
    if command -v ffmpeg >/dev/null 2>&1 || python3 -c "import imageio_ffmpeg" >/dev/null 2>&1; then
      exec python3 "${UI_PY}" "$@"
    fi
  fi
fi

# 3. Otherwise use uv to auto-provision Python 3.12 + prebuilt Intel Mac / Apple Silicon wheels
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
  exec "${UV_BIN}" run --quiet --project "${ENGINE_DIR}" --python 3.12 python "${UI_PY}" "$@"
fi

echo "Error: 'uv' was not found. Install uv first:" >&2
echo "  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
exit 1
