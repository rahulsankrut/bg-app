#!/usr/bin/env bash
set -euo pipefail

PID_FILE="${HOME}/.cache/studio-backdrop/ui/server.pid"

# Try clean HTTP shutdown first (cancels any active jobs gracefully)
if curl -sSf --noproxy '*' --max-time 1 -X POST \
  -H "Content-Type: application/json" \
  -d '{"force":true}' \
  "http://127.0.0.1:${STUDIO_BACKDROP_PORT:-8765}/api/shutdown" >/dev/null 2>&1; then
  echo "Stopped Studio Backdrop cleanly."
  exit 0
fi

# Fallback to PID file if port differed
if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}" 2>/dev/null || true)"
  if [[ -n "${PID}" ]] && kill -0 "${PID}" 2>/dev/null; then
    kill "${PID}" 2>/dev/null || true
    rm -f "${PID_FILE}"
    echo "Stopped Studio Backdrop (PID ${PID})."
    exit 0
  fi
  rm -f "${PID_FILE}"
fi

echo "Studio Backdrop is not running."
