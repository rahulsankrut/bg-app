#!/usr/bin/env bash
set -euo pipefail

CACHE_DIR="${HOME}/.cache/studio-backdrop/ui"
PID_FILE="${CACHE_DIR}/server.pid"
INFO_FILE="${CACHE_DIR}/server.json"

PORT="${STUDIO_BACKDROP_PORT:-}"
if [[ -z "${PORT}" && -f "${INFO_FILE}" ]]; then
  PORT="$(sed -n 's/.*"port"[[:space:]]*:[[:space:]]*\([0-9][0-9]*\).*/\1/p' "${INFO_FILE}" | head -n 1 || true)"
fi
PORT="${PORT:-8765}"

# Try clean HTTP shutdown first (cancels any active jobs gracefully)
if curl -sSf --noproxy '*' --max-time 1 -X POST \
  -H "Content-Type: application/json" \
  -d '{"force":true}' \
  "http://127.0.0.1:${PORT}/api/shutdown" >/dev/null 2>&1; then
  sleep 0.35
  rm -f "${PID_FILE}" "${INFO_FILE}"
  echo "Stopped Studio Backdrop cleanly (port ${PORT})."
  exit 0
fi

# Fallback to PID file if HTTP shutdown wasn't reachable
if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}" 2>/dev/null || true)"
  if [[ -n "${PID}" ]] && kill -0 "${PID}" 2>/dev/null; then
    kill "${PID}" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "${PID}" 2>/dev/null || break
      sleep 0.1
    done
    rm -f "${PID_FILE}" "${INFO_FILE}"
    echo "Stopped Studio Backdrop (PID ${PID})."
    exit 0
  fi
  rm -f "${PID_FILE}" "${INFO_FILE}"
fi

echo "Studio Backdrop is not running."
