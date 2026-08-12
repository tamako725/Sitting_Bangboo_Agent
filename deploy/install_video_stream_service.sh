#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="${HOME}/.local/bin"
UNIT_DIR="${HOME}/.config/systemd/user"

if ! command -v rpicam-vid >/dev/null 2>&1; then
  echo "rpicam-vid not found; install Raspberry Pi camera applications first." >&2
  exit 1
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ffmpeg not found; install it with: sudo apt install ffmpeg" >&2
  exit 1
fi

install -d -m 0755 "$BIN_DIR" "$UNIT_DIR"
install -m 0755 "$ROOT/deploy/bangboo-video-stream" \
  "$BIN_DIR/bangboo-video-stream"
install -m 0644 "$ROOT/deploy/bangboo-video-stream.service" \
  "$UNIT_DIR/bangboo-video-stream.service"

systemctl --user daemon-reload
systemctl --user enable --now bangboo-video-stream.service
systemctl --user --no-pager --full status bangboo-video-stream.service
