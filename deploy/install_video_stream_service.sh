#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
BIN_DIR="${HOME}/.local/bin"
UNIT_DIR="${HOME}/.config/systemd/user"
RESTART_SERVICE=true

case "${1:-}" in
  "") ;;
  --no-restart) RESTART_SERVICE=false ;;
  -h|--help)
    echo "usage: $0 [--no-restart]"
    exit 0
    ;;
  *)
    echo "unknown argument: $1" >&2
    echo "usage: $0 [--no-restart]" >&2
    exit 2
    ;;
esac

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
install -m 0755 "$ROOT/deploy/bangboo-video-frame-clock-publisher" \
  "$BIN_DIR/bangboo-video-frame-clock-publisher"
install -m 0644 "$ROOT/deploy/bangboo-video-stream.service" \
  "$UNIT_DIR/bangboo-video-stream.service"

systemctl --user daemon-reload
systemctl --user enable bangboo-video-stream.service
if [[ "$RESTART_SERVICE" == true ]]; then
  systemctl --user restart bangboo-video-stream.service
  systemctl --user --no-pager --full status bangboo-video-stream.service
else
  echo "installed without restarting bangboo-video-stream.service"
  echo "the optimized pipeline will take effect on the next service restart"
fi
