#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PI_HOST="${1:-}"
PI_USER="${2:-onana}"
SSH_KEY_INPUT="${3:-$HOME/.ssh/id_ed25519}"
LOCAL_PORT="${4:-18765}"
REMOTE_PORT="${5:-8878}"

if [[ -z "$PI_HOST" ]]; then
    echo "usage: $0 PI_HOST [PI_USER] [SSH_KEY] [LOCAL_PORT] [REMOTE_PORT]" >&2
    exit 2
fi
if [[ ! "$PI_HOST" =~ ^[A-Za-z0-9._:-]+$ ]]; then
    echo "PI_HOST contains unsupported characters" >&2
    exit 2
fi
if [[ ! "$PI_USER" =~ ^[A-Za-z_][A-Za-z0-9_-]*$ ]]; then
    echo "PI_USER contains unsupported characters" >&2
    exit 2
fi
if [[ ! "$LOCAL_PORT" =~ ^[0-9]+$ || ! "$REMOTE_PORT" =~ ^[0-9]+$ ]]; then
    echo "ports must be integers" >&2
    exit 2
fi
if (( LOCAL_PORT < 1024 || LOCAL_PORT > 65535 || REMOTE_PORT < 1 || REMOTE_PORT > 65535 )); then
    echo "port is outside the allowed range" >&2
    exit 2
fi

SSH_KEY="$(readlink -f -- "$SSH_KEY_INPUT")"
if [[ ! -f "$SSH_KEY" ]]; then
    echo "SSH private key not found: $SSH_KEY" >&2
    exit 2
fi
if ! ssh-keygen -F "$PI_HOST" >/dev/null 2>&1; then
    echo "No trusted host key for $PI_HOST in known_hosts." >&2
    echo "Verify the Raspberry Pi fingerprint, then connect once with:" >&2
    echo "  ssh -i '$SSH_KEY' '$PI_USER@$PI_HOST' true" >&2
    exit 2
fi

USER_SYSTEMD_DIR="$HOME/.config/systemd/user"
BANGBOO_CONFIG_DIR="$HOME/.config/bangboo"
SERVICE_TARGET="$USER_SYSTEMD_DIR/bangboo-vision-tunnel.service"
ENV_TARGET="$BANGBOO_CONFIG_DIR/remote-vision-tunnel.env"

install -d -m 700 -- "$USER_SYSTEMD_DIR" "$BANGBOO_CONFIG_DIR"
install -m 644 -- "$ROOT/deploy/systemd/bangboo-vision-tunnel.service" "$SERVICE_TARGET"
install -m 600 -- "$ROOT/deploy/systemd/bangboo-vision-tunnel.env.example" "$ENV_TARGET"
sed -i \
    -e "s|@PI_HOST@|$PI_HOST|g" \
    -e "s|@PI_USER@|$PI_USER|g" \
    -e "s|@SSH_KEY@|$SSH_KEY|g" \
    -e "s|@LOCAL_PORT@|$LOCAL_PORT|g" \
    -e "s|@REMOTE_PORT@|$REMOTE_PORT|g" \
    "$ENV_TARGET"

systemctl --user daemon-reload
systemctl --user enable --now bangboo-vision-tunnel.service
systemctl --user --no-pager --full status bangboo-vision-tunnel.service

echo "Tunnel installed: 127.0.0.1:$LOCAL_PORT -> $PI_HOST:127.0.0.1:$REMOTE_PORT"
echo "To keep the user service running after logout, an administrator may run:"
echo "  sudo loginctl enable-linger '$USER'"
