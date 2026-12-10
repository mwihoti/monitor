#!/usr/bin/env bash
# Installs and starts the room-monitor user service.
# Requires the .venv and .env to be set up first (see README).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"

if [ ! -x "$ROOT/.venv/bin/python" ]; then
  echo "Missing $ROOT/.venv. Create it first (see README)." >&2
  exit 1
fi
if [ ! -f "$ROOT/.env" ]; then
  echo "Missing $ROOT/.env. Copy .env.example and fill it in." >&2
  exit 1
fi

mkdir -p "$UNIT_DIR" "$ROOT/output"
sed "s#%h#$HOME#g" "$ROOT/deploy/room-monitor.service" > "$UNIT_DIR/room-monitor.service"
systemctl --user daemon-reload
systemctl --user enable --now room-monitor.service
systemctl --user --no-pager status room-monitor.service | head -5
echo
echo "Logs:   journalctl --user -u room-monitor -f"
echo "Status: cat $ROOT/output/status.json"
echo "To keep running after logout: sudo loginctl enable-linger $USER"
