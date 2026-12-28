#!/usr/bin/env bash
# Opens the live dashboard in its own window, starting the monitor if it isn't running.
set -euo pipefail
systemctl --user start room-monitor.service
URL="http://127.0.0.1:${DASHBOARD_PORT:-8088}/"
for _ in $(seq 60); do curl -sfo /dev/null "$URL" && break; sleep 1; done
if command -v chromium >/dev/null; then exec chromium --app="$URL"; else exec xdg-open "$URL"; fi
