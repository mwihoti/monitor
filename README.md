# room-monitor

Watches a room through a network camera (RTSP) and identifies people's activities
(standing, sitting, lying down, falling). Runs locally; no video leaves the network.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env   # then fill in camera settings
```

## Step 1: check the camera connection

```bash
.venv/bin/python snapshot.py 3   # saves 3 frames to snapshots/
```

Camera credentials live in `.env` only. Never commit that file.
