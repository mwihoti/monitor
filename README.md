# room-monitor

Watches a room through a network camera (RTSP). It detects the objects and people in view,
labels the room (bedroom, kitchen, living room, ...), and writes an annotated video plus an
event log. Everything runs locally; no video leaves your network.

## What it outputs

- `output/room_<timestamp>.mp4`: annotated video, one file per segment (default 60 s).
  Each frame has a box and tracking ID for every detected object, and a banner with the room
  label and its confidence.
- `output/events.jsonl`: one JSON line per change, such as `room` (the room label changed) and
  `objects` (the set of objects in view changed).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env    # fill in the camera address and credentials
```

The first run downloads the detector and CLIP weights.

