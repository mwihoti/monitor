# room-monitor

Watches a room through a network camera (RTSP) and shows, live, who is there, what they are
doing and what objects are around. It also records annotated video and keeps an event log.
Everything runs locally on the laptop's CPU; no video leaves your network.

## The live screen

```bash
deploy/open-dashboard.sh        # or open http://127.0.0.1:8088 in a browser
```

It shows the camera picture with a box around every person and object, a panel for each person
(posture, activity, what is at hand), the list of objects, a sentence describing the room, and
a running log. The page is only reachable from this computer.

A person counts once they have been seen to move. Person-shaped things that never move, such as
clothes on a chair, are drawn in grey as "Unverified shape". Someone who stays completely still
for five minutes also turns grey until they move again. A shape whose face is inside a hat has to walk
before it counts, because a chair with clothes on it can be nudged.

## What it saves

- `room_<date>_<time>.mp4`: annotated H.264 video, five minutes per file. It goes to the
  `room-monitor` folder on the USB drive named by `USB_UUID`, or to `output/` when the drive is
  not plugged in. The drive is tried again at each new file.
- `output/events.jsonl`: one JSON line per change: `room`, `objects`, `arrived`, `left`,
  `activity`, `fall`, and `camera` (the picture was turned the right way up).
- `output/status.json`: the current state, rewritten every five seconds.

Recordings are deleted when older than `RETENTION_DAYS`, or oldest first when they pass
`USB_MAX_GB` (or `LOCAL_MAX_GB` on the laptop) or leave less than 2 GB free. Only files named
`room_*.mp4` in those folders are ever deleted.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt    # ffmpeg must be installed too
cp .env.example .env                         # camera address, credentials, USB drive
.venv/bin/python export_models.py            # downloads and builds the models, once
```

The first run downloads the detector and CLIP weights.

## Usage

```bash
.venv/bin/python run.py                              # live camera from .env
.venv/bin/python run.py --source clip.mp4            # a recorded file, for testing
.venv/bin/python run.py --max-seconds 300            # stop after 5 minutes
.venv/bin/python run.py --backend yolo-world         # open vocabulary (slower)
.venv/bin/python run.py --no-pose                    # objects and room only, no activities
.venv/bin/python snapshot.py 3                       # save 3 frames to check the connection
```

## Design

- `ingest.py` reads the RTSP stream and reconnects when it drops.
- `detector.py` runs YOLO11n detection and ByteTrack tracking. The `yolo-world` backend
  accepts any list of object names.
- `scene.py` labels the room with CLIP zero-shot classification. Labels are the majority vote of
  the last 12 predictions (about a minute), so the banner doesn't flicker. A label is shown only
  when the model is at least 50% confident, otherwise the room is 'unknown'. Object counts act as a
  cross-check.
- `pose.py` runs the YOLO pose model: each person gets a tracking ID, a box and 17 body keypoints.
- `activities.py` labels each person standing, sitting, lying or unknown from the keypoints, using
  torso angle and knee position. A label is the majority of the last five frames. A fall is
  reported when a person goes from upright to lying within two seconds. The thresholds are
  constants at the top of the file, to be tuned on real footage.
- `annotate.py` draws the boxes, skeletons, labels and banners.
- `pipeline.py` ties the stages together and writes the video and events.
- `config.py` builds the camera URL from `.env`. Credentials are never printed.

## Tests

```bash
.venv/bin/python -m unittest discover tests
```

The tests cover the logic that needs no camera or model. Model-based behaviour is checked on
recorded video.

## Privacy

Credentials stay in `.env`, which is git-ignored. Output folders (`output/`, `snapshots/`) are
also ignored, because they contain footage of people.

## Running as a service

The pipeline can run unattended as a systemd user service. It restarts on failure,
reconnects when the camera drops, and deletes recordings older than `RETENTION_DAYS` (default 7).

```bash
deploy/install.sh                         # installs and starts room-monitor.service
systemctl --user status room-monitor      # check it is running
journalctl --user -u room-monitor -f      # follow the logs
cat output/status.json                    # current room, people in view, last frame time
sudo loginctl enable-linger $USER         # keep it running after you log out
```

Recordings and `events.jsonl` go in `output/`. The status file is rewritten every five seconds.
