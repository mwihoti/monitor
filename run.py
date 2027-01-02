"""Run the room monitor.

Examples:
  .venv/bin/python run.py                          # live camera, from .env, with the dashboard
  .venv/bin/python run.py --source clip.mp4        # recorded file, for testing
  .venv/bin/python run.py --no-record              # watch only, save no video
"""
import argparse
import logging
import os
import pathlib
import signal
import sys
import time

import config
import detector as det
import ingest
import orientation
import pipeline as pl
import storage
import telegram

DEFAULT_WEIGHTS = {"openvino": "models/objects_openvino_model", "yolo11n": "yolo11n.pt",
                   "yolo-world": "yolov8s-worldv2.pt"}


def frames_from_file(path: str, fps: float, rotate: int = 0):
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(int(round(src_fps / fps)), 1)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield ingest.orient(frame, rotate)
        i += 1
    cap.release()


def main() -> None:
    env = os.environ.get
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", help="video file to read instead of the camera")
    p.add_argument("--source-rotate", type=int, default=0, choices=[0, 90, 180, 270],
                   help="turn a --source file by this many degrees")
    p.add_argument("--out", default=env("ROOM_OUT", "output"), help="folder for the event log and status")
    p.add_argument("--port", type=int, default=int(env("DASHBOARD_PORT", "8088")),
                   help="dashboard port (0 turns the dashboard off)")
    p.add_argument("--no-record", action="store_true", help="don't save video")
    p.add_argument("--no-photos", action="store_true", help="don't save photos of activities")
    p.add_argument("--plain-photos", action="store_true",
                   help="save photos as the camera sent them, without making them clearer")
    p.add_argument("--retention-days", type=float, default=float(env("RETENTION_DAYS", "7")),
                   help="delete recordings older than N days (0 keeps everything)")
    p.add_argument("--fps", type=float, default=4.0, help="frames per second to process")
    p.add_argument("--max-seconds", type=float, default=None, help="stop after N seconds")
    p.add_argument("--backend", default="openvino", choices=list(DEFAULT_WEIGHTS))
    p.add_argument("--weights", default=None, help="detector weights (defaults by backend)")
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--no-pose", action="store_true", help="skip people tracking and activities")
    p.add_argument("--no-faces", action="store_true", help="don't read facial expressions")
    p.add_argument("--no-hands", action="store_true", help="don't read hand signs")
    p.add_argument("--no-second-opinion", action="store_true",
                   help="believe the object detector without comparing close-ups")
    p.add_argument("--room-model", default=config.room_model(),
                   help="CLIP model for room labels; 'none' uses object cues only")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    weights = args.weights or DEFAULT_WEIGHTS[args.backend]
    if args.backend == "openvino" and not pathlib.Path(weights).exists():
        sys.exit("Models are missing. Run: .venv/bin/python export_models.py")
    out = pathlib.Path(args.out)
    cfg = pl.PipelineConfig(
        out_dir=out,
        fps=args.fps,
        detector=det.DetectorConfig(backend=args.backend, weights=weights, conf=args.conf),
        room_model=args.room_model,
        pose=not args.no_pose,
        faces=not args.no_faces,
        hands=not args.no_hands,
        second_opinion=not args.no_second_opinion,
        retention_days=args.retention_days,
        record=not args.no_record,
        photos=not args.no_photos,
        clear_photos=not args.plain_photos,
        live=not args.source,
        beside=not args.source,
        storage=storage.Storage(
            local_dir=out,
            usb_uuid=env("USB_UUID") or None,
            usb_max_gb=float(env("USB_MAX_GB", "20")),
            local_max_gb=float(env("LOCAL_MAX_GB", "3")),
        ),
    )
    # systemd stops the service with SIGTERM; turn it into a normal exit so the
    # current recording segment is closed properly.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    board = turn = None
    if args.source:
        frames = frames_from_file(args.source, args.fps, args.source_rotate)
    else:
        fixed, saved = config.camera_rotation(), out / "orientation"
        camera = ingest.Camera(config.camera_url(), orientation.load(saved) if fixed is None else fixed,
                               config.camera_clock_box())
        if fixed is None:
            def turn():
                camera.rotate = 180 - camera.rotate
                orientation.save(saved, camera.rotate)
        frames = camera.frames(args.fps)
        if args.port:
            import dashboard
            import depth
            import diary
            import ruler

            board = dashboard.Dashboard(camera, args.port)
            board.depth = depth.DepthReader()
            board.ruler = ruler.Ruler(out)
            board.diary = diary.Diary(out / "events.jsonl")
            board.restarter = config.camera_restarter()
            board.depth.told = lambda raw: board.ruler.learn(raw, time.time())
    monitor = pl.Pipeline(cfg, board.publish if board else None, turn)
    if board and monitor.photos:
        board.find_photo = monitor.photos.find
    if not args.source:
        monitor.trouble, monitor.traces = (lambda: camera.trouble), camera.traces
        monitor.clip = camera.clip
    if board:
        monitor.ruler, board.heat, board.taught = board.ruler, monitor.heat, monitor.taught
    if not args.source:
        messenger = telegram.from_env(lambda: camera.latest()[1])
        if messenger:
            monitor.messenger = messenger
            show = monitor.publish

            def publish(state):
                messenger.know(state)
                if show:
                    show(state)
            monitor.publish = publish
            messenger.start()
    monitor.run(frames, max_seconds=args.max_seconds)


if __name__ == "__main__":
    main()
