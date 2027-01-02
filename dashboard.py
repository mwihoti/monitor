"""The live screen: a small web server on this computer only (http://127.0.0.1:8088).

  /             the page
  /live.mjpg    the camera picture
  /state        everything the system currently sees, pushed as it changes
  /photos/...   the newest photos of what people were doing
  /views.js     the ways of seeing the picture: 3D, robot, X-ray, black and white
  /maths.js     the measurements drawn over it
  /overlays.js  arrows, predictions, the heat map and the ruler
  /heat         where people spent their time, today or over the last week
  /ruler        what was measured in centimetres; POST adds a measurement or removes one
  /diary        what happened on one day, as a page; /diary.json?day=2027-01-02 is what it shows
  /hd.js        the improved picture: 1080p, 2K and 4K
  /names.js     telling the monitor what things are
  /names        the things that somebody named; POST names one, hides one or forgets one
  /camera       POST restarts the camera, for when its video hangs
  /depth.png    how far away everything in the live picture is, for the 3D views
  /depth/...    the same for one photo

It listens on the loopback address, so the camera is not exposed to the network.
"""
import json
import logging
import pathlib
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Optional
from urllib.parse import parse_qs, urlsplit

import cv2

import vocabulary

log = logging.getLogger(__name__)

STATIC = pathlib.Path(__file__).with_name("static")
PAGES = {"/": ("index.html", "text/html; charset=utf-8"),
         "/diary": ("diary.html", "text/html; charset=utf-8"),
         "/views.js": ("views.js", "text/javascript; charset=utf-8"),
         "/maths.js": ("maths.js", "text/javascript; charset=utf-8"),
         "/overlays.js": ("overlays.js", "text/javascript; charset=utf-8"),
         "/hd.js": ("hd.js", "text/javascript; charset=utf-8"),
         "/names.js": ("names.js", "text/javascript; charset=utf-8")}
LONGEST_REQUEST = 4096      # bytes
VIDEO_FPS = 12
VIDEO_WIDTH = 1280
JPEG_QUALITY = 92           # never leaves this computer, so it needn't be small


class Dashboard:
    def __init__(self, camera, port: int = 8088):
        self.camera = camera
        self.port = port
        self.find_photo: Callable[[str], Optional[pathlib.Path]] = lambda name: None
        self.depth = None       # a depth.DepthReader, for the 3D views
        self.ruler = None       # a ruler.Ruler, for sizes in centimetres
        self.heat = None        # a heat.HeatMap
        self.diary = None       # a diary.Diary
        self.taught = None      # a teach.Taught, the things that somebody named
        self.restarter = None   # a restart.Restarter, for a camera whose video hangs
        self._state: Optional[bytes] = None
        self._version = 0
        self._cond = threading.Condition()
        self._jpeg = (0, b"")
        self._jpeg_lock = threading.Lock()
        board = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                board._serve(self)

            def do_POST(self):
                board._receive(self)

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, name="dashboard", daemon=True).start()
        log.info("Dashboard: http://127.0.0.1:%d", port)

    def publish(self, state: dict) -> None:
        data = json.dumps(state, default=float).encode()
        with self._cond:
            self._state = data
            self._version += 1
            self._cond.notify_all()

    def _serve(self, req: BaseHTTPRequestHandler) -> None:
        if not self._allowed(req):
            return
        path = req.path.split("?", 1)[0]
        try:
            if path in PAGES:
                self._page(req, *PAGES[path])
            elif path == "/state":
                self._stream_state(req)
            elif path == "/live.mjpg":
                self._stream_video(req)
            elif path.startswith("/photos/"):
                self._photo(req, path[len("/photos/"):])
            elif path == "/heat" and self.heat is not None:
                days = parse_qs(urlsplit(req.path).query).get("days", ["1"])[0]
                self._json(req, self.heat.total(7 if days == "7" else 1, time.time()))
            elif path == "/diary.json" and self.diary is not None:
                self._diary(req)
            elif path == "/ruler" and self.ruler is not None:
                self._json(req, self.ruler.describe())
            elif path == "/names" and self.taught is not None:
                self._json(req, self._names())
            elif path == "/depth.png":
                self._live_depth(req)
            elif path.startswith("/depth/"):
                self._photo_depth(req, path[len("/depth/"):])
            else:
                req.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _diary(self, req) -> None:
        day = parse_qs(urlsplit(req.path).query).get("day", [None])[0]
        try:
            self._json(req, self.diary.day(day, time.time()))
        except (ValueError, OverflowError):
            self._json(req, {"error": "This is not a day."}, 400)

    @staticmethod
    def _allowed(req) -> bool:
        """Only pages opened directly on this machine may use the camera, not other websites."""
        host = (req.headers.get("Host") or "").rsplit(":", 1)[0]
        if host in ("127.0.0.1", "localhost") and req.headers.get("Sec-Fetch-Site") != "cross-site":
            return True
        req.send_error(403)
        return False

    def _receive(self, req) -> None:
        """Something the page asks for. Other websites can't send JSON here without being asked first,
        which this server never agrees to."""
        if not self._allowed(req):
            return
        takers = {"/ruler": self.ruler and self._take_measure, "/camera": self.restarter and self._restart,
                  "/names": self.taught and self._take_name}
        take = takers.get(req.path)
        if not take:
            req.send_error(404)
            return
        if (req.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
            req.send_error(415)
            return
        try:
            length = int(req.headers.get("Content-Length") or 0)
            if not 0 < length <= LONGEST_REQUEST:
                raise ValueError("The request is too long or empty.")
            asked = json.loads(req.rfile.read(length))
            if not isinstance(asked, dict):
                raise TypeError("a request is a set of names with values")
            answer = take(asked)
        except (ValueError, KeyError, TypeError) as exc:
            unclear = isinstance(exc, (json.JSONDecodeError, KeyError, TypeError))
            self._json(req, {"error": "Something is missing in this request." if unclear else str(exc)}, 400)
            return
        self._json(req, answer)

    def _restart(self, asked: dict) -> dict:
        if asked["restart"] is not True:
            raise ValueError("Nothing to do.")
        self.restarter.restart()
        return {"restarting": True}

    def _names(self) -> dict:
        """The things that were named, and words to choose from."""
        return {"taught": self.taught.describe(), "words": sorted(set(vocabulary.PROMPTS.values()) - {"person"})}

    def _take_name(self, asked: dict) -> dict:
        """A name for what is in a box, a thing to hide, or a name to forget."""
        if "remove" in asked:
            self.taught.remove(int(asked["remove"]))
            return self._names()
        frame = self.camera.latest()[1]
        if frame is None:
            raise ValueError("There is no picture from the camera.")
        self.taught.add(asked.get("name"), asked["box"], frame, time.time(), hidden=asked.get("hide") is True)
        return self._names()

    def _take_measure(self, asked: dict) -> dict:
        """A new measurement, or one to remove."""
        if "remove" in asked:
            self.ruler.remove(int(asked["remove"]))
        else:
            self._measure(asked)
        return self.ruler.describe()

    def _measure(self, asked: dict) -> None:
        if self.depth is None or not self.depth.available():
            raise ValueError("The depth model is missing. Run export_models.py once.")
        frame = self.camera.latest()[1]
        if frame is None:
            raise ValueError("There is no picture from the camera.")
        self.ruler.add(asked["a"], asked["b"], asked["cm"], (frame.shape[1], frame.shape[0]),
                       self.depth.raw(frame), time.time())

    def _json(self, req, data: dict, status: int = 200) -> None:
        body = json.dumps(data).encode()
        self._headers(req, "application/json", len(body), status)
        req.wfile.write(body)

    @staticmethod
    def _headers(req, content_type: str, length: Optional[int] = None, status: int = 200) -> None:
        req.send_response(status)
        req.send_header("Content-Type", content_type)
        req.send_header("Cache-Control", "no-store")
        req.send_header("X-Frame-Options", "DENY")
        req.send_header("X-Content-Type-Options", "nosniff")
        if length is not None:
            req.send_header("Content-Length", str(length))
        req.end_headers()

    def _page(self, req, file: str, content_type: str) -> None:
        body = (STATIC / file).read_bytes()
        self._headers(req, content_type, len(body))
        req.wfile.write(body)

    def _live_depth(self, req) -> None:
        if not self._can_measure(req):
            return
        frame = self.camera.latest()[1]
        if frame is None:
            req.send_error(404, "No picture")
            return
        self._grey(req, self.depth.live(frame))

    def _photo_depth(self, req, name: str) -> None:
        if not self._can_measure(req):
            return
        path = self.find_photo(name)
        picture = cv2.imread(str(path)) if path else None
        if picture is None:
            req.send_error(404)
            return
        self._grey(req, self.depth.still(picture))

    def _can_measure(self, req) -> bool:
        if self.depth is not None and self.depth.available():
            return True
        req.send_error(503, "The depth model is missing")
        return False

    def _grey(self, req, grey) -> None:
        """Send a depth picture. PNG, because JPEG would blur the edges of things."""
        body = cv2.imencode(".png", grey, [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].tobytes()
        self._headers(req, "image/png", len(body))
        req.wfile.write(body)

    def _photo(self, req, name: str) -> None:
        path = self.find_photo(name)
        try:
            body = path.read_bytes() if path else None
        except OSError:         # deleted, or the drive was unplugged
            body = None
        if body is None:
            req.send_error(404)
            return
        self._headers(req, "image/jpeg", len(body))
        req.wfile.write(body)

    def _stream_state(self, req) -> None:
        self._headers(req, "text/event-stream")
        seen = 0
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._version > seen, timeout=10)
                data, fresh, seen = self._state, self._version > seen, self._version
            req.wfile.write(b"data: " + data + b"\n\n" if fresh and data else b": waiting\n\n")
            req.wfile.flush()

    def _encode(self, seq: int, frame) -> bytes:
        """JPEG for a frame, made once however many screens are open."""
        with self._jpeg_lock:
            if self._jpeg[0] != seq:
                h, w = frame.shape[:2]
                if w > VIDEO_WIDTH:
                    frame = cv2.resize(frame, (VIDEO_WIDTH, h * VIDEO_WIDTH // w))
                ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                self._jpeg = (seq, data.tobytes() if ok else b"")
            return self._jpeg[1]

    def _stream_video(self, req) -> None:
        self._headers(req, "multipart/x-mixed-replace; boundary=frame")
        seq = -1
        while True:
            started = time.monotonic()
            seq, frame = self.camera.latest(seq)
            if frame is None:
                continue
            jpeg = self._encode(seq, frame)
            req.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                            % len(jpeg) + jpeg + b"\r\n")
            req.wfile.flush()
            time.sleep(max(0.0, 1 / VIDEO_FPS - (time.monotonic() - started)))
