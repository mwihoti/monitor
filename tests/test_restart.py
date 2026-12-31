"""Tests for restarting a camera whose video hangs. Run: python -m unittest discover tests"""
import http.server
import json
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import dashboard  # noqa: E402
import restart  # noqa: E402

TIME = """<s:Envelope><s:Body><tds:SystemDateAndTime><tt:UTCDateTime><tt:Time><tt:Hour>21</tt:Hour>
<tt:Minute>5</tt:Minute><tt:Second>9</tt:Second></tt:Time><tt:Date><tt:Year>2026</tt:Year>
<tt:Month>12</tt:Month><tt:Day>30</tt:Day></tt:Date></tt:UTCDateTime></s:Body></s:Envelope>"""
DONE = "<s:Envelope><s:Body><tds:SystemRebootResponse/></s:Body></s:Envelope>"


class FakeCamera:
    """Answers like the control service of a camera."""

    def __init__(self, status=200, done=DONE):
        self.asked = []
        camera = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"])).decode()
                camera.asked.append(body)
                restarting = "SystemReboot" in body
                data = (done if restarting else TIME).encode()
                self.send_response(status if restarting else 200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class WordsTests(unittest.TestCase):
    def test_camera_clock_is_used(self):
        self.assertEqual(restart.clock(TIME), "2026-12-30T21:05:09Z")

    def test_own_clock_without_an_answer(self):
        self.assertRegex(restart.clock("nothing"), r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")

    def test_digest_is_the_standard_one(self):
        # The example from the ONVIF programmer's guide.
        nonce = restart.base64.b64decode("LKqI6G/AikKCQrN0zqZFlg==")
        self.assertEqual(restart.digest("userpassword", nonce, "2010-09-16T07:50:45Z"),
                         "tuOSpGlFlIXsozq4HFNeeGeFLEI=")

    def test_password_is_never_sent(self):
        text = restart.signed("me", "s3cret", "2026-12-30T21:05:09Z")
        self.assertIn("<Username>me</Username>", text)
        self.assertNotIn("s3cret", text)

    def test_name_cannot_break_the_request(self):
        self.assertIn("a&lt;b", restart.signed("a<b", "x", "now"))

    def test_nothing_is_signed_without_a_name(self):
        self.assertEqual(restart.signed("", "", "now"), "")


class RestarterTests(unittest.TestCase):
    def camera(self, **kw):
        camera = FakeCamera(**kw)
        self.addCleanup(camera.close)
        return camera, restart.Restarter("127.0.0.1", "me", "s3cret", camera.port)

    def test_camera_is_asked_to_restart(self):
        camera, restarter = self.camera()
        restarter.restart()
        self.assertEqual(len(camera.asked), 2)
        self.assertIn("SystemReboot", camera.asked[1])
        self.assertIn("2026-12-30T21:05:09Z", camera.asked[1])

    def test_not_twice_in_a_row(self):
        camera, restarter = self.camera()
        restarter.restart()
        with self.assertRaisesRegex(restart.Refused, "still starting"):
            restarter.restart()
        self.assertEqual(len(camera.asked), 2)

    def test_again_after_a_while(self):
        camera, restarter = self.camera()
        restarter.restart()
        later = restarter.now() + restart.AGAIN_SECONDS + 1
        restarter.now = lambda: later
        restarter.restart()
        self.assertEqual(len(camera.asked), 4)

    def test_refusal_is_told(self):
        _, restarter = self.camera(status=400)
        with self.assertRaisesRegex(restart.Refused, "refused"):
            restarter.restart()

    def test_failure_can_be_tried_again_at_once(self):
        _, restarter = self.camera(done="<nothing/>")
        for _ in range(2):
            with self.assertRaisesRegex(restart.Refused, "did not understand"):
                restarter.restart()

    def test_camera_that_is_gone(self):
        camera = FakeCamera()
        camera.close()
        with self.assertRaisesRegex(restart.Refused, "does not answer"):
            restart.Restarter("127.0.0.1", port=camera.port).restart()


class ButtonTests(unittest.TestCase):
    def setUp(self):
        class Camera:
            def latest(self, after=-1, timeout=5.0):
                return 1, np.zeros((36, 64, 3), np.uint8)

        class Restarter:
            times, why = 0, None

            def restart(self):
                if self.why:
                    raise restart.Refused(self.why)
                self.times += 1

        self.board = dashboard.Dashboard(Camera(), 0)
        self.board.restarter = self.restarter = Restarter()
        self.addCleanup(self.board.server.server_close)
        self.addCleanup(self.board.server.shutdown)

    def post(self, data, **headers):
        port = self.board.server.server_address[1]
        request = urllib.request.Request(f"http://127.0.0.1:{port}/camera", json.dumps(data).encode(),
                                         {"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(request, timeout=5) as reply:
                return reply.status, json.load(reply)
        except urllib.error.HTTPError as error:
            with error:
                text = error.read()
                return error.code, json.loads(text) if text.startswith(b"{") else None

    def test_button_restarts(self):
        self.assertEqual(self.post({"restart": True}), (200, {"restarting": True}))
        self.assertEqual(self.restarter.times, 1)

    def test_anything_else_does_nothing(self):
        for data in ({}, {"restart": "yes"}, [], 3):
            self.assertEqual(self.post(data)[0], 400, data)
        self.assertEqual(self.restarter.times, 0)

    def test_reason_reaches_the_page(self):
        self.restarter.why = "The camera refused."
        self.assertEqual(self.post({"restart": True}), (400, {"error": "The camera refused."}))

    def test_other_websites_cannot_restart_it(self):
        self.assertEqual(self.post({"restart": True}, **{"Sec-Fetch-Site": "cross-site"})[0], 403)
        self.assertEqual(self.post({"restart": True}, **{"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.restarter.times, 0)

    def test_no_camera_no_button(self):
        self.board.restarter = None
        self.assertEqual(self.post({"restart": True})[0], 404)


if __name__ == "__main__":
    unittest.main()
