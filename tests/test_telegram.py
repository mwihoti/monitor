"""Tests for the Telegram messages, against a small server that plays Telegram."""
import json
import os
import pathlib
import stat
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pipeline  # noqa: E402
import telegram  # noqa: E402

TOKEN = "123:secret"
FRAME = np.zeros((36, 64, 3), np.uint8)


class Server:
    def __init__(self):
        self.calls, self.answers = [], []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                outer.calls.append((self.path, self.headers["Content-Type"], body))
                code, answer = outer.answers.pop(0) if outer.answers else (200, {"ok": True, "result": {}})
                data = json.dumps(answer).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.http = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.bot = telegram.Bot(TOKEN, f"http://127.0.0.1:{self.http.server_port}")

    def close(self):
        self.http.shutdown()
        self.http.server_close()


class BotTests(unittest.TestCase):
    def setUp(self):
        self.server = Server()
        self.addCleanup(self.server.close)

    def test_text(self):
        self.server.bot.text("7", "hello")
        path, _, body = self.server.calls[0]
        self.assertEqual(path, f"/bot{TOKEN}/sendMessage")
        self.assertEqual(json.loads(body), {"chat_id": "7", "text": "hello"})

    def test_picture(self):
        self.server.bot.picture("7", b"\xff\xd8jpeg", "caption é")
        path, kind, body = self.server.calls[0]
        self.assertTrue(path.endswith("/sendPhoto"))
        self.assertIn("multipart/form-data", kind)
        for part in (b"\xff\xd8jpeg", "caption é".encode(), b'name="chat_id"\r\n\r\n7\r\n'):
            self.assertIn(part, body)

    def test_new_messages(self):
        self.server.answers = [(200, {"ok": True, "result": [{"update_id": 5}]})]
        self.assertEqual(self.server.bot.messages(4, 0), [{"update_id": 5}])
        asked = json.loads(self.server.calls[0][2])
        self.assertEqual((asked["offset"], asked["timeout"]), (5, 0))

    def test_name(self):
        self.server.answers = [(200, {"ok": True, "result": {"username": "room_bot"}})]
        self.assertEqual(self.server.bot.name(), "room_bot")

    def test_refused(self):
        self.server.answers = [(403, {"ok": False, "description": "bot was blocked"})]
        with self.assertRaises(telegram.TelegramError) as caught:
            self.server.bot.text("7", "x")
        self.assertTrue(caught.exception.for_good)
        self.assertEqual(str(caught.exception), "bot was blocked")

    def test_too_many(self):
        self.server.answers = [(429, {"description": "slow down", "parameters": {"retry_after": 9}})]
        with self.assertRaises(telegram.TelegramError) as caught:
            self.server.bot.text("7", "x")
        self.assertEqual(caught.exception.wait, 9)
        self.assertFalse(caught.exception.for_good)

    def test_the_token_is_never_told(self):
        bot = telegram.Bot(TOKEN, "http://127.0.0.1:1")
        with self.assertRaises(telegram.TelegramError) as caught:
            bot.text("7", "x")
        self.assertNotIn("secret", str(caught.exception))
        self.assertIsNone(caught.exception.__cause__)


class ChoiceTests(unittest.TestCase):
    def setUp(self):
        self.choice = telegram.Choice()

    def test_an_activity_has_to_last(self):
        self.choice.add(0, "activity", "Person 1 is walking", 1)
        self.assertIsNone(self.choice.take(1))
        self.choice.add(2, "activity", "Person 1 is sitting", 1)
        self.assertIsNone(self.choice.take(5))
        self.assertEqual(self.choice.take(7).text, "Person 1 is sitting")
        self.assertIsNone(self.choice.take(60))

    def test_gap_between_activities(self):
        self.choice.add(0, "activity", "a", 1)
        self.choice.add(0, "activity", "b", 2)
        self.assertEqual(self.choice.take(5).text, "a")
        self.assertIsNone(self.choice.take(10))
        self.assertEqual(self.choice.take(5 + telegram.GAP).text, "b")

    def test_same_activity_is_told_once(self):
        self.choice.add(0, "activity", "a", 1)
        self.choice.take(5)
        self.choice.add(50, "activity", "a", 1)
        self.assertIsNone(self.choice.take(60))
        self.choice.add(400, "activity", "a", 1)
        self.assertIsNotNone(self.choice.take(405))

    def test_being_in_the_room_is_no_news(self):
        self.choice.add(0, "activity", "Person 1 is in the room", 1)
        self.assertIsNone(self.choice.take(5))

    def test_arrivals_do_not_wait(self):
        self.choice.last = 0
        self.choice.add(1, "arrived", "Person 1 detected", 1)
        self.assertEqual(self.choice.take(1).kind, "arrived")

    def test_flickering_arrival(self):
        for t in (0, 5, 10):
            self.choice.add(t, "arrived", "Person 1 is back", 1)
        self.assertIsNotNone(self.choice.take(10))
        self.assertIsNone(self.choice.take(10))

    def test_somebody_who_left_does_nothing_more(self):
        self.choice.add(0, "activity", "a", 1)
        self.choice.add(1, "left", "Person 1 left the view", 1)
        self.assertEqual(self.choice.take(9).kind, "left")
        self.assertIsNone(self.choice.take(60))

    def test_old_news_is_dropped(self):
        self.choice.add(0, "arrived", "a", 1)
        self.choice.add(0, "activity", "b", 1)
        self.assertIsNone(self.choice.take(telegram.STALE + 1))

    def test_small_things_are_not_told(self):
        for kind in ("condition", "touch", "gesture", "motion", "expression", "objects", "photo"):
            self.choice.add(0, kind, "x", 1)
        self.assertIsNone(self.choice.take(10))


class MessengerTests(unittest.TestCase):
    def setUp(self):
        self.bot = mock.Mock(spec=telegram.Bot)
        self.m = telegram.Messenger(self.bot, "7", lambda: FRAME)

    def say(self, text, chat=7, now=1000.0):
        self.m.answer({"chat": {"id": chat}, "text": text}, now)

    def test_activity_with_a_picture(self):
        self.m.event(0, "activity", "Person 1 is lifting a leg", 1)
        self.assertTrue(self.m.send_next(5))
        chat, jpeg, words = self.bot.picture.call_args[0]
        self.assertEqual(chat, "7")
        self.assertEqual(jpeg[:2], b"\xff\xd8")
        self.assertIn("lifting a leg", words)

    def test_without_a_picture_the_words_go(self):
        self.m.frame = lambda: None
        self.m.event(0, "fall", "Possible fall", 1)
        self.m.send_next(0)
        self.bot.text.assert_called_once()

    def test_failed_alarm_is_tried_again(self):
        self.bot.picture.side_effect = [telegram.TelegramError("away"), None]
        self.m.event(0, "fall", "Possible fall", 1)
        with self.assertRaises(telegram.TelegramError):
            self.m.send_next(0)
        self.assertTrue(self.m.send_next(5))

    def test_strangers_get_nothing(self):
        self.say("/snapshot", chat=8)
        self.m.answer({}, 0)
        self.assertEqual(self.bot.method_calls, [])

    def test_snapshot(self):
        self.m.know({"t": 999, "online": True, "summary": "Nobody."})
        self.say("/snapshot@room_bot")
        self.bot.picture.assert_called_once()

    def test_no_old_picture_while_the_camera_is_away(self):
        self.m.know({"t": 999, "online": False})
        self.say("/snapshot")
        self.bot.picture.assert_not_called()
        self.assertIn("no picture", self.bot.text.call_args[0][1])

    def test_status(self):
        self.m.know({"t": 999, "online": True, "summary": "One person.",
                     "people": [{"id": 1, "doing": "sitting", "verified": True},
                                {"id": 2, "doing": "?", "verified": False}]})
        self.say("/status")
        self.assertEqual(self.bot.text.call_args[0][1], "One person.\nPerson 1: sitting")

    def test_status_that_is_old(self):
        self.m.know({"t": 900, "online": True, "summary": "One person."})
        self.assertIn("no picture", self.m.status(1000))

    def test_pause_and_resume(self):
        self.say("/pause 30")
        self.m.event(1100, "fall", "x", 1)
        self.assertFalse(self.m.send_next(1100))
        self.assertEqual(self.m.quiet_until, 1000 + 1800)
        self.say("/resume")
        self.m.event(1200, "fall", "x", 1)
        self.assertTrue(self.m.send_next(1200))

    def test_odd_pauses(self):
        for text in ("/pause -5", "/pause ²", "/pause soon"):
            self.say(text)
            self.assertEqual(self.m.quiet_until, 1000 + 3600)

    def test_anything_else_gets_help(self):
        self.say("hello")
        self.assertIn("/snapshot", self.bot.text.call_args[0][1])


class PipelineTests(unittest.TestCase):
    def test_events_reach_the_messenger(self):
        with tempfile.TemporaryDirectory() as folder, open(pathlib.Path(folder) / "events", "w") as events:
            p = pipeline.Pipeline.__new__(pipeline.Pipeline)
            p.events, p.event_id, p.recent, p.messenger = events, 0, [], mock.Mock()
            p._log_event(5.0, "activity", "Person 1 is sitting", person=1)
            p.messenger.event.assert_called_once_with(5.0, "activity", "Person 1 is sitting", 1)


class SetUpTests(unittest.TestCase):
    def test_only_a_private_chat_with_the_code(self):
        def said(i, chat, kind, text):
            return {"update_id": i, "message": {"chat": {"id": chat, "type": kind}, "text": text}}
        bot = mock.Mock()
        bot.messages.return_value = [said(1, 5, "private", "hi"), said(2, 6, "group", "111"), said(3, 7, "private", "111")]
        self.assertEqual(telegram.find_chat(bot, "111"), "7")

    def test_save_keeps_the_rest(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / ".env"
            path.write_text("CAMERA_HOST=x\nTELEGRAM_TOKEN=old\n")
            telegram.save(path, "new", "7")
            self.assertEqual(path.read_text(), "CAMERA_HOST=x\nTELEGRAM_TOKEN=new\nTELEGRAM_CHAT=7\n")
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_off_without_a_token(self):
        with mock.patch.dict(os.environ, {"TELEGRAM_TOKEN": "", "TELEGRAM_CHAT": ""}):
            self.assertIsNone(telegram.from_env(lambda: None))

    def test_on(self):
        with mock.patch.dict(os.environ, {"TELEGRAM_TOKEN": "1:a", "TELEGRAM_CHAT": "7"}):
            self.assertEqual(telegram.from_env(lambda: None).chat, "7")


if __name__ == "__main__":
    unittest.main()
