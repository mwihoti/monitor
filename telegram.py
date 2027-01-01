"""Messages on the phone about what is happening in the room, with a picture, through a Telegram bot.

Telegram's Bot API is free. Set it up once:

  1. In Telegram, write /newbot to @BotFather. It answers with a token.
  2. Run: .venv/bin/python telegram.py
     It asks for the token, shows a code to send to the new bot, and saves both answers in .env.
  3. Restart the monitor.

Everything runs in threads of its own, so the live picture never waits for the network. Only the chat from
the set-up gets messages, and only that chat is obeyed. Anybody can write to a bot, so all others are ignored.
"""
import json
import logging
import os
import pathlib
import secrets
import threading
import time
import urllib.error
import urllib.request
from typing import Callable, Dict, List, NamedTuple, Optional

import cv2

log = logging.getLogger(__name__)

SERVER = "https://api.telegram.org"
TIMEOUT = 20.0              # seconds for one request
LISTEN = 50                 # seconds that Telegram holds a question for new messages open
LONGEST_CAPTION = 1024      # Telegram's limits
LONGEST_TEXT = 4096
JPEG_QUALITY = 88

SETTLE = 4.0                # an activity has to last this long before it is told
GAP = 20.0                  # seconds between two messages about activities
AGAIN = 300.0               # the same activity of the same person is not told again for this long
STALE = 120.0               # older news is dropped, e.g. after the network was away
MOST_WAITING = 20
AT_ONCE = {"arrived", "left", "fall", "camera", "conclusion"}    # told without waiting for the gap
NOTHING_NEW = "is in the room"      # no activity is known; the arrival was told already
REPEAT = 60.0               # the same words of these are not told again for this long
WITH_PICTURE = {"arrived", "fall", "activity"}
RETRY = 5.0                 # seconds before the first new try, doubled each time
LONGEST_RETRY = 300.0

HELP = ("/snapshot - a picture of the room now\n/status - what is happening now\n"
        "/pause - no messages for an hour; /pause 30 for 30 minutes\n/resume - messages again")


class TelegramError(Exception):
    """Telegram said no, or can't be reached. The text never holds the token."""

    def __init__(self, text: str, code: int = 0, wait: float = 0.0):
        super().__init__(text)
        self.code, self.wait = code, wait

    @property
    def for_good(self) -> bool:
        """Trying the same again would not help."""
        return 400 <= self.code < 500 and self.code != 429


def form(fields: Dict[str, str], picture: bytes) -> tuple:
    """(content type, body) of a form with one picture."""
    line = secrets.token_hex(16)
    parts = [f'--{line}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
             for name, value in fields.items()]
    parts.append(f'--{line}\r\nContent-Disposition: form-data; name="photo"; filename="room.jpg"\r\n'
                 f"Content-Type: image/jpeg\r\n\r\n".encode() + picture + b"\r\n")
    return f"multipart/form-data; boundary={line}", b"".join(parts) + f"--{line}--\r\n".encode()


class Bot:
    """The few calls of the Bot API that are needed."""

    def __init__(self, token: str, server: str = SERVER):
        self._base = f"{server}/bot{token}/"

    def _call(self, method: str, content_type: str, body: bytes, timeout: float = TIMEOUT):
        ask = urllib.request.Request(self._base + method, body, {"Content-Type": content_type})
        try:
            with urllib.request.urlopen(ask, timeout=timeout) as answer:
                return json.load(answer)["result"]
        except urllib.error.HTTPError as exc:
            try:
                said = json.load(exc)
            except (ValueError, OSError):
                said = {}
            raise TelegramError(str(said.get("description", "refused")), exc.code,
                                float(said.get("parameters", {}).get("retry_after", 0))) from None
        except (OSError, ValueError, KeyError) as exc:      # the address holds the token, so only the kind is told
            raise TelegramError(f"no connection ({type(exc).__name__})") from None

    def _ask(self, method: str, patience: float = TIMEOUT, **values):
        return self._call(method, "application/json", json.dumps(values).encode(), patience)

    def name(self) -> str:
        return self._ask("getMe")["username"]

    def text(self, chat: str, words: str) -> None:
        self._ask("sendMessage", chat_id=chat, text=words[:LONGEST_TEXT])

    def picture(self, chat: str, jpeg: bytes, words: str) -> None:
        self._call("sendPhoto", *form({"chat_id": chat, "caption": words[:LONGEST_CAPTION]}, jpeg))

    def messages(self, after: int, wait: int = LISTEN) -> List[dict]:
        """What was written to the bot since the message with the number `after`."""
        return self._ask("getUpdates", TIMEOUT + wait, offset=after + 1, timeout=wait, allowed_updates=["message"])


class News(NamedTuple):
    t: float
    kind: str
    text: str


class Choice:
    """Which events are worth a message, and when."""

    def __init__(self):
        self.now: List[News] = []               # to be sent at once
        self.doing: Dict[int, News] = {}        # person -> newest activity
        self.told: Dict[str, float] = {}
        self.last = -1e9

    def add(self, t: float, kind: str, text: str, person: int = 0) -> None:
        if kind == "activity":
            self.doing[person] = News(t, kind, text)
        elif kind in AT_ONCE:
            if kind == "left":
                self.doing.pop(person, None)
            if t - self.told.get(text, -1e9) >= REPEAT:
                self.told[text] = t
                self.now = (self.now + [News(t, kind, text)])[-MOST_WAITING:]

    def take(self, t: float) -> Optional[News]:
        """The next message, if one is due."""
        self.told = {text: at for text, at in self.told.items() if t - at < AGAIN}
        while self.now:
            news = self.now.pop(0)
            if t - news.t <= STALE:
                return news
        if t - self.last < GAP:
            return None
        for person, news in sorted(self.doing.items(), key=lambda item: item[1].t):
            if t - news.t < SETTLE:
                continue
            del self.doing[person]
            if t - news.t <= STALE and news.text not in self.told and not news.text.endswith(NOTHING_NEW):
                self.told[news.text] = self.last = t
                return news
        return None

    def clear(self) -> None:
        self.now, self.doing = [], {}


class Messenger:
    """Sends the news and answers the owner."""

    def __init__(self, bot: Bot, chat: str, frame: Callable[[], object]):
        """`frame` gives the newest camera picture, or None."""
        self.bot, self.chat, self.frame = bot, str(chat), frame
        self.choice = Choice()
        self.quiet_until = 0.0
        self.state: dict = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def start(self) -> None:
        for work, name in ((self._send_news, "telegram-news"), (self._listen, "telegram-listen")):
            threading.Thread(target=work, name=name, daemon=True).start()
        log.info("Telegram messages are on")

    def stop(self) -> None:
        self._stop.set()

    # --- called from the live loop: these only take notes ---------------------------------

    def event(self, t: float, kind: str, text: str, person: int = 0) -> None:
        with self._lock:
            if t >= self.quiet_until:
                self.choice.add(t, kind, text, person)

    def know(self, state: dict) -> None:
        self.state = state

    # --- sending --------------------------------------------------------------------------

    def _jpeg(self) -> Optional[bytes]:
        frame = self.frame()
        if frame is None:
            return None
        ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        return data.tobytes() if ok else None

    def _tell(self, words: str, with_picture: bool) -> None:
        jpeg = self._jpeg() if with_picture else None
        if jpeg:
            self.bot.picture(self.chat, jpeg, words)
        else:
            self.bot.text(self.chat, words)

    def send_next(self, now: float) -> bool:
        """Send one message if one is due. Raises TelegramError when that fails."""
        with self._lock:
            news = self.choice.take(now) if now >= self.quiet_until else None
        if news is None:
            return False
        try:
            self._tell(f"{time.strftime('%H:%M:%S', time.localtime(news.t))}  {news.text}", news.kind in WITH_PICTURE)
        except TelegramError as exc:
            if not exc.for_good and news.kind in AT_ONCE:       # an activity is old news by the next try
                with self._lock:
                    self.choice.now.insert(0, news)
            raise
        return True

    def _send_news(self) -> None:
        self._keep_on(lambda: self.send_next(time.time()), 0.5)

    def _keep_on(self, work: Callable[[], object], pause: float) -> None:
        """Do the work again and again, more slowly while Telegram can't be reached."""
        failed = 0
        while not self._stop.is_set():
            wait = pause
            try:
                work()
                failed = 0
            except TelegramError as exc:
                wait = max(exc.wait, min(RETRY * 2 ** failed, LONGEST_RETRY))
                if not failed:
                    log.warning("Telegram: %s", exc)
                failed = min(failed + 1, 10)
            except Exception:           # a mistake here must not end the messages
                log.exception("Telegram")
                wait = RETRY
            self._stop.wait(wait)

    # --- answering ------------------------------------------------------------------------

    def _listen(self) -> None:
        seen = [None]

        def once():
            if seen[0] is None:         # what was written while the monitor was off is not done now
                old = self.bot.messages(-2, 0)
                seen[0] = old[-1]["update_id"] if old else 0
                return
            for update in self.bot.messages(seen[0]):
                seen[0] = update["update_id"]
                self.answer(update.get("message") or {}, time.time())

        self._keep_on(once, 0.5)

    def answer(self, message: dict, now: float) -> None:
        if str(message.get("chat", {}).get("id")) != self.chat:
            return
        words = str(message.get("text", "")).lower().split()
        order = words[0].split("@")[0].lstrip("/") if words else ""
        if order in ("snapshot", "photo", "picture"):
            self._tell(self.status(now), self.sees(now))     # never an old picture as if it were new
        elif order == "status":
            self._tell(self.status(now), False)
        elif order == "pause":
            minutes = min(int(words[1]), 7 * 24 * 60) if len(words) > 1 and words[1].isdecimal() else 60
            with self._lock:
                self.quiet_until = now + 60 * minutes
                self.choice.clear()
            until = time.strftime("%a %H:%M", time.localtime(self.quiet_until))
            self._tell(f"No messages until {until}. /resume ends the pause.", False)
        elif order == "resume":
            with self._lock:
                self.quiet_until = 0.0
            self._tell("Messages are on.", False)
        else:
            self._tell(HELP, False)

    def sees(self, now: float) -> bool:
        return bool(self.state.get("online")) and now - self.state.get("t", 0) <= 15

    def status(self, now: float) -> str:
        state = self.state
        if not state:
            return "The monitor has only just started."
        if not self.sees(now):
            return "There is no picture from the camera at the moment."
        people = [f"Person {p['id']}: {p['doing']}" for p in state.get("people", []) if p.get("verified")]
        return "\n".join([state.get("summary") or "", *people]).strip() or "Nobody is in view."


def from_env(frame: Callable[[], object]) -> Optional[Messenger]:
    """A messenger as set up in .env, or None when it isn't."""
    token, chat = (os.environ.get(name, "").strip() for name in ("TELEGRAM_TOKEN", "TELEGRAM_CHAT"))
    if not token or not chat:
        if token or chat:
            log.warning("Telegram is only half set up; run telegram.py")
        return None
    return Messenger(Bot(token), chat, frame)


def find_chat(bot: Bot, code: str, seconds: float = 300.0) -> Optional[str]:
    """The private chat in which somebody sends the code."""
    end, seen = time.monotonic() + seconds, 0
    while time.monotonic() < end:
        for update in bot.messages(seen, 10):
            seen = update["update_id"]
            message = update.get("message") or {}
            if message.get("chat", {}).get("type") == "private" and str(message.get("text", "")).strip() == code:
                return str(message["chat"]["id"])
    return None


def save(path: pathlib.Path, token: str, chat: str) -> None:
    """Put both into .env, readable for its owner only, and keep the rest of the file."""
    lines = path.read_text().splitlines() if path.exists() else []
    lines = [line for line in lines if not line.startswith(("TELEGRAM_TOKEN=", "TELEGRAM_CHAT="))]
    fresh = path.with_name(path.name + ".new")
    fresh.touch(mode=0o600)
    fresh.chmod(0o600)
    fresh.write_text("\n".join(lines + [f"TELEGRAM_TOKEN={token}", f"TELEGRAM_CHAT={chat}"]) + "\n")
    fresh.replace(path)


def set_up() -> None:
    import getpass

    print("In Telegram, write /newbot to @BotFather and follow it. It answers with a token.")
    token = getpass.getpass("Paste the token here (it stays invisible): ").strip()
    bot = Bot(token)
    try:
        name = bot.name()
        code = f"{secrets.randbelow(10 ** 6):06d}"
        print(f"Now open https://t.me/{name}, press Start, and send it this code: {code}")
        chat = find_chat(bot, code)
        if chat is None:
            raise SystemExit("The code did not arrive within five minutes. Please try again.")
        save(pathlib.Path(__file__).with_name(".env"), token, chat)
        bot.text(chat, "The room monitor will write to you here.\n\n" + HELP)
    except TelegramError as exc:
        raise SystemExit(f"Telegram: {exc}") from None
    print("Done. Restart the monitor: systemctl --user restart room-monitor")


if __name__ == "__main__":
    set_up()
