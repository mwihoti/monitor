"""Restart the camera over the network.

Small cameras sometimes stop sending video while the rest of them still works: they answer a ping, and
their ONVIF service, which other programs use to control them, still listens. That service can restart
the camera, which brings the video back without anybody having to pull the plug.

Only two things are ever asked of the camera: what time it thinks it is, because a password is only
valid together with the time, and to restart. Its settings are not touched.
"""
import base64
import datetime
import hashlib
import logging
import os
import re
import time
import urllib.error
import urllib.request
from typing import Callable, Optional
from xml.sax.saxutils import escape

log = logging.getLogger(__name__)

PORT = 8899                 # where many of these cameras have their ONVIF service
TIMEOUT = 8.0
AGAIN_SECONDS = 180.0       # a camera needs this long to start; asking sooner would not help

ENVELOPE = ('<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">'
            '<s:Header>{header}</s:Header><s:Body>{body}</s:Body></s:Envelope>')
DEVICE = 'xmlns="http://www.onvif.org/ver10/device/wsdl"'
OASIS = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-"
SECURITY = ('<Security xmlns="{o}wssecurity-secext-1.0.xsd"><UsernameToken><Username>{user}</Username>'
            '<Password Type="{o}username-token-profile-1.0#PasswordDigest">{digest}</Password>'
            '<Nonce>{nonce}</Nonce><Created xmlns="{o}wssecurity-utility-1.0.xsd">{at}</Created>'
            '</UsernameToken></Security>')


class Refused(ValueError):
    """The camera can't be restarted. The text says why, in words for the screen."""


def digest(password: str, nonce: bytes, at: str) -> str:
    """The password as ONVIF wants it: never sent as it is."""
    return base64.b64encode(hashlib.sha1(nonce + at.encode() + password.encode()).digest()).decode()


def signed(user: str, password: str, at: str, nonce: Optional[bytes] = None) -> str:
    """The part of a request that says who asks. Empty when the camera has no password."""
    if not user:
        return ""
    nonce = nonce or os.urandom(16)
    return SECURITY.format(o=OASIS, user=escape(user), digest=digest(password, nonce, at),
                           nonce=base64.b64encode(nonce).decode(), at=at)


def clock(answer: str) -> str:
    """The camera's own time from its answer, as it wants it back. Its clock may be hours off."""
    universal = re.search(r"UTCDateTime>(.*?)UTCDateTime>", answer, re.S)
    parts = []
    for name in ("Year", "Month", "Day", "Hour", "Minute", "Second"):
        found = universal and re.search(rf"[:<]{name}>(\d+)<", universal.group(1))
        if not found:
            return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        parts.append(int(found.group(1)))
    return datetime.datetime(*parts).strftime("%Y-%m-%dT%H:%M:%SZ")


class Restarter:
    def __init__(self, host: str, user: str = "", password: str = "", port: int = PORT):
        self.url = f"http://{host}:{port}/onvif/device_service"
        self.user, self.password = user, password
        self.asked = -1e9       # when the last restart was asked for
        self.now: Callable[[], float] = time.monotonic

    def _ask(self, body: str, header: str = "") -> str:
        request = urllib.request.Request(self.url, ENVELOPE.format(header=header, body=body).encode(),
                                         {"Content-Type": "application/soap+xml; charset=utf-8"})
        # The camera is on this network: a proxy that is set for the internet can't reach it.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=TIMEOUT) as reply:
            return reply.read(65536).decode(errors="replace")

    def restart(self) -> None:
        """Ask for a restart, or raise Refused."""
        wait = self.asked + AGAIN_SECONDS - self.now()
        if wait > 0:
            raise Refused(f"The camera is still starting. Try again in {round(wait)} seconds.")
        try:
            at = clock(self._ask(f"<GetSystemDateAndTime {DEVICE}/>"))
            answer = self._ask(f"<SystemReboot {DEVICE}/>", signed(self.user, self.password, at))
        except urllib.error.HTTPError as exc:
            log.warning("The camera refused to restart (%s)", exc.code)
            raise Refused("The camera refused. Unplug it, wait ten seconds and plug it in again.") from exc
        except OSError as exc:
            log.warning("The camera can't be asked to restart (%s)", type(exc).__name__)
            raise Refused("The camera does not answer. Unplug it, wait ten seconds and plug it in again.") from exc
        if "SystemRebootResponse" not in answer:
            raise Refused("The camera did not understand. Unplug it and plug it in again.")
        self.asked = self.now()
        log.info("The camera was asked to restart")
