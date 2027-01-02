"""The diary: what happened in the room on one day, put together from the event log.

The log only says when something changes. From that come the stretches of time in which somebody was in view and what
they were doing, the visits, and a few sentences that sum the day up. Nothing is saved for it, so it also works for days
before it existed.
"""
import json
import logging
import pathlib
import threading
import time
from datetime import date, timedelta
from typing import Dict, Iterable, List, NamedTuple, Optional, Tuple

import doing
import episodes
from episodes import lasting

log = logging.getLogger(__name__)

UNSEEN = 15.0               # "left" is logged this long after somebody was last seen (pipeline.LEFT_SECONDS)
SILENT = 3600.0             # older logs don't say when the monitor stopped: after such a silence it had
BACK = 120.0                # somebody who returns within this keeps their number (pipeline.BACK_SECONDS)
TOGETHER = 60.0             # the same activity within this time counts as once
PASSING = 60.0              # shorter visits are only counted
SAME_VISIT = 120.0          # somebody lost from view for less than this was still there
AWAY = 300.0                # a shorter absence isn't worth counting
SHORTEST = 5.0              # an activity needs this many seconds in the day to be listed
TOLD = 4                    # activities named in the summary of the day
TOLD_VISIT = 3              # and of one visit
WORTH = 0.05                # with at least this share of the time
SPECIAL = (episodes.COMPUTER, "dancing", "exercising")      # always told
KINDS = {"arrived", "left", "activity", "camera", "fall", "monitor"}

Span = Tuple[float, float]


class Stretch(NamedTuple):
    """One person doing one thing. `what` is None when they were only there."""
    person: int
    what: Optional[str]
    start: float
    end: float


def joined(spans: Iterable[Span], gap: float = 0.0) -> List[Span]:
    """Spans in order, with those put together that overlap or are at most `gap` seconds apart."""
    out: List[Span] = []
    for start, end in sorted(spans):
        if out and start - out[-1][1] <= gap:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def total(spans: Iterable[Span]) -> float:
    return sum(end - start for start, end in joined(spans))


def within(spans: Iterable[Span], start: float, end: float) -> List[Span]:
    """The parts of the spans between two moments."""
    return [(max(a, start), min(b, end)) for a, b in spans if min(b, end) > max(a, start)]


def bounds(day: str) -> Span:
    """Midnight to midnight. Raises ValueError for something that isn't a day."""
    first = date.fromisoformat(day)
    return tuple(time.mktime(d.timetuple()) for d in (first, first + timedelta(days=1)))


def day_of(t: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(t))


def clock(t: float) -> str:
    return time.strftime("%H:%M", time.localtime(t))


def what_of(activity: Optional[str]) -> Optional[str]:
    """The name an activity has in the diary. None for only being there."""
    return None if activity in (None, "unknown") else episodes.family(activity)


class Reader:
    """Turns the events, in order, into stretches of time."""

    def __init__(self):
        self.stretches: List[Stretch] = []
        self.falls: List[float] = []
        self.blind: List[Span] = []             # when nothing could be seen
        self.here: Dict[int, list] = {}         # person -> [what, since]
        self.known: Dict[int, Optional[str]] = {}       # what everybody did last, in this run of the monitor
        self.sign: Dict[int, float] = {}        # the last event about everybody
        self.left: Dict[int, float] = {}        # when they left
        self.blind_since: Optional[float] = None
        self.before_blind: List[int] = []
        self.marked = False                     # this run says when it stops
        self.last: Optional[float] = None       # the last event of any kind

    def sign_of_life(self, t: float, person: Optional[int] = None) -> None:
        """Something was logged, whatever it was. News of somebody who is here shows that the monitor went on."""
        if self.last is not None and not self.marked and t - self.last > SILENT and person not in self.here:
            self._cut_short()
        self.last = t
        if person is not None:
            self.sign[person] = t

    def take(self, e: dict) -> None:
        t, kind, person = e["t"], e["kind"], e.get("person")
        if kind == "arrived" and self._counts_again(person, t):
            self._cut_short()
        if kind == "monitor":
            self._monitor(e.get("what"), t)
        self.sign_of_life(t, person)
        if kind == "camera":
            if "why" in e:
                self._lose_sight(t)
            else:           # the picture is back; somebody who is gone by now is logged as "left" soon
                self._see_again(t)
        elif kind == "fall":
            self.falls.append(t)
        elif kind == "arrived" and person in self.known:
            self.here[person] = [self.known[person], t]
        elif kind == "activity":
            self._close(person, t)
            self.known[person] = what_of(e.get("activity"))
            self.here[person] = [self.known[person], t]
        elif kind == "left":
            self._close(person, t - UNSEEN)
            self.left[person] = t

    def _counts_again(self, person: int, t: float) -> bool:
        """Numbers only go up, so a number that comes again means that the monitor was restarted. Only
        somebody who left a moment ago gets their number back."""
        return person in self.here or (person <= max(self.known, default=0) and t - self.left.get(person, -1e9) > BACK)

    def _cut_short(self) -> None:
        """The monitor stopped without saying so: everybody was there until the last event about them."""
        for person in list(self.here):
            self._close(person, self.sign.get(person, 0.0))
        for numbers in (self.known, self.sign, self.left):
            numbers.clear()

    def _monitor(self, what: Optional[str], t: float) -> None:
        if what == "started":
            self._cut_short()
            self.marked = True
            self._see_again(t, back=False)
        elif what == "stopped":
            self._everybody_gone(t)
            self._lose_sight(t)

    def _close(self, person: int, t: float) -> None:
        state = self.here.pop(person, None)
        if state and t > state[1]:
            self.stretches.append(Stretch(person, state[0], state[1], t))

    def _everybody_gone(self, t: float) -> None:
        for person in list(self.here):
            self._close(person, t)

    def _lose_sight(self, t: float) -> None:
        if self.blind_since is None:
            self.blind_since = t
            self.before_blind = list(self.here)
            self._everybody_gone(t)

    def _see_again(self, t: float, back: bool = True) -> None:
        if self.blind_since is None:
            return
        self.blind.append((self.blind_since, t))
        self.blind_since = None
        if back:
            for person in self.before_blind:
                self.here[person] = [self.known.get(person), t]

    def until(self, now: float) -> Tuple[List[Stretch], List[Span]]:
        """Everything so far, with what is still going on up to now."""
        going = []
        for person, (what, since) in self.here.items():
            sign = self.sign.get(person, now)
            end = now if self.marked or now - sign <= SILENT else sign
            if end > since:
                going.append(Stretch(person, what, since, end))
        blind = [(self.blind_since, now)] if self.blind_since is not None and now > self.blind_since else []
        return self.stretches + going, self.blind + blind


class Diary:
    """Follows the event log and describes days."""

    def __init__(self, path: pathlib.Path):
        self.path = pathlib.Path(path)
        self.reader, self.at = Reader(), 0
        self._lock = threading.Lock()

    def _read_on(self) -> None:
        """Take in what was logged since last time."""
        try:
            if self.path.stat().st_size < self.at:      # a new log was started
                self.reader, self.at = Reader(), 0
            with open(self.path, "rb") as file:
                file.seek(self.at)
                for line in file:
                    if not line.endswith(b"\n"):        # still being written
                        break
                    self.at += len(line)
                    self._take(line)
        except FileNotFoundError:
            pass

    def _take(self, line: bytes) -> None:
        try:
            e = json.loads(line)
            if e["kind"] in KINDS:
                self.reader.take(e)
            else:
                self.reader.sign_of_life(e["t"], e.get("person"))
        except (ValueError, KeyError, TypeError) as exc:
            log.warning("A line of the event log can't be read (%s)", exc)

    def day(self, day: Optional[str], now: float) -> dict:
        """Everything about one day, today if none is given. Raises ValueError for something that isn't a day."""
        day = day or day_of(now)
        start, end = bounds(day)
        with self._lock:
            self._read_on()
            stretches, blind = self.reader.until(now)
            falls = [t for t in self.reader.falls if start <= t < end]
        days = {day_of(now)}
        for s in stretches:
            days.update((day_of(s.start), day_of(s.end)))
        mine = [Stretch(s.person, s.what, *span) for s in stretches
                for span in within([(s.start, s.end)], start, end)]
        return {"day": day, "days": sorted(days), "start": start, "end": end, "now": now,
                **describe(mine, within(blind, start, end), falls)}


def by_activity(stretches: List[Stretch]) -> Dict[Optional[str], List[Span]]:
    found: Dict[Optional[str], List[Span]] = {}
    for s in stretches:
        found.setdefault(s.what, []).append((s.start, s.end))
    return found


def describe(stretches: List[Stretch], blind: List[Span], falls: List[float]) -> dict:
    here = joined((s.start, s.end) for s in stretches)
    spent = {what: spans for what, spans in by_activity(stretches).items() if what}
    rows = []
    for what, spans in spent.items():
        times = joined(spans, TOGETHER)
        rows.append({"what": what, "seconds": total(spans), "times": len(times),
                     "longest": max(total(within(spans, *span)) for span in times), "spans": times})
    rows = sorted((r for r in rows if r["seconds"] >= SHORTEST), key=lambda r: -r["seconds"])
    visits = [visit(stretches, *span) for span in joined(here, SAME_VISIT)]
    quiet = total(here) - total(span for spans in spent.values() for span in spans)
    return {"present": total(here), "quiet": quiet, "here": joined(here, SAME_VISIT), "blind": blind, "falls": falls,
            "rows": rows, "visits": [v for v in visits if not passing(v)], "passing": sum(map(passing, visits)),
            "text": sentences(rows, visits, blind, falls, total(here))}


def passing(v: dict) -> bool:
    return v["end"] - v["start"] < PASSING


def visit(stretches: List[Stretch], start: float, end: float) -> dict:
    """One visit in words."""
    spent = {what: total(within(spans, start, end)) for what, spans in by_activity(stretches).items() if what}
    did = sorted(((what, s) for what, s in spent.items() if s >= max(WORTH * (end - start), SHORTEST)),
                 key=lambda item: -item[1])[:TOLD_VISIT]
    text = ", ".join(f"{what} ({lasting(s)})" for what, s in did) or "nothing in particular"
    return {"start": start, "end": end, "text": text}


def often(n: int) -> str:
    return {1: "once", 2: "twice"}.get(n, f"{n} times")


def sentences(rows: List[dict], visits: List[dict], blind: List[Span], falls: List[float], present: float) -> List[str]:
    """The day in a few sentences."""
    out = []
    if falls:
        out.append(f"Possible fall at {', '.join(clock(t) for t in falls)}.")
    if not visits:
        out.append("Nobody was seen on this day.")
    else:
        seen = f"Somebody was in view for {lasting(present)}"
        first, last = clock(visits[0]["start"]), clock(visits[-1]["end"])
        out.append(seen + (f", between {first} and {last}." if first != last else f", at {first}."))
        told = [r for i, r in enumerate(r for r in rows if r["what"] != doing.DRINKING)
                if (i < TOLD and r["seconds"] >= WORTH * present) or r["what"] in SPECIAL]
        if told:
            out.append("Recognised most: " + ", ".join(
                f"{r['what']} ({lasting(r['seconds'])})" for r in told) + ".")
        work = next((r for r in rows if r["what"] == episodes.COMPUTER), None)
        if work and work["times"] > 1:
            out.append(f"The longest stretch at the computer was {lasting(work['longest'])}.")
        drinks = next((r for r in rows if r["what"] == doing.DRINKING), None)
        if drinks:
            out.append(f"Drinking was noticed {often(drinks['times'])}.")
        away = absences([v for v in visits if not passing(v)], blind)
        if away:
            out.append(f"Out of view {often(len(away))} for {lasting(AWAY)} or longer, "
                       f"at most {lasting(max(b - a for a, b in away))}.")
    if total(blind) >= 60:
        out.append(f"The monitor saw nothing for {lasting(total(blind))}, because it or the camera was off.")
    return out


def absences(visits: List[dict], blind: List[Span]) -> List[Span]:
    """The times between visits, without those in which nothing could be seen."""
    gaps = [(a["end"], b["start"]) for a, b in zip(visits, visits[1:])]
    return [(a, b) for a, b in gaps if b - a >= AWAY and not within(blind, a, b)]
