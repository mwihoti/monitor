"""What somebody did for a while, and the conclusion once it is over.

The activity of a single moment changes all the time: a dancer stops for breath, somebody at the keyboard looks up.
Here moments are joined into episodes. A short interruption belongs to the episode; only something else that goes on for
a while ends it. Then one sentence sums it up, such as "Person 1 was dancing for 2 minutes, with short breaks".
When somebody leaves, another one says what the whole visit was about.
"""
import time
from collections import Counter
from typing import Dict, List, NamedTuple, Optional

import doing

BRIDGE = 10.0               # an interruption up to this many seconds belongs to the episode
LONG_ENOUGH = 10.0          # shorter episodes get no conclusion
QUIET_ENOUGH = 120.0        # at the desk or the computer, where somebody is most of the time
VISIT = 60.0                # a shorter visit isn't summed up
MISSING = 3.0               # seconds between two looks that still count as seen without a gap
WITHOUT_BREAK = 0.9         # share of the time
TOLD = 3                    # activities named in the conclusion of a visit
WORTH = 0.05                # and the share of the visit that they need

COMPUTER = "at the computer"
DESK = "busy at the desk"
FAMILIES = {doing.COMPUTER: COMPUTER, doing.COMPUTER_STANDING: COMPUTER, doing.KEYBOARD: COMPUTER,
            doing.DESK: DESK, doing.DESK_STANDING: DESK}


class Conclusion(NamedTuple):
    person: int
    what: str               # the activity, or "visit"
    start: float
    end: float
    text: str


def family(activity: Optional[str]) -> Optional[str]:
    """Activities that belong together. None for somebody who is only there."""
    if not activity or doing.at_rest(activity):
        return None
    return FAMILIES.get(activity, activity)


def lasting(seconds: float) -> str:
    """For example '40 seconds', '3 minutes' or '1 h 5 min'."""
    seconds = max(int(round(seconds)), 1)
    if seconds < 90:
        return f"{seconds} second{'s' if seconds != 1 else ''}"
    minutes = round(seconds / 60)
    return f"{minutes} minutes" if minutes < 60 else f"{minutes // 60} h {minutes % 60} min"


def clock(t: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(t))


class Episode:
    def __init__(self, what: str, t: float):
        self.what, self.start, self.end = what, t, t
        self.active = 0.0           # seconds in which it was really seen

    @property
    def length(self) -> float:
        return self.end - self.start

    def steady(self) -> bool:
        return self.active >= WITHOUT_BREAK * self.length

    def worth_telling(self) -> bool:
        return self.length >= (QUIET_ENOUGH if self.what in (COMPUTER, DESK) else LONG_ENOUGH)

    def text(self) -> str:
        return f"{self.what} for {lasting(self.length)}, {'without a break' if self.steady() else 'with short breaks'}"


class Person:
    def __init__(self, t: float):
        self.first = self.last = t
        self.before: Optional[str] = None       # the family seen last time
        self.now: Optional[Episode] = None
        self.next: Optional[Episode] = None     # what may be about to follow
        self.spent: Counter = Counter()         # family -> seconds, over the whole visit

    def see(self, what: Optional[str], t: float) -> Optional[Episode]:
        """Take in one moment. Returns the episode that this ends."""
        step = t - self.last if t - self.last <= MISSING else 0.0
        same = step if what == self.before else 0.0
        self.spent[what] += step
        self.last, self.before = t, what
        ended = None
        if self.now and what != self.now.what and t - self.now.end > BRIDGE:
            ended, self.now = self.now, None
        if self.now and what == self.now.what:
            self.now.end, self.next = t, None
            self.now.active += same
        elif what:
            if self.next is None or self.next.what != what:
                self.next = Episode(what, t)
            self.next.end = t
            self.next.active += same
        if self.now is None and self.next:
            self.now, self.next = self.next, None
        return ended


class Episodes:
    """The episodes of everybody."""

    def __init__(self):
        self.people: Dict[int, Person] = {}

    def see(self, number: int, activity: Optional[str], t: float) -> List[Conclusion]:
        """Take in what somebody is doing now. Returns the conclusions that can be drawn."""
        person = self.people.setdefault(number, Person(t))
        return self._conclude(number, person.see(family(activity), t))

    def leave(self, number: int) -> List[Conclusion]:
        """Somebody has left: conclude the last episode and the visit."""
        person = self.people.pop(number, None)
        if person is None:
            return []
        return self._conclude(number, person.now) + self._visit(number, person)

    def going_on(self, number: int) -> Optional[str]:
        """The episode somebody is in, such as 'dancing for 40 seconds, without a break'."""
        person = self.people.get(number)
        if person is None or person.now is None or not person.now.worth_telling():
            return None
        return person.now.text()

    @staticmethod
    def _conclude(number: int, episode: Optional[Episode]) -> List[Conclusion]:
        if episode is None or not episode.worth_telling():
            return []
        text = f"Person {number} was {episode.text()} ({clock(episode.start)} to {clock(episode.end)})"
        return [Conclusion(number, episode.what, episode.start, episode.end, text)]

    @staticmethod
    def _visit(number: int, person: Person) -> List[Conclusion]:
        stayed = person.last - person.first
        if stayed < VISIT:
            return []
        did = [(what, s) for what, s in person.spent.most_common() if what and s >= WORTH * stayed][:TOLD]
        text = f"Person {number} was here for {lasting(stayed)}"
        if did:
            mostly = "mostly " if did[0][1] >= stayed / 2 else ""
            text += f": {mostly}" + ", ".join(f"{what} ({lasting(s)})" for what, s in did)
        else:
            text += ", without doing anything in particular"
        return [Conclusion(number, "visit", person.first, person.last, text)]
