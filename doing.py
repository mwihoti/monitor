"""Give what somebody is doing a name, such as 'using the computer', and time it.

The name is put together from measured things only: posture, movement, where the head points, what
the hands do and whether the jaw moves. It is an interpretation of those, so 'using the computer'
means sitting and facing the screen, not that the system knows what is on it.
"""
from collections import deque
from typing import Dict, List, Optional, Sequence

import activities
from behaviour import LEANING, State
from moves import BELIEVED, ENERGETIC

WORK_SECONDS = 20.0         # work goes on through short pauses: it is judged over this long
WORK_SHARE = 0.2            # hands have to be busy in this share of the time
WORK_PAUSE = 8.0            # work has ended when the hands were idle this long
VOTE_SECONDS = 6.0          # the activity is the one seen most over this long
QUIET_SECONDS = 15.0        # but quiet ones, such as looking around, are told apart over this long
QUIET_LEAD = 1.5            # and only give way to one that was seen this many times as often
STRONG = 3                  # short, clear actions count this many times

WALKING, DRINKING, EATING = "walking around", "having a drink", "eating"
COMPUTER, COMPUTER_STANDING = "using the computer", "standing at the computer"
TALKING_HANDS, TALKING = "talking with hand movements", "talking"
SIGNING, GESTURING = "making hand signs", "gesturing with the hands"
ARMS_UP, RESTING = "holding the arms up", "resting with the head on the table"
PHONE, READING, HOLDING = "using a phone", "reading papers", "looking at something in the hand"
KEYBOARD, IN_HAND = "working at the keyboard", "resting the head in the hand"
DESK, DESK_STANDING = "busy at the desk", "standing at the desk"
LYING, LEANING_OVER = "lying down", "leaning over the table"

CLEAR = {WALKING, DRINKING, ARMS_UP, SIGNING, EATING, "eating with a spoon", "eating with a fork",
         "lifting a leg", "stretching a leg out", ENERGETIC, *BELIEVED}

BY_ATTENTION = {
    "resting head": RESTING, "looking at a phone": PHONE, "looking down at papers": READING,
    "looking at something in hand": HOLDING,
}
AT_REST = {
    "looking at the camera": "facing the camera", "facing away": "turned away from the camera",
    "looking down": "looking down", "head down": "with the head down",
}


def at_rest(activity: Optional[str]) -> bool:
    """Is this only a posture with a look somewhere, such as "standing, looking around"?"""
    return bool(activity) and activity.split(",")[0] in {
        "in the room", activities.STANDING, activities.SITTING, LEANING}


def quiet(activity: Optional[str]) -> bool:
    """Activities that turn into each other with every turn of the head."""
    return at_rest(activity) or activity in {COMPUTER, COMPUTER_STANDING, DESK, DESK_STANDING, KEYBOARD}


def kind(activity: str) -> str:
    """What a photo is about. Looking up or down is not worth another one."""
    if at_rest(activity):
        return "at rest"
    return "at the desk" if quiet(activity) else activity


def name(state: State, signs: List[str], face: Optional[str], work: Optional[str] = None,
         on_head: bool = False, eats: bool = False, holds: Sequence[str] = (),
         leg: Optional[str] = None, move: Optional[str] = None) -> str:
    """The activity in one frame; the first rule that fits decides. `work` is what the hands are
    busy with, from touch.py, `on_head` tells that one is on the
    head, `eats` that food is brought to the mouth, `holds` is what is in
    the hands, `leg` what is done with a lifted leg, from legs.py,
    and `move` what the video model in moves.py recognised."""
    if move:        # a dancer walks, lifts legs and arms as well, so this comes first
        return move
    if leg:         # before walking: a leg that swings moves the whole body a little
        return leg
    if state.moving == "walking":
        return WALKING
    if state.posture == activities.LYING:
        return LYING
    if eats:
        cutlery = next((thing for thing in holds if thing in ("spoon", "fork")), None)
        return f"{EATING} with a {cutlery}" if cutlery else EATING
    if "drinking" in state.hands:
        return DRINKING
    if "both arms raised" in state.hands and not on_head:
        return ARMS_UP
    talking = bool(face and "talking" in face)
    if signs:
        return SIGNING
    if on_head and state.attention in ("resting head", "head down", "looking down"):
        return IN_HAND
    if state.at_computer and not state.to_wall and state.attention not in ("looking at a phone", "resting head"):
        return KEYBOARD
    if work and state.posture != activities.SITTING:
        return work
    if state.motions:
        return TALKING_HANDS if talking else GESTURING
    if state.attention in BY_ATTENTION:
        return BY_ATTENTION[state.attention]
    if talking:
        return TALKING
    if state.posture == LEANING:
        return LEANING_OVER
    if state.attention == "focused on the screen":
        return COMPUTER_STANDING if state.posture == activities.STANDING else COMPUTER
    if state.at_desk and state.attention not in ("looking at the camera", "facing away"):
        return DESK_STANDING if state.posture == activities.STANDING else DESK
    posture = state.posture if state.posture != activities.UNKNOWN else "in the room"
    rest = AT_REST.get(state.attention or "", "looking around" if state.attention else "")
    return f"{posture}, {rest}" if rest else posture


class Doing:
    """The activity over the last few seconds, and since when."""

    def __init__(self):
        self.votes: deque = deque()
        self.work: deque = deque()          # (t, work or None) over WORK_SECONDS
        self.name: Optional[str] = None
        self.since = 0.0

    def update(self, activity: str, t: float, work: Optional[str] = None, certain: bool = False) -> str:
        """`certain` is an activity that several looks agreed on already, so it needs no vote."""
        self.work.append((t, work))
        while t - self.work[0][0] > WORK_SECONDS:
            self.work.popleft()
        self.votes.append((t, activity))
        while t - self.votes[0][0] > QUIET_SECONDS:
            self.votes.popleft()
        if certain:
            if activity != self.name:
                self.name, self.since = activity, t
            return self.name
        totals = self._count(t, VOTE_SECONDS)
        best, lead = max(totals, key=totals.get), 1.0
        if quiet(best) and quiet(self.name):
            totals = {k: n for k, n in self._count(t, QUIET_SECONDS).items() if quiet(k)}
            best, lead = max(totals, key=totals.get), QUIET_LEAD
        busy = self._busy(t)
        if busy and best not in CLEAR:
            if busy != self.name:
                self.name, self.since = busy, t
        elif best != self.name and totals[best] > lead * totals.get(self.name, 0):
            self.name, self.since = best, t
        return self.name

    def _count(self, t: float, seconds: float) -> Dict[str, int]:
        """How often each activity was seen over the last seconds."""
        totals: Dict[str, int] = {}
        for at, vote in self.votes:
            if t - at <= seconds:
                totals[vote] = totals.get(vote, 0) + (STRONG if vote in CLEAR else 1)
        return totals

    def _busy(self, t: float) -> Optional[str]:
        """The work seen most, when there was enough of it and it isn't over."""
        done = [(at, w) for at, w in self.work if w]
        if len(done) < max(WORK_SHARE * len(self.work), 4) or t - done[-1][0] > WORK_PAUSE:
            return None
        names = [w for _, w in done]
        most = max(set(names), key=names.count)
        # Keep the current name unless the other one is clearly ahead.
        return self.name if names.count(self.name) >= 0.6 * names.count(most) else most

    def text(self, t: float) -> str:
        """The activity with how long it has lasted, once that is worth mentioning."""
        lasted = t - self.since
        if not self.name or lasted < 60:
            return self.name or "in view"
        minutes = int(lasted // 60)
        hours = f"{minutes // 60} h " if minutes >= 60 else ""
        return f"{self.name} for {hours}{minutes % 60} min"
