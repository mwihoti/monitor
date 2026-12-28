"""Put what was measured into words: the sentences on the dashboard and in the log."""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

LOOKS = {"calm", "surprised"}      # words that follow "looks"


@dataclass
class Person:
    """What the sentences need to know about one person."""
    number: int
    activity: str
    details: str = ""                   # posture and attention
    hands: List[str] = field(default_factory=list)
    motions: List[str] = field(default_factory=list)
    expression: Optional[str] = None


def sentence(text: str) -> str:
    return text[0].upper() + text[1:] + "."


def about(person: Person) -> str:
    """Everything known about one person, most important first."""
    lines = [f"Person {person.number} is {person.activity}"
             + (f" ({person.details})" if person.details and person.details not in person.activity
                else "") + "."]
    if person.motions:
        lines += [sentence(m) for m in person.motions]
    hands = [h for h in person.hands if h != "moving hands"]
    if hands:
        lines.append(f"Hands: {', '.join(hands)}.")
    if person.expression:
        lines.append(f"The face looks {person.expression}." if person.expression in LOOKS
                     else f"The face shows: {person.expression}.")
    return " ".join(lines)


def summary(people: List[Tuple[int, str, Optional[str]]], unverified: int, counts: Dict[str, int],
            room: Optional[str]) -> str:
    """Plain-English description of the room right now."""
    where = f"the {room}" if room else "the room"
    if people:
        lines = [f"{len(people)} {'person' if len(people) == 1 else 'people'} in {where}."]
        for number, doing, expression in people:
            text = f"Person {number} is {doing}"
            if expression:
                text += f" and looks {expression}" if expression in LOOKS else f", {expression}"
            lines.append(text + ".")
    else:
        lines = [f"Nobody is confirmed in {where}."]
    if unverified:
        lines.append("Something person-shaped is not moving." if unverified == 1
                     else f"{unverified} person-shaped things are not moving.")
    if counts:
        names = [k if n == 1 else f"{k} ×{n}" for k, n in counts.items()]
        lines.append(f"I can see: {', '.join(names)}.")
    return " ".join(lines)
