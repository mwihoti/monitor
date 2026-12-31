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
    touching: List[str] = field(default_factory=list)
    wearing: List[str] = field(default_factory=list)
    holding: List[str] = field(default_factory=list)


def sentence(text: str) -> str:
    return text[0].upper() + text[1:] + "."


def about(person: Person) -> str:
    """Everything known about one person, most important first."""
    lines = [f"Person {person.number} is {person.activity}"
             + (f" ({person.details})" if person.details and person.details not in person.activity
                else "") + "."]
    if person.wearing:
        lines.append(f"Wearing: {', '.join(person.wearing)}.")
    if person.holding:
        lines.append(f"Holding: {', '.join(person.holding)}.")
    if person.touching:
        lines.append(f"Touching: {', '.join(person.touching)}.")
    if person.motions:
        lines += [sentence(m) for m in person.motions]
    hands = [h for h in person.hands if h != "moving hands"]
    if hands:
        lines.append(f"Hands: {', '.join(hands)}.")
    if person.expression:
        lines.append(f"The face looks {person.expression}." if person.expression in LOOKS
                     else f"The face shows: {person.expression}.")
    return " ".join(lines)


def summary(people: List[Person], unverified: int, counts: Dict[str, int], scenery: str,
            condition: str = "") -> str:
    """Plain-English description of the room right now."""
    lines = [f"{scenery}."] + ([condition] if condition else [])
    if people:
        lines.append(f"{len(people)} {'person is' if len(people) == 1 else 'people are'} here.")
        lines += [about(p) for p in people]
    else:
        lines.append("Nobody is confirmed in it.")
    if unverified:
        lines.append("Something person-shaped is not moving." if unverified == 1
                     else f"{unverified} person-shaped things are not moving.")
    if counts:
        names = [k if n == 1 else f"{k} ×{n}" for k, n in counts.items()]
        lines.append(f"I can see: {', '.join(names)}.")
    return " ".join(lines)
