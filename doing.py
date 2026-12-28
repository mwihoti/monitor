"""Give what somebody is doing a name, such as 'using the computer', and time it.

The name is put together from measured things only: posture, movement, where the head points, what
the hands do and whether the jaw moves. It is an interpretation of those, so 'using the computer'
means sitting and facing the screen, not that the system knows what is on it.
"""
from collections import deque
from typing import Dict, List, Optional

import activities
from behaviour import LEANING, State

VOTE_SECONDS = 6.0          # the activity is the one seen most over this long
STRONG = 3                  # short, clear actions count this many times

WALKING, DRINKING = "walking around", "having a drink"
COMPUTER, COMPUTER_STANDING = "using the computer", "standing at the computer"
TALKING_HANDS, TALKING = "talking with hand movements", "talking"
SIGNING, GESTURING = "making hand signs", "gesturing with the hands"
ARMS_UP, RESTING = "holding the arms up", "resting with the head on the table"
PHONE, READING, HOLDING = "using a phone", "reading papers", "looking at something in the hand"
LYING, LEANING_OVER = "lying down", "leaning over the table"

CLEAR = {WALKING, DRINKING, ARMS_UP, SIGNING}

# Moving hands next to one of these. "Busy" because the camera can't tell more than that.
BUSY_AT = [({"stove", "pot", "pan"}, "busy at the stove"), ({"sink", "tap", "dish rack"}, "busy at the sink"),
           ({"microwave", "oven"}, "using the oven or microwave"), ({"refrigerator"}, "busy at the fridge"),
           ({"whiteboard"}, "busy at the whiteboard"), ({"washing machine"}, "busy at the washing machine")]

BY_ATTENTION = {
    "resting head": RESTING, "looking at a phone": PHONE, "looking down at papers": READING,
    "looking at something in hand": HOLDING,
}
AT_REST = {
    "looking at the camera": "facing the camera", "facing away": "turned away from the camera",
    "looking down": "looking down", "head down": "with the head down",
}


