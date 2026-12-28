"""Give what somebody is doing a name, such as 'using the computer', and time it.

The name is put together from measured things only: posture, movement, where the head points, what
the hands do and whether the jaw moves. It is an interpretation of those, so 'using the computer'
means sitting and facing the screen, not that the system knows what is on it.
"""
from collections import deque
from typing import Dict, List, Optional

import activities
from behaviour import LEANING, State

