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

