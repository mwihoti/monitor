"""Where a hand or a person will be a moment later, and how sure that is.

The analysis looks about four times a second. In that time a hand has often turned round already, so
the speed between two looks says nothing about the next moment: on recordings, following it was
twice as far off as "the hand stays where it is". Two things are done about that.

  trace   The camera sends many more pictures than are analysed. A hand is traced back through the
          pictures of the last third of a second, which gives its speed at this very moment.
  learn   Every prediction is compared with what really happened. From that the monitor learns how
          much of the speed to believe (nothing, if it doesn't help) and how wide a circle has to be
          to hold the hand four times out of five.
"""
import json
import logging
import math
import os
import pathlib
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
