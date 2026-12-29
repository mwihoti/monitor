"""How far away everything in a picture is, estimated from the picture alone.

The camera has a single lens, so it can't measure distance. Depth Anything V2 (small) has learned
what depth looks like from millions of pictures. It tells what is nearer and what is further away,
not how many metres that is.

The model is only used while somebody looks at one of the 3D views. It is loaded at the first
request and dropped again when nobody has asked for a while, because memory is short.
"""
import logging
import pathlib
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)

