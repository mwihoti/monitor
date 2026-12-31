"""Does somebody wear headphones?

On a head the object detector calls them a lamp, a camera or a socket: it has mostly seen them lying on a
table. Here the head is cut out and compared with two descriptions, a man with headphones and one without.
One comparison is right about nine times in ten, so a few are averaged.
"""
from typing import Optional

import numpy as np

import head as headmod
import naming

