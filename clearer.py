"""A sharper photo, made from the last few pictures instead of only the newest one.

A single picture from the camera is noisy and has compression blocks. Noise differs from picture to
picture and the room doesn't, so averaging removes the noise and keeps the room. Whatever moved
is taken from the newest picture alone, or it would leave a ghost.

It can't show more than the camera caught: no detail is invented.
"""
from collections import deque
from typing import List, Sequence

import cv2
