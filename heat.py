"""Where people spend their time in the room, added up per day.

The picture is divided into cells. While somebody is there, every cell counts the seconds that they
covered it: fully in the middle of the body, less towards the edges. Each room has its own map, so that moving the
camera to another room doesn't mix them up.
"""
import logging
import os
import pathlib
import re
import time
