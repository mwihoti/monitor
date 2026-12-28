"""Where recordings go: the USB drive when it is plugged in, otherwise the laptop.

The drive is checked with a real mount test, so an unplugged drive never leads to files being
written into an empty mount-point folder on the laptop's own disk.
"""
import logging
import os
import pathlib
import shutil
import subprocess
from dataclasses import dataclass
from typing import List, Optional

log = logging.getLogger(__name__)

