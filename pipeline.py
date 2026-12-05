"""Glue: frames -> detection -> room label -> annotated video and event log."""
import json
import logging
import pathlib
import time
from dataclasses import dataclass
from typing import Iterable, Optional

import cv2
import numpy as np

import annotate
import detector as det
import scene

log = logging.getLogger(__name__)
