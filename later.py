"""Slow work beside the live picture.

Looking for objects or comparing a close-up can take a second on a warm laptop, and hands move much
faster than that. Such work is therefore handed over here: one piece at a time runs in a second thread,
and its answer is used at the start of the next picture. Following people and hands never waits for it.
"""
import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, Tuple

log = logging.getLogger(__name__)

