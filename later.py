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

REST = 1.0      # after a piece of work the same kind rests this many times as long as it took


class Later:
    def __init__(self, wait: bool = False):
        """With `wait` everything is done at once, which gives the same result every time. That is for
        recorded files, where nothing has to be on time."""
        self.pool = None if wait else ThreadPoolExecutor(1, "models")
        self.jobs: Dict[str, Tuple[Future, Callable[[Any], None]]] = {}
        self.rested: Dict[str, float] = {}      # kind of work -> when it may be asked for again

