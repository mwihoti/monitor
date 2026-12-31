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

    def free(self, name: str) -> bool:
        """May this kind of work be asked for now? Not while it runs, nor right after it: on a slow
        day it would fill all the time there is."""
        return name not in self.jobs and time.monotonic() >= self.rested.get(name, -1e9)

    def ask(self, name: str, work: Callable[[], Any], then: Callable[[Any], None]) -> None:
        """Do `work` soon, and call `then` with its answer from the thread that calls collect()."""
        if self.pool is None:
            then(work())
        elif self.free(name):
            self.jobs[name] = (self.pool.submit(self._timed, name, work), then)

    def _timed(self, name: str, work: Callable[[], Any]) -> Any:
        started = time.monotonic()
        try:
            return work()
        finally:
            ended = time.monotonic()
            self.rested[name] = ended + REST * (ended - started)

    def collect(self) -> None:
        """Hand out the answers that are there. Work that failed is logged and forgotten."""
        for name in [n for n, (job, _) in self.jobs.items() if job.done()]:
            if name not in self.jobs:
                continue        # an earlier answer made this one worthless
            job, then = self.jobs.pop(name)
            if job.cancelled():
                continue
            if job.exception():
                log.warning("Work on %s failed (%s)", name, job.exception())
            else:
                then(job.result())

    def forget(self) -> None:
        """Drop everything that was asked for: the picture it was about no longer counts."""
        for job, _ in self.jobs.values():
            job.cancel()
        self.jobs.clear()

    def close(self) -> None:
        self.forget()
        if self.pool:
            self.pool.shutdown(cancel_futures=True)
