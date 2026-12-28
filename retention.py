"""Delete recordings older than a set number of days, so the disk doesn't fill up."""
import logging
import pathlib
import time
from typing import List, Optional

log = logging.getLogger(__name__)

SEGMENT_GLOB = "room_*.mp4"


def prune(out_dir: pathlib.Path, days: float, now: Optional[float] = None,
          pattern: str = SEGMENT_GLOB) -> List[pathlib.Path]:
    """Remove files, normally recording segments, whose file age is over `days`. Returns the removed paths."""
    if days <= 0:
        return []
    now = time.time() if now is None else now
    cutoff = now - days * 86400
    removed: List[pathlib.Path] = []
    for path in sorted(out_dir.glob(SEGMENT_GLOB)):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
                removed.append(path)
        except FileNotFoundError:
            continue
    if removed:
        log.info("Retention: removed %d segment(s) older than %.1f days", len(removed), days)
    return removed
