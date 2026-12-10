"""A small status file the pipeline keeps up to date, so you can check it at a glance."""
import json
import os
import pathlib
import time
from typing import Any, Dict


def write_status(path: pathlib.Path, data: Dict[str, Any], now: float = None) -> None:
    """Write status atomically, so a reader never sees a half-written file."""
    record = {"updated": time.time() if now is None else now, **data}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_status(path: pathlib.Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
