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

SEGMENT_GLOB = "room_*.mp4"
GB = 1024 ** 3


@dataclass
class Storage:
    local_dir: pathlib.Path
    usb_uuid: Optional[str] = None
    usb_folder: str = "room-monitor"
    usb_max_gb: float = 20.0       # recordings may use this much of the drive
    local_max_gb: float = 3.0      # and this much of the laptop
    min_free_gb: float = 2.0       # always leave this much free on either

    def usb_mount(self) -> Optional[pathlib.Path]:
        """Mount point of the drive, mounting it if needed; None when it isn't available."""
        if not self.usb_uuid:
            return None
        device = pathlib.Path("/dev/disk/by-uuid") / self.usb_uuid
        if not device.exists():
            return None
        mount = _mount_point(device)
        if mount is None:
            subprocess.run(["udisksctl", "mount", "--no-user-interaction", "-b", str(device)],
                           capture_output=True, timeout=20, check=False)
            mount = _mount_point(device)
        return mount if mount and os.access(mount, os.W_OK) else None

    def choose(self) -> tuple:
        """Return (folder, "usb" or "laptop"), making room first by removing the oldest files."""
        try:
            mount = self.usb_mount()
            if mount:
                folder = mount / self.usb_folder
                folder.mkdir(exist_ok=True)
                make_room(folder, self.usb_max_gb, self.min_free_gb)
                if free_gb(folder) >= self.min_free_gb:
                    return folder, "usb"
        except (OSError, subprocess.SubprocessError) as exc:
            log.warning("USB drive not usable (%s); recording to the laptop", exc)
        self.local_dir.mkdir(parents=True, exist_ok=True)
        make_room(self.local_dir, self.local_max_gb, self.min_free_gb)
        return self.local_dir, "laptop"


def _mount_point(device: pathlib.Path) -> Optional[pathlib.Path]:
    real = os.path.realpath(device)
    with open("/proc/self/mounts", encoding="utf-8") as f:
        for line in f:
            source, target = line.split()[:2]
            if source == real:
                return pathlib.Path(target.replace("\\040", " "))
    return None


def free_gb(folder: pathlib.Path) -> float:
    return shutil.disk_usage(folder).free / GB


def make_room(folder: pathlib.Path, max_gb: float, min_free_gb: float) -> List[pathlib.Path]:
    """Delete the oldest recordings until under `max_gb` with `min_free_gb` free.
    Only files named like our own recordings are ever touched. Returns the removed paths."""
    segments = sorted(folder.glob(SEGMENT_GLOB))
    sizes = {p: p.stat().st_size for p in segments}
    total, free = sum(sizes.values()), shutil.disk_usage(folder).free
    removed = []
    for path in segments:
        if total <= max_gb * GB and free >= min_free_gb * GB:
            break
        path.unlink()
        total, free = total - sizes[path], free + sizes[path]
        removed.append(path)
    if removed:
        log.info("Storage: removed %d oldest recording(s) from %s", len(removed), folder)
    return removed
