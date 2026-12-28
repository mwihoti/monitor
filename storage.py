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

