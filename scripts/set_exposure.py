"""Lock the right wrist camera's exposure (or show it, with no value).

    python scripts/set_exposure.py        # show the current setting
    python scripts/set_exposure.py 320    # brighter; about the longest that still gives 30 fps
    python scripts/set_exposure.py 83     # what the first AirPods demos (63 episodes) most likely used

Units are 0.1 ms. The recording scripts and infer_pi05.py robot call this with
RIGHT_WRIST_EXPOSURE from config.env. For a model whose demos used another value, pass it to
infer_pi05.py with --exposure. The camera keeps the value afterwards.
"""
import fcntl
import os
import struct
import subprocess
import sys
from pathlib import Path

import yaml

GET, SET = 0xC008561B, 0xC008561C                  # VIDIOC_G_CTRL, VIDIOC_S_CTRL
AUTO, EXPOSURE = 0x009A0901, 0x009A0902            # exposure_auto (1 = manual), exposure_absolute
CONFIG = Path(__file__).resolve().parent.parent / "config.env"


def ctrl(fd, request, cid, value=0):
    return struct.unpack("Ii", fcntl.ioctl(fd, request, struct.pack("Ii", cid, value)))[1]


cams = subprocess.run(["bash", "-c", 'source "$1"; printf %s "$CAMERAS"', "_", str(CONFIG)],
                      capture_output=True, text=True, check=True).stdout
fd = os.open(yaml.safe_load(cams)["right_wrist"]["index_or_path"], os.O_RDWR | os.O_NONBLOCK)
try:
    if len(sys.argv) > 1:
        want = int(sys.argv[1])
        ctrl(fd, SET, AUTO, 1)
        ctrl(fd, SET, EXPOSURE, want)
        got = ctrl(fd, GET, EXPOSURE)
        if ctrl(fd, GET, AUTO) != 1 or got != want:
            sys.exit(f"right wrist camera: asked for exposure {want}, but it reports {got}")
    mode = "manual" if ctrl(fd, GET, AUTO) == 1 else "auto"
    print(f"right wrist camera: {mode} exposure {ctrl(fd, GET, EXPOSURE)}")
finally:
    os.close(fd)
