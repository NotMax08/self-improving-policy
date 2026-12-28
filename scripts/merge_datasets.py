#!/usr/bin/env python
"""Merge local LeRobot datasets into a new one, in the order given.

    python scripts/merge_datasets.py OUT_REPO SRC_REPO [SRC_REPO ...]

Repos are names like notmaxxx/airpods_v2_combined, read from and written to $HF_LEROBOT_HOME.
The sources must share the same stage prompts (scripts/apply_subtasks.py). Videos are copied
file by file: joining them into one file fails on out-of-order timestamps.
"""
import sys

from lerobot.datasets import LeRobotDataset
from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.utils.constants import HF_LEROBOT_HOME

if len(sys.argv) < 3:
    sys.exit(__doc__)
out, srcs = sys.argv[1], sys.argv[2:]
if (HF_LEROBOT_HOME / out).exists():
    sys.exit(f"{HF_LEROBOT_HOME / out} exists; choose another name")
ds = [LeRobotDataset(r, root=HF_LEROBOT_HOME / r) for r in srcs]
tasks = [list(d.meta.tasks.index) for d in ds]
if any(t != tasks[0] for t in tasks):
    sys.exit(f"stage prompts differ: {tasks}")
m = merge_datasets(ds, output_repo_id=out, output_dir=HF_LEROBOT_HOME / out, concatenate_videos=False)
print("merged", m.num_episodes, "episodes,", m.num_frames, "frames ->", HF_LEROBOT_HOME / out)
