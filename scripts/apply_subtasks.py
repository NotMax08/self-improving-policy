#!/usr/bin/env python
"""Write a copy of a LeRobot v3.0 dataset whose frames carry subtask prompts.

Each episode is split into segments, each tagged with one of SUBTASKS (override with
--subtasks '["a", "b", ...]'), and every frame's task_index points at its subtask, so LeRobotDataset returns
the subtask sentence as batch["task"].

Videos are hard-linked (no extra disk space); data and meta are rewritten.

    python scripts/apply_subtasks.py labels.json SRC_DATASET_DIR OUT_DIR
labels.json: list of {"episode": int, "segments": [[start_s, subtask_index], ...], ...}
(sorted by start, first start 0; a stage may repeat, e.g. the lid closing again).
The older two-boundary form {"b1": s, "b2": s} means [[0,0],[b1,1],[b2,2]].
"""
import argparse
import glob
import json
import os
import shutil

import numpy as np
import pandas as pd

SUBTASKS = ["pick up the case", "open the case",
            "take the AirPod out and put it on the table", "close the case and put it on the table"]


def task_stats(x):
    x = np.asarray(x, dtype=np.float64)
    q = lambda p: [float(np.quantile(x, p))]
    return {"min": [int(x.min())], "max": [int(x.max())], "mean": [float(x.mean())],
            "std": [float(x.std())], "count": [len(x)],
            "q01": q(.01), "q10": q(.10), "q50": q(.50), "q90": q(.90), "q99": q(.99)}


def segments(label):
    if label.get("segments"):
        segs = [(float(a), int(b)) for a, b in label["segments"]]
    else:
        segs = [(0.0, 0), (float(label["b1"]), 1), (float(label["b2"]), 2)]
    starts = [a for a, _ in segs]
    if starts[0] != 0 or starts != sorted(starts) or len(set(starts)) != len(starts):
        raise SystemExit(f"bad segments for episode {label['episode']}: {segs}")
    if any(b not in range(len(SUBTASKS)) for _, b in segs):
        raise SystemExit(f"bad subtask index for episode {label['episode']}: {segs}")
    return segs


def frame_tasks(label, t):
    out = np.zeros(len(t), dtype=np.int64)
    for start, task in segments(label):
        out[t >= start] = task
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--subtasks", help="JSON list of subtask sentences, in index order")
    args = ap.parse_args()
    global SUBTASKS
    if args.subtasks:
        SUBTASKS = json.loads(args.subtasks)

    labels = {int(l["episode"]): l for l in json.load(open(args.labels))}
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists; remove it first")
    os.makedirs(args.out)

    # videos: hard links
    for f in glob.glob(f"{args.src}/videos/**/*", recursive=True):
        rel = os.path.relpath(f, args.src)
        dst = os.path.join(args.out, rel)
        if os.path.isdir(f):
            os.makedirs(dst, exist_ok=True)
        else:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.link(f, dst)

    # data: per-frame task_index from the boundaries
    all_ti = []
    per_ep = {}
    for f in sorted(glob.glob(f"{args.src}/data/**/*.parquet", recursive=True)):
        d = pd.read_parquet(f)
        ti = np.zeros(len(d), dtype=np.int64)
        for ep, idx in d.groupby("episode_index").indices.items():
            if ep not in labels:
                raise SystemExit(f"no label for episode {ep}")
            t = d["timestamp"].to_numpy()[idx]
            ti[idx] = frame_tasks(labels[ep], t)
            per_ep[ep] = ti[idx]
        d["task_index"] = ti
        all_ti.append(ti)
        dst = os.path.join(args.out, os.path.relpath(f, args.src))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        d.to_parquet(dst, index=False)
    missing = set(labels) - set(per_ep)
    if missing:
        raise SystemExit(f"labels for episodes not in data: {sorted(missing)}")

    # meta
    os.makedirs(f"{args.out}/meta", exist_ok=True)
    pd.DataFrame({"task_index": range(len(SUBTASKS))},
                 index=pd.Index(SUBTASKS, name="task")).to_parquet(f"{args.out}/meta/tasks.parquet")

    for f in sorted(glob.glob(f"{args.src}/meta/episodes/**/*.parquet", recursive=True)):
        e = pd.read_parquet(f)
        e["tasks"] = [[SUBTASKS[i] for i in sorted(set(per_ep[ep]))] for ep in e["episode_index"]]
        for k in ["min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99"]:
            col = f"stats/task_index/{k}"
            if col in e:
                e[col] = [np.asarray(task_stats(per_ep[ep])[k], dtype=np.asarray(v).dtype)
                          for ep, v in zip(e["episode_index"], e[col])]
        dst = os.path.join(args.out, os.path.relpath(f, args.src))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        e.to_parquet(dst, index=False)

    stats = json.load(open(f"{args.src}/meta/stats.json"))
    if "task_index" in stats:
        stats["task_index"] = task_stats(np.concatenate(all_ti))
    json.dump(stats, open(f"{args.out}/meta/stats.json", "w"), indent=4)

    info = json.load(open(f"{args.src}/meta/info.json"))
    info["total_tasks"] = len(SUBTASKS)
    json.dump(info, open(f"{args.out}/meta/info.json", "w"), indent=4)

    json.dump({"subtasks": SUBTASKS,
               "episodes": [labels[k] for k in sorted(labels)]},
              open(f"{args.out}/meta/subtasks.json", "w"), indent=2)
    for extra in ["README.md"]:
        if os.path.exists(f"{args.src}/{extra}"):
            shutil.copy(f"{args.src}/{extra}", f"{args.out}/{extra}")

    counts = np.bincount(np.concatenate(all_ti), minlength=3)
    for name, c in zip(SUBTASKS, counts):
        print(f"{name:32s} {c:6d} frames ({c / counts.sum():.0%})")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
