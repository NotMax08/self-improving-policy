#!/usr/bin/env python
"""Cut the waiting at the end of each episode of a local LeRobot v3.0 dataset.

An episode is cut --keep seconds after every joint has reached its final pose (within
--tol units) for good. The start is left alone. Videos are cut without re-encoding when possible.

    python scripts/trim_episodes.py notmaxxx/pick_airpods_v2            # only show the cuts
    python scripts/trim_episodes.py notmaxxx/pick_airpods_v2 --write    # do it

--write builds a trimmed copy, checks it, then swaps it in. The original is kept next to it
as <name>_untrimmed (the script stops if that folder already exists).
"""
import argparse
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.configs.video import encoder_config_from_video_info
from lerobot.datasets.compute_stats import aggregate_stats, compute_episode_stats
from lerobot.datasets.dataset_tools import _keep_episodes_from_video_with_av
from lerobot.datasets.io_utils import write_stats
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import HF_LEROBOT_HOME

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("repo_id")
ap.add_argument("--tol", type=float, default=8.0, help="how close to the final pose counts as there (joint units)")
ap.add_argument("--keep", type=float, default=0.5, help="seconds kept after the arms settle")
ap.add_argument("--write", action="store_true")
args = ap.parse_args()

SRC = HF_LEROBOT_HOME / args.repo_id
TMP, OLD = SRC.with_name(SRC.name + "_trimming"), SRC.with_name(SRC.name + "_untrimmed")
info = json.loads((SRC / "meta/info.json").read_text())
fps, cams = info["fps"], [k for k, v in info["features"].items() if v["dtype"] == "video"]
data_files = sorted((SRC / "data").glob("*/*.parquet"))
frames = pd.concat([pd.read_parquet(f) for f in data_files], ignore_index=True)

new_len = {}
for ep, g in frames.groupby("episode_index"):
    x = np.stack(g["observation.state"])
    away = np.where((np.abs(x - np.median(x[-10:], axis=0)) > args.tol).any(axis=1))[0]
    settled = away[-1] + 1 if len(away) else len(x)
    new_len[ep] = int(min(len(x), settled + round(args.keep * fps)))
    print(f"episode {ep:3d}: {len(x) / fps:5.1f} s -> {new_len[ep] / fps:5.1f} s")
print(f"total: {len(frames) / fps:.0f} s -> {sum(new_len.values()) / fps:.0f} s")
if not args.write:
    sys.exit("Nothing changed. Add --write to cut them.")
if subprocess.run(["pgrep", "-f", "record_keys.py|lerobot-record"], capture_output=True).returncode == 0:
    sys.exit("A recording is running: quit it first.")
for d in (TMP, OLD):
    if d.exists():
        sys.exit(f"{d} already exists: move or delete it first.")

shutil.copytree(SRC / "meta", TMP / "meta")
start = dict(zip(new_len, np.cumsum([0, *new_len.values()])[:-1].tolist()))   # first global index of each episode

for f in data_files:
    t = pq.read_table(f)
    ep, fr = t["episode_index"].to_numpy(), t["frame_index"].to_numpy()
    t = t.filter(pa.array(fr < np.array([new_len[e] for e in ep])))
    idx = np.array([start[e] for e in t["episode_index"].to_numpy()]) + t["frame_index"].to_numpy()
    i = t.schema.get_field_index("index")
    t = t.set_column(i, t.schema.field(i), pa.array(idx, type=t.schema.field(i).type))
    out = TMP / f.relative_to(SRC)
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t, out)
frames = pd.concat([pd.read_parquet(TMP / f.relative_to(SRC)) for f in data_files], ignore_index=True)

meta_files = sorted((TMP / "meta/episodes").glob("*/*.parquet"))
metas = {f: pd.read_parquet(f) for f in meta_files}
rows = pd.concat(metas.values(), ignore_index=True).set_index("episode_index")
video_ts = {}
jobs = []
for cam in cams:
    c = f"videos/{cam}/"
    for (chunk, file), g in rows.groupby([c + "chunk_index", c + "file_index"]):
        g = g.sort_values(c + "from_timestamp")
        a = [round(s * fps) for s in g[c + "from_timestamp"]]
        rel = info["video_path"].format(video_key=cam, chunk_index=chunk, file_index=file)
        (TMP / rel).parent.mkdir(parents=True, exist_ok=True)
        jobs.append((SRC / rel, TMP / rel, [(s, s + new_len[e]) for s, e in zip(a, g.index)],
                     fps, encoder_config_from_video_info(info["features"][cam].get("info"))))
        at = 0
        for e in g.index:
            video_ts[cam, e] = (at / fps, (at + new_len[e]) / fps)
            at += new_len[e]
with ThreadPoolExecutor(4) as pool:
    list(pool.map(lambda j: _keep_episodes_from_video_with_av(*j), jobs))

numeric = {k: v for k, v in info["features"].items() if v["dtype"] not in ("video", "image", "string")}
all_stats = []
for f, m in metas.items():
    ep_stats = []
    for r in m.index:
        e = m.at[r, "episode_index"]
        g = frames[frames.episode_index == e]
        st = compute_episode_stats({k: np.stack(g[k]) for k in numeric}, numeric)
        ep_stats.append(st)
        m.at[r, "length"] = new_len[e]
        m.at[r, "dataset_from_index"], m.at[r, "dataset_to_index"] = start[e], start[e] + new_len[e]
        for cam in cams:
            m.at[r, f"videos/{cam}/from_timestamp"], m.at[r, f"videos/{cam}/to_timestamp"] = video_ts[cam, e]
    for k in numeric:
        for name in ep_stats[0][k]:
            if f"stats/{k}/{name}" in m:
                m[f"stats/{k}/{name}"] = pd.Series([np.ravel(s[k][name]) for s in ep_stats], index=m.index, dtype=object)
    all_stats += ep_stats
    m.to_parquet(f, index=False)
stats = json.loads((SRC / "meta/stats.json").read_text())          # image statistics are kept as they were
write_stats({**{k: {n: np.array(v) for n, v in s.items()} for k, s in stats.items()}, **aggregate_stats(all_stats)}, TMP)
info["total_frames"] = len(frames)
(TMP / "meta/info.json").write_text(json.dumps(info, indent=4))

# Check: first and last frame of every episode must match the original recording in every camera.
old, new = LeRobotDataset(args.repo_id, root=SRC), LeRobotDataset(args.repo_id, root=TMP)
assert len(new) == len(frames) == sum(new_len.values()) and new.meta.total_episodes == old.meta.total_episodes
worst = 0.0
for e, n in new_len.items():
    o0 = int(old.meta.episodes[int(e)]["dataset_from_index"])
    for k in (0, n - 1):
        a, b = old[o0 + k], new[start[e] + k]
        assert int(b["episode_index"]) == e and int(b["frame_index"]) == k and (a["action"] == b["action"]).all()
        worst = max(worst, *(float((a[c].float() - b[c].float()).abs().mean()) for c in cams))
print(f"checked first and last frames: largest picture difference {worst:.4f} (0 = identical)")
if worst > 0.02:
    sys.exit(f"The pictures don't line up, so nothing was swapped. Look at {TMP}")
SRC.rename(OLD)
TMP.rename(SRC)
print(f"done: {SRC}\noriginal kept in {OLD}")
