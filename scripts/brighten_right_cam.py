#!/usr/bin/env python
"""Copy a local LeRobot v3.0 dataset with the right wrist camera brightened.

For demos recorded at exposure 83: follows the camera's measured 83 -> 320 response, so they look
like demos recorded at 320 (RIGHT_WRIST_EXPOSURE). Areas that were recorded as black stay nearly
black. Other cameras, actions and task labels are unchanged (their files are hard-linked).

    python scripts/brighten_right_cam.py notmaxxx/SRC notmaxxx/DST
"""
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

import av
import cv2
import numpy as np
import pandas as pd

from lerobot.configs.video import encoder_config_from_video_info
from lerobot.utils.constants import HF_LEROBOT_HOME

CAM = "observation.images.right_wrist"
FINE = np.arange(0, 256, .25)
CURVE = np.interp(FINE, [0, 1, 2, 3, 6, 10, 15, 20, 30, 45, 90, 150, 200, 255],
                  [2, 6, 12, 17, 27, 46, 66, 81, 97, 120, 174, 228, 247, 255]).astype(np.float32)


def brighten(rgb):
    y, cr, cb = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32))
    soft, mid = cv2.GaussianBlur(y, (0, 0), 5), cv2.GaussianBlur(y, (0, 0), 1.5)
    # Smooth compression blocks where there is almost no signal, but keep real edges sharp.
    w, w2 = np.clip((soft - 2) / 4, 0, 1), np.clip((mid - 6) / 10, 0, 1)
    y2 = np.where(np.abs(y - soft) > 6, y, (1 - w) * soft + w * ((1 - w2) * mid + w2 * y))
    out = np.interp(y2, FINE, CURVE).astype(np.float32)
    g = np.clip(out / np.maximum(y2, 1), 1, 1.5) * np.clip((soft - 6) / 20, 0, 1)   # drop colour that is only noise
    cr, cb = (128 + (cv2.GaussianBlur(c, (0, 0), 2) - 128) * g for c in (cr, cb))
    return cv2.cvtColor(np.clip(cv2.merge([out, cr, cb]), 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2RGB)


def convert(job):
    src, dst, fps, vinfo, bounds = job          # bounds: [(episode, first frame, end frame)] in this file
    cv2.setNumThreads(1)
    enc = encoder_config_from_video_info(vinfo)
    hists = {e: np.zeros((3, 256), np.int64) for e, _, _ in bounds}
    owner = {i: e for e, a, b in bounds for i in range(a, b)}
    with av.open(src) as vin, av.open(dst, "w", options={"movflags": "faststart"}) as vout:
        s = vin.streams.video[0]
        s.thread_type = "AUTO"
        o = vout.add_stream(enc.vcodec, rate=Fraction(fps), options=enc.get_codec_options(as_strings=True))
        o.width, o.height, o.pix_fmt, o.time_base = s.width, s.height, enc.pix_fmt, Fraction(1, fps)
        n = 0
        for f in vin.decode(s):
            img = brighten(f.to_ndarray(format="rgb24"))
            for c in range(3):
                hists[owner[n]][c] += np.bincount(img[..., c].ravel(), minlength=256)
            nf = av.VideoFrame.from_ndarray(img, format="rgb24")
            nf.pts, nf.time_base = n, Fraction(1, fps)
            vout.mux(o.encode(nf))
            n += 1
        vout.mux(o.encode())
    assert n == len(owner), f"{src}: {n} frames, metadata says {len(owner)}"
    return hists


def stats(h):
    v, n = np.arange(256) / 255, h.sum(1)
    mean = h @ v / n
    cum = np.cumsum(h, 1) / n[:, None]
    out = {"min": [v[np.flatnonzero(c)[0]] for c in h], "max": [v[np.flatnonzero(c)[-1]] for c in h],
           "mean": mean, "std": np.sqrt(np.maximum(h @ v**2 / n - mean**2, 0))}
    for q in (1, 10, 50, 90, 99):
        out[f"q{q:02d}"] = [v[np.searchsorted(c, q / 100)] for c in cum]
    return {k: [[[float(x)]] for x in xs] for k, xs in out.items()}


def main():
    src, dst = (HF_LEROBOT_HOME / a for a in sys.argv[1:3])
    if dst.exists():
        sys.exit(f"{dst} already exists")
    info = json.loads((src / "meta/info.json").read_text())
    for f in src.rglob("*"):
        rel = f.relative_to(src)
        if f.is_file() and rel.parts[0] != ".cache" and rel.parts[:2] != ("videos", CAM):
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            (shutil.copy2 if rel.parts[0] == "meta" else os.link)(f, dst / rel)
    metas = {f: pd.read_parquet(f) for f in sorted((dst / "meta/episodes").glob("*/*.parquet"))}
    eps, p, jobs = pd.concat(metas.values()), f"videos/{CAM}/", []
    for (c, i), g in eps.groupby([p + "chunk_index", p + "file_index"]):
        rel = info["video_path"].format(video_key=CAM, chunk_index=c, file_index=i)
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        starts = [round(t * info["fps"]) for t in g[p + "from_timestamp"]]
        jobs.append((str(src / rel), str(dst / rel), info["fps"], info["features"][CAM].get("info"),
                     [(e, a, a + n) for e, a, n in zip(g.episode_index, starts, g.length)]))
    hists = {}
    with ProcessPoolExecutor(min(3, len(jobs))) as pool:
        for h in pool.map(convert, jobs):
            hists |= h
            print(f"{len(hists)}/{len(eps)} episodes", flush=True)
    for f, m in metas.items():
        st = [stats(hists[e]) for e in m.episode_index]
        for k in st[0]:
            if f"stats/{CAM}/{k}" in m:
                m[f"stats/{CAM}/{k}"] = pd.Series([s[k] for s in st], index=m.index, dtype=object)
        m.to_parquet(f, index=False)
    s = json.loads((dst / "meta/stats.json").read_text())
    s[CAM].update({k: v for k, v in stats(sum(hists.values())).items() if k in s[CAM]})
    (dst / "meta/stats.json").write_text(json.dumps(s, indent=4))
    print("wrote", dst)


if __name__ == "__main__":
    main()
