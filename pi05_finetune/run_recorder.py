"""Records what the policy does in infer_pi05.py robot --record: every attempt, from a start of the policy to
the next r (or q), becomes one folder that chunk_overlay.py can draw the action chunks on.

    recordings/20261228-153000/attempt_01/
        top.mp4, left_wrist.mp4, right_wrist.mp4    the camera pictures the policy got, one per control step
        log.npz      per frame: time, state, action sent, stage, steps played; per plan: the chunk, the frame it was made from
                     (plan_obs) and the frame it started on (plan_start)
        meta.json    model, settings, how the attempt ended

Only frames where the policy drives are kept. Encoding runs in a thread, so the control loop isn't held up;
if anything goes wrong there, recording stops and the robot run goes on.
"""
import json
import queue
import shutil
import threading
import time

import av
import numpy as np

MIN_FREE = 1.0          # GB: below this, an attempt isn't recorded
MAX_WAITING = 150       # pictures waiting to be encoded, 5 s; beyond that they are dropped


class VideoWriter:
    def __init__(self, path, width, height, fps, crf=18, preset="veryfast"):
        self.file = av.open(str(path), "w")
        self.stream = self.file.add_stream("libx264", rate=int(round(fps)))
        self.stream.width, self.stream.height, self.stream.pix_fmt = width, height, "yuv420p"
        self.stream.options = {"crf": str(crf), "preset": preset}

    def write(self, rgb):
        for packet in self.stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")):
            self.file.mux(packet)

    def close(self):
        for packet in self.stream.encode():
            self.file.mux(packet)
        self.file.close()


class RunRecorder:
    def __init__(self, folder, joints, cams, fps, meta):
        self.folder, self.joints, self.cams, self.fps, self.meta = folder, list(joints), list(cams), fps, meta
        self.attempts = []             # folders of finished attempts
        self._n = 0
        self._log = None               # of the attempt being recorded; None between attempts
        self._broken = False
        self._jobs = queue.Queue()
        self._thread = threading.Thread(target=self._work, name="recorder", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ control loop side
    def cut(self):
        """The policy was reset: step counts start again from 0."""
        if self._log:
            self._log["segment"] += 1

    def frame(self, raw, action, prompt, count, plan=None):
        """Once per control step the policy drives. count: steps played since the last reset, before this one.
        plan: (chunk, count its observation was taken at) if a new chunk starts with this step."""
        if self._broken:
            return
        if self._log is None:
            self._begin()
        log = self._log
        if log.get("skip") or self._jobs.qsize() > MAX_WAITING:
            log["dropped"] = log.get("dropped", 0) + 1
            return
        i = len(log["time"])
        log["seen"].setdefault((log["segment"], count), i)
        log["time"].append(time.perf_counter())
        log["state"].append([raw[k] for k in self.joints])
        log["action"].append([action[k] for k in self.joints])
        log["prompt"].append(prompt)
        log["count"].append(count)
        if plan is not None:
            chunk, seen_at = plan
            log["plan"].append(np.array(chunk, np.float32))
            log["plan_obs"].append(log["seen"].get((log["segment"], seen_at), i))
            log["plan_start"].append(i)
        self._jobs.put(("frame", log["dir"], {c: raw[c] for c in self.cams}))

    def _begin(self):
        self._n += 1
        d = self.folder / f"attempt_{self._n:02d}"
        self._log = {"dir": d, "segment": 0, "seen": {}, **{k: [] for k in (
            "time", "state", "action", "prompt", "count", "plan", "plan_obs", "plan_start")}}
        parent = next(p for p in d.parents if p.exists())
        free = shutil.disk_usage(parent).free / 1e9
        if free < MIN_FREE:
            self._log["skip"] = True
            print(f"NOT recording this attempt: only {free:.1f} GB free on disk")

    def end(self, reason):
        """The attempt is over. reason: 'r', 'q', ..."""
        log, self._log = self._log, None
        if log and log["time"]:
            self._jobs.put(("end", log, reason))

    def close(self, reason):
        """Finish writing. Returns the folders of all recorded attempts."""
        self.end(reason)
        self._jobs.put(None)
        self._thread.join(timeout=60)
        return self.attempts

    # ------------------------------------------------------------ writer thread
    def _work(self):
        writers = {}
        while (job := self._jobs.get()) is not None:
            if self._broken:
                continue
            try:
                if job[0] == "frame":
                    _, d, pictures = job
                    if not writers:
                        d.mkdir(parents=True, exist_ok=True)
                        writers = {c: VideoWriter(d / f"{c}.mp4", p.shape[1], p.shape[0], self.fps)
                                   for c, p in pictures.items()}
                    for c, p in pictures.items():
                        writers[c].write(p)
                else:
                    for w in writers.values():
                        w.close()
                    writers = {}
                    self._save(job[1], job[2])
            except Exception as e:
                self._broken = True
                print(f"recording stopped (the robot run goes on): {e!r}")

    def _save(self, log, reason):
        t = np.array(log["time"])
        prompts = list(dict.fromkeys(log["prompt"]))
        np.savez_compressed(
            log["dir"] / "log.npz", time=t - t[0], state=np.array(log["state"], np.float32),
            action=np.array(log["action"], np.float32), prompt=np.array([prompts.index(p) for p in log["prompt"]]),
            count=np.array(log["count"]), plan=np.array(log["plan"], np.float32).reshape(len(log["plan"]), -1, len(self.joints)),
            plan_obs=np.array(log["plan_obs"], int), plan_start=np.array(log["plan_start"], int))
        (log["dir"] / "meta.json").write_text(json.dumps(
            {**self.meta, "fps": self.fps, "cameras": self.cams, "joints": self.joints, "prompts": prompts,
             "ended_by": reason, "frames": len(t), "dropped_frames": log.get("dropped", 0),
             "seconds": round(float(t[-1] - t[0]), 2)}, indent=1))
        self.attempts.append(log["dir"])
        print(f"recorded {log['dir'].name}: {t[-1] - t[0]:.0f} s, {len(log['plan'])} plans, ended by {reason}")
