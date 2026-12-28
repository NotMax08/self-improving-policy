"""VLM stage planner: watches the cameras and decides which subtask the policy should be doing.

The policy (trained on the subtask-labelled dataset) only knows how to carry out one subtask
prompt at a time, e.g. "open the case". This planner runs in a background thread: every few
seconds it sends the latest camera frames to Claude, which says which stage the task is in.
The robot loop reads `planner.current_text` and uses it as the prompt for the next chunk.

    planner = StagePlanner(stages)
    planner.start()
    ... every control tick:
        planner.update(frames)                 # {camera: HxWx3 uint8 RGB}, cheap
        prompt = planner.current_text
    planner.stop()

A stage only changes after `confirm` decisions in a row agree (2 by default), so one bad
answer can't throw the policy into the wrong stage. Going back a stage is allowed (the lid
can fall shut, as in episode 43).

Check it on a recorded episode before trusting it on the robot (costs a few cents):

    python stage_planner.py eval --episode 21

Credentials: the Anthropic SDK reads ANTHROPIC_API_KEY (or a profile from `ant auth login`).
"""
import argparse
import base64
import io
import json
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_PLANNER_MODEL = "claude-opus-5-5"

# What each stage looks like, so the model can tell where one ends and the next begins.
# Keys are the exact subtask prompts the policy was trained with (scripts/apply_subtasks.py).
STAGE_HINTS = {
    "pick up the case": "The closed AirPod case is on the table; the arms reach for it, grasp it and lift it. "
                        "Ends when the case is held in the gripper(s) and the lid starts to be opened.",
    "open the case": "The case is held and the lid is being flipped open. Ends when the lid is open and an arm "
                     "starts reaching into the case for the AirPod.",
    "take the AirPod out and put it on the table": "The lid is open; an arm grasps an AirPod, pulls it out of the "
                     "case and lets go of it on the table. Ends when the AirPod is out of the case and released.",
    "close the case and put it on the table": "The AirPod is already out. The lid is shut, the case is set down on "
                     "the table and the arms return to rest. This is the last stage.",
}

SYSTEM = """You are the stage supervisor for a two-armed robot doing a multi-stage manipulation task.
A low-level policy carries out one stage at a time; you decide which stage it should be doing now,
from the robot's camera images. You see three cameras: a fixed top camera looking down at the table,
and a camera on each wrist (close-up views of the grippers).

Stages normally happen in order. Move on to the next stage only when the images show that the current
stage is finished. Go back to an earlier stage only when the images clearly show that its result was
undone (for example the lid fell shut again). If unsure, keep the current stage.
Set task_complete to true only when the last stage is clearly finished.
Keep the reason to one short sentence about what you see."""


def _jpeg_b64(img, width):
    from PIL import Image
    im = Image.fromarray(np.asarray(img, dtype=np.uint8))
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return base64.standard_b64encode(buf.getvalue()).decode()


class StagePlanner:
    def __init__(self, stages, model=DEFAULT_PLANNER_MODEL, interval=3.0, confirm=2, start_stage=0,
                 image_width=384, effort="low", log_path=None, verbose=True):
        import anthropic
        self.stages = list(stages)
        self.model, self.interval, self.confirm = model, interval, max(1, confirm)
        self.image_width, self.effort, self.verbose = image_width, effort, verbose
        self.client = anthropic.Anthropic(timeout=30.0, max_retries=1)
        self.current = start_stage
        self.complete = False
        self.last = None                 # last decision: dict(stage, reason, latency, ...)
        self._streak = (None, 0)         # (proposed stage, how many times in a row)
        self._run_id = 0                 # goes up with every restart()
        self._frames = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._t0 = time.time()
        self._log = open(log_path, "a") if log_path else None
        self.schema = {
            "type": "object",
            "properties": {
                "stage": {"type": "integer", "enum": list(range(len(self.stages))),
                          "description": "index of the stage the robot should be doing now"},
                "task_complete": {"type": "boolean"},
                "reason": {"type": "string"},
            },
            "required": ["stage", "task_complete", "reason"],
            "additionalProperties": False,
        }

    # -------------------------------------------------------------- state
    @property
    def current_text(self):
        return self.stages[self.current]

    def update(self, frames):
        """Hand over the latest camera frames ({name: HxWx3 uint8 RGB}). Call as often as you like."""
        with self._lock:
            self._frames = frames

    def restart(self, stage=0):
        """Back to `stage` for a new run. Asks nothing until the next update()."""
        with self._lock:
            self._run_id += 1
            self._frames = None
        self.current, self.complete, self._streak = stage, False, (None, 0)

    def check(self):
        """Fail early (before the arms move) if the credentials or model name are wrong. Uses no tokens."""
        import anthropic
        try:
            self.client.models.retrieve(self.model)
        except anthropic.AuthenticationError:
            return "no valid Anthropic credentials: run `ant auth login` or set ANTHROPIC_API_KEY"
        except anthropic.NotFoundError:
            return f"model {self.model!r} not found"
        except anthropic.APIStatusError as e:
            return f"API error {e.status_code}: {e.message}"
        except anthropic.APIConnectionError:
            return "can't reach the Anthropic API (network?)"
        except anthropic.AnthropicError as e:
            return str(e)
        except TypeError as e:                     # the SDK's "Could not resolve authentication method"
            return "no Anthropic credentials found: run `ant auth login` or set ANTHROPIC_API_KEY" \
                if "authentication" in str(e) else str(e)
        return None

    # -------------------------------------------------------------- one decision
    def ask(self, frames, current=None):
        """Ask the VLM once. Returns dict(stage, task_complete, reason, latency) or None on failure."""
        import anthropic
        current = self.current if current is None else current
        stage_list = "\n".join(
            f"{i}. \"{s}\"" + (f": {STAGE_HINTS[s]}" if s in STAGE_HINTS else "") for i, s in enumerate(self.stages))
        content = [{"type": "text", "text": f"Stages:\n{stage_list}\n\nThe policy is currently doing stage "
                                            f"{current} (\"{self.stages[current]}\")."}]
        for name, img in frames.items():
            content.append({"type": "text", "text": f"{name.replace('_', ' ')} camera:"})
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                        "data": _jpeg_b64(img, self.image_width)}})
        content.append({"type": "text", "text": "Which stage should the robot be doing now?"})
        t = time.time()
        try:
            resp = self.client.beta.messages.create(
                model=self.model,
                max_tokens=4096,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                system=SYSTEM,
                messages=[{"role": "user", "content": content}],
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": self.schema}},
            )
        except anthropic.AuthenticationError:
            self._say("planner: no valid Anthropic credentials (set ANTHROPIC_API_KEY or run `ant auth login`)")
            return None
        except anthropic.RateLimitError:
            self._say("planner: rate limited, keeping the current stage")
            return None
        except anthropic.APIStatusError as e:
            self._say(f"planner: API error {e.status_code}: {e.message}")
            return None
        except anthropic.APIConnectionError as e:
            self._say(f"planner: connection problem ({type(e).__name__}), keeping the current stage")
            return None
        except TypeError as e:
            if "authentication" not in str(e):
                raise
            self._say("planner: no Anthropic credentials found (run `ant auth login` or set ANTHROPIC_API_KEY)")
            return None
        latency = time.time() - t
        if resp.stop_reason == "refusal":
            self._say("planner: the request was declined, keeping the current stage")
            return None
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if resp.stop_reason == "max_tokens" or text is None:
            self._say(f"planner: no answer (stop_reason={resp.stop_reason})")
            return None
        out = json.loads(text)
        out["latency"] = round(latency, 2)
        return out

    def step(self, frames):
        """Ask once and apply the confirm rule. Returns the decision (or None)."""
        run = self._run_id
        d = self.ask(frames)
        if d is None or run != self._run_id:       # restarted meanwhile: this answer is about the old run
            return None
        proposed = d["stage"]
        n = self._streak[1] + 1 if self._streak[0] == proposed else 1
        self._streak = (proposed, n)
        prev = self.current
        if proposed != self.current and n >= self.confirm:
            self.current = proposed
            self._say(f"planner: stage {prev} -> {proposed} \"{self.stages[proposed]}\" ({d['reason']})")
        if d["task_complete"] and self.current == len(self.stages) - 1 and not self.complete:
            self.complete = True
            self._say(f"planner: task looks complete ({d['reason']})")
        d.update(current=self.current, previous=prev, time=round(time.time() - self._t0, 1))
        self.last = d
        if self._log:
            self._log.write(json.dumps(d) + "\n")
            self._log.flush()
        if self.verbose and proposed == self.current == prev:
            print(f"planner: stays on {self.current} ({d['latency']:.1f}s) {d['reason']}", flush=True)
        elif self.verbose and proposed != self.current:
            print(f"planner: proposes {proposed}, waiting for {self.confirm - n} more ({d['reason']})", flush=True)
        return d

    # -------------------------------------------------------------- background thread
    def start(self):
        self._thread = threading.Thread(target=self._run, name="stage-planner", daemon=True)
        self._thread.start()
        self._say(f"planner: {self.model}, every {self.interval:.0f}s, starting at stage {self.current} "
                  f"\"{self.current_text}\"")

    def _run(self):
        while not self._stop.is_set():
            t = time.time()
            with self._lock:
                frames = self._frames
            if frames is not None:
                try:
                    self.step(frames)
                except Exception as e:      # never take the robot loop down with the planner
                    self._say(f"planner: {type(e).__name__}: {e}")
            self._stop.wait(max(0.0, self.interval - (time.time() - t)))

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        if self._log:
            self._log.close()

    def _say(self, msg):
        print(msg, flush=True)


# ------------------------------------------------------------------ offline check on a recorded episode
def evaluate(args):
    """Replay a labelled episode through the planner (with the confirm rule) and compare with the labels."""
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(args.dataset, revision=args.revision, episodes=[args.episode])
    stages = list(ds.meta.tasks.index)
    fps = ds.meta.fps
    planner = StagePlanner(stages, model=args.planner_model, confirm=args.confirm, effort=args.effort,
                           log_path=args.log, verbose=False)
    step = max(1, int(round(args.every * fps)))
    rows, correct, n = [], 0, 0
    print(f"episode {args.episode}: {len(ds)} frames, a decision every {args.every:.1f}s with {args.planner_model}")
    for i in range(0, len(ds), step):
        item = ds[i]
        frames = {k.removeprefix("observation.images."):
                  (item[k].permute(1, 2, 0).clamp(0, 1) * 255).to(torch.uint8).numpy()
                  for k in ds.meta.camera_keys}
        truth = stages.index(item["task"])
        d = planner.step(frames)
        got = planner.current
        n += 1
        correct += got == truth
        mark = "ok " if got == truth else "XX "
        print(f"{mark}{i / fps:6.1f}s  label {truth}  planner {got}"
              + (f"  (said {d['stage']}, {d['latency']:.1f}s) {d['reason']}" if d else "  (no answer)"), flush=True)
        rows.append((i / fps, truth, got))
    print(f"\nplanner agreed with the labels on {correct}/{n} decisions ({100 * correct / max(n, 1):.0f}%)")
    print("Disagreements right at a stage change are expected: the confirm rule adds about "
          f"{(args.confirm - 1) * args.every:.0f}s of delay, and the labels are about +-0.5s accurate.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Check the VLM stage planner on a recorded, labelled episode.")
    ap.add_argument("cmd", choices=["eval"])
    ap.add_argument("--episode", type=int, default=21, help="default 21 (held out of training)")
    ap.add_argument("--dataset", default="notmaxxx/airpods_manipulation_subtasks")
    ap.add_argument("--revision", default="v3.0")
    ap.add_argument("--every", type=float, default=3.0, help="seconds of video between decisions")
    ap.add_argument("--confirm", type=int, default=2)
    ap.add_argument("--planner-model", default=DEFAULT_PLANNER_MODEL)
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--log", default=None, help="append every decision to this .jsonl file")
    evaluate(ap.parse_args())
