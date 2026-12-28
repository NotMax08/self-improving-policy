"""Real-time chunking for infer_pi05.py robot --rtc: plan the next chunk in the background while the
arms play the current one, instead of stopping them for every plan.

Uses LeRobot's guided RTC (lerobot/policies/rtc, arXiv 2506.07339), which works with any pi0.5
checkpoint: the steps the arms play while the model is thinking are given to it as a prefix, and the
new chunk is steered to begin the same way and then blend into its own plan.

Time is counted in steps really played. A chunk planned from the observation of step k has its action
i meant for step k + i, so one that arrives d steps later is entered at action d. When no plan is
ready the arms hold, and the count stands still.
"""
import math
import queue
import threading
import time
from collections import deque

import torch

from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.rtc.relative import reanchor_relative_rtc_prefix
from lerobot.policies.utils import build_inference_frame
from lerobot.processor import (
    NormalizerProcessorStep, RelativeActionsProcessorStep, TransitionKey, create_transition)

DEFAULT_EVERY = 25     # steps between plans when --replan-every isn't given
BLEND = 10             # steps over which a new chunk goes from the old plan to its own, after the planning time


class RTC:
    def __init__(self, policy, preprocess, postprocess, features, device, fps, every=None, viz=None):
        self.policy, self.preprocess, self.postprocess = policy, preprocess, postprocess
        self.features, self.device, self.fps, self.viz = features, torch.device(device), fps, viz
        self.chunk = policy.config.chunk_size
        self.every = every or DEFAULT_EVERY
        self.relative = next((s for s in preprocess.get_steps(RelativeActionsProcessorStep) if s.enabled), None)
        self.normalizer = next(iter(preprocess.get_steps(NormalizerProcessorStep)), None)
        policy.requires_grad_(False)      # the guidance needs no gradient through the model: saves GPU memory
        policy.config.rtc_config = RTCConfig()
        policy.init_rtc_processor()

        self.latencies = deque(maxlen=5)  # seconds from observation to usable plan
        self.waited = 0                   # steps the arms held because no plan was ready
        self._requests, self._results = queue.Queue(), queue.Queue()
        self._busy = False                # the worker has a request; one at a time
        self._run = 0                     # goes up with reset(): plans of an earlier run are thrown away
        self._clear()
        self._thread = threading.Thread(target=self._work, name="rtc", daemon=True)
        self._thread.start()

    def _clear(self):
        self._plan, self._plan_step, self._step = None, 0, 0

    # ------------------------------------------------------------ control loop side
    def reset(self):
        """Forget the current plan and any being made; the next step() plans afresh."""
        self._run += 1
        self._clear()

    def warm_up(self, raw, prompt):
        """Plan on a real observation without moving: the first calls are slow, the last one gives the
        planning time that the first real plan is steered with."""
        plan = self._predict(raw, prompt, None, 0)
        for _ in range(2):
            t = time.perf_counter()
            self._predict(raw, prompt, plan[min(self.every, self.chunk - 10):], 10)
            self.latencies.append(time.perf_counter() - t)
        self.latencies.popleft()
        if self.viz:
            self.viz.take()
        delay = self._delay()
        print(f"RTC: a plan every {max(self.every, delay)} steps, made in the background in "
              f"{self.latencies[-1] * 1000:.0f} ms ({delay} steps)")
        if self.every <= BLEND:
            print(f"RTC: with --replan-every {self.every} each plan is replaced while it is still blending in, so the arms "
                  "react late to what the cameras see. 20-30 works better.")
        if max(self.every, delay) + delay > self.chunk:
            print(f"RTC: that is too slow for a plan every {self.every} steps of a {self.chunk}-step chunk: the arms "
                  "will stop and wait now and then. Use a smaller --replan-every.")

    def _delay(self):
        return math.ceil(max(self.latencies, default=0) * self.fps)

    def step(self, raw, prompt, now):
        """Once per control step. raw: the observation taken at `now` (perf_counter).
        Returns (action, started): (1, joints) absolute targets, or None to hold; and, if a new plan
        starts with this step, what it was made from: (raw, attention maps, prompt)."""
        started = None
        while not self._results.empty():
            run, step, had_prefix, plan, source, latency, error = self._results.get()
            self._busy = False
            if error is not None:
                raise error
            self.latencies.append(latency)
            if run != self._run:
                continue
            # Without a prefix nothing was playing meanwhile: the plan starts from its first action.
            self._plan, self._plan_step, started = plan, step if had_prefix else self._step, source
        i = self._step - self._plan_step
        left = None if self._plan is None or i >= len(self._plan) else self._plan[i:]
        if not self._busy and (left is None or i >= self.every):
            self._busy = True
            self._requests.put((self._run, self._step, raw, prompt, left, self._delay(), now))
        if left is None:
            self.waited += 1
            return None, None
        self._step += 1
        return left[:1], started

    @property
    def playing(self):
        """(chunk, step its observation was taken at) of the plan being played: absolute targets, for the recorder."""
        return self._plan.cpu().numpy(), self._plan_step

    @property
    def played(self):
        """Steps played since the last reset."""
        return self._step

    def stats(self):
        """Planning time and waits since the last call, as text."""
        waited, self.waited = self.waited, 0
        return f"planning {max(self.latencies, default=0) * 1000:.0f} ms, waited {waited} steps"

    def close(self):
        self._requests.put(None)
        self._thread.join(timeout=5)

    # ------------------------------------------------------------ worker thread: the only user of the model
    def _work(self):
        while (job := self._requests.get()) is not None:
            run, step, raw, prompt, left, delay, t = job
            plan = source = latency = error = None
            try:
                plan = self._predict(raw, prompt, left, delay)
                source = (raw, self.viz.take() if self.viz else None, prompt)
                latency = time.perf_counter() - t
            except Exception as e:        # raised again in the control loop, which brings the arms home
                error = e
            self._results.put((run, step, left is not None, plan, source, latency, error))

    @torch.no_grad()
    def _predict(self, raw, prompt, left, delay):
        """(chunk, action) absolute joint targets from this observation. left: the old plan from this step on."""
        batch = self.preprocess(build_inference_frame(raw, self.device, self.features, task=prompt))
        prefix = None if left is None else self._to_model(left)
        delay = 0 if left is None else min(delay, len(left))
        actions = self.policy.predict_action_chunk(     # follow the old plan for `delay` steps, then let go of it
            batch, inference_delay=delay, prev_chunk_left_over=prefix, execution_horizon=delay + BLEND)
        plan = self.postprocess(actions)[0].float()
        if not torch.isfinite(plan).all():
            raise RuntimeError("the policy returned invalid actions")
        return plan

    def _to_model(self, left):
        """Absolute targets -> what the model predicts: relative to the pose just observed, normalized."""
        if self.relative:
            return reanchor_relative_rtc_prefix(left, self.relative.get_cached_state(), self.relative,
                                                self.normalizer, self.device)
        return self.normalizer(create_transition(action=left))[TransitionKey.ACTION].to(self.device)
