"""DAgger for infer_pi05.py robot --dagger: let the policy drive, take over with the leader arms
when it goes wrong, and record the correction as a training episode.

Keys (this terminal must be focused):
    b   policy driving: stop it; the leader arms move to match the followers and hold there
        after that:     take hold of both leaders, press b again: you drive, and it records
    n   stop recording (kept); the arms hold
    m   delete the latest recording (the one in progress, or the one you just stopped)
    p   hand back to the policy
    r   both followers back to the starting pose, where they wait; r again: the policy starts over
    0-9 change the stage prompt (with --planner off)
    q   quit, keeping the latest recording. Ctrl+C also quits, but drops one still in progress

Each correction is one episode, labelled with the stage prompt it started in, in the same format as
the demos. Like record_keys.py, a stopped episode is written to disk only at the next b / p / r / q,
so m can only undo the latest one.
"""
import shutil
import sys
import time

from run_keys import RunKeys

GIB = 2**30
RAMP_S = 1.0        # after the handover, blend from the held pose to the leaders over this long
MIN_FRAMES = 15     # shorter recordings are dropped (key pressed twice by accident)
MAX_GAP = 15.0      # largest leader/follower difference (degrees) at which recording may start
MAX_GRIPPER_GAP = 40.0   # grippers: percent of travel


class Dagger(RunKeys):
    HELP = ("b = take over / record, n = stop, m = delete latest, p = policy, "
            "r = back to the starting pose (r again = start the policy over), q = quit")
    # policy -> holding -> recording -> holding -> policy, and from policy or holding: -> homing -> waiting
    ALLOWED = {"policy": "brq", "holding": "bmprq", "recording": "nmq", "homing": "", "waiting": "bprq"}

    def __init__(self, leader, features, robot_type, fps, repo_id, max_episode_s=120, num_stages=0):
        from lerobot.utils.constants import HF_LEROBOT_HOME
        super().__init__(num_stages)
        self.leader, self.features, self.robot_type, self.fps = leader, features, robot_type, fps
        self.repo_id, self.root = repo_id, HF_LEROBOT_HOME / repo_id
        self.max_episode_s = max_episode_s
        self.pending = False          # a stopped episode, in memory only
        self.saved = 0
        self.dataset = None
        self.leader_home = None       # where the leaders rested at the start: parked there before they go limp
        self._leaders_on = False
        self._check_disk(1.0)
        # Now, not at the first takeover: it takes seconds (the control loop would freeze with the leaders
        # still stiff), and a format mismatch should show up before anything moves.
        self._open_dataset()

    # ------------------------------------------------------------ set-up
    def start(self):
        self.leader_home = self.leader.get_action()
        super().start()

    def _check_disk(self, need_gib):
        folder = self.root
        while not folder.exists():
            folder = folder.parent
        free = shutil.disk_usage(folder).free / GIB
        if free < need_gib:
            raise RuntimeError(f"only {free:.1f} GB free on disk, need {need_gib:.1f} GB to record safely")
        return free

    def _open_dataset(self):
        from lerobot.common.control_utils import sanity_check_dataset_robot_compatibility
        from lerobot.datasets import LeRobotDataset
        # streaming: video is encoded while recording, so saving an episode takes a moment, not a minute
        writer = dict(streaming_encoding=True, encoder_queue_maxsize=200)
        if (self.root / "meta" / "info.json").exists():
            self.dataset = LeRobotDataset.resume(self.repo_id, root=self.root, **writer)
            robot = type("Robot", (), {"robot_type": self.robot_type})
            sanity_check_dataset_robot_compatibility(self.dataset, robot, self.fps, self.features)
            print(f"adding corrections to {self.root} ({self.dataset.num_episodes} so far)")
        else:
            self.dataset = LeRobotDataset.create(self.repo_id, self.fps, root=self.root, robot_type=self.robot_type,
                                                 features=self.features, use_videos=True, **writer)
            print(f"new dataset for corrections: {self.root}")

    # ------------------------------------------------------------ leader arms
    def _move_leaders(self, target, seconds):
        """Drive the leaders to `target` in a straight line. They start from where they are: the goal is
        set to the present position before the torque comes on, so an old goal can't make them jump."""
        now = self.leader.get_action()
        self.leader.send_feedback(now)
        self._leaders_on = True
        self.leader.enable_torque()
        n = max(1, int(seconds * 30))
        for i in range(1, n + 1):
            a = i / n
            a = a * a * (3 - 2 * a)
            self.leader.send_feedback({k: now[k] + (target.get(k, now[k]) - now[k]) * a for k in now})
            time.sleep(1 / 30)

    def _hold_leaders(self):
        self.leader.send_feedback(self.leader.get_action())
        self._leaders_on = True
        self.leader.enable_torque()

    def _release_leaders(self):
        self.leader.disable_torque()
        self._leaders_on = False

    def _park_leaders(self):
        """Back to where they rested at the start, then limp, so they don't drop."""
        if self._leaders_on:
            print("leader arms going back to rest: let go of them")
            self._move_leaders(self.leader_home, 2.0)
            self._release_leaders()

    def _gap(self, held):
        """The joint furthest from the followers' pose beyond its limit, as text, or None."""
        now = self.leader.get_action()
        over = {k: abs(now[k] - held[k]) - (MAX_GRIPPER_GAP if "gripper" in k else MAX_GAP) for k in held}
        k = max(over, key=over.get)
        return f"{k.removesuffix('.pos')} is {abs(now[k] - held[k]):.0f} off" if over[k] > 0 else None

    # ------------------------------------------------------------ episodes
    def _save_pending(self):
        if self.pending:
            self.pending = False
            self.dataset.save_episode()
            self.saved += 1
            print(f"saved correction {self.saved} ({self.dataset.num_episodes} in the dataset)")

    def _drop(self):
        self.dataset.clear_episode_buffer()
        self.pending = False

    def _stop_recording(self):
        """-> holding: the followers keep the last command, the leaders hold where your hands left them."""
        self.mode = "holding"
        self._hold_leaders()
        if self._frames < MIN_FRAMES:
            if self.dataset.has_pending_frames():
                self._drop()
            print("too short, not kept")
        else:
            self.pending = True
            print(f"stopped: {self._frames / self.fps:.1f} s kept. m = delete it, b = record another, "
                  "p = policy, r = back to the starting pose")

    # ------------------------------------------------------------ control loop
    def _step(self, cmd, raw, held, prompt):
        if cmd == "q" and self.mode == "recording":
            self._stop_recording()
        if cmd == "q" or (cmd and cmd.isdecimal()):
            return super()._step(cmd, raw, held, prompt)

        if self.mode in ("policy", "waiting"):
            if cmd == "b":
                print("policy stopped. Leader arms are moving to match: keep your hands clear...")
                self._move_leaders(held, 2.0)
                self.mode = "holding"
                print("take hold of BOTH leader arms, then press b to drive and record (p = back to the policy)")
                return "send", held
            return super()._step(cmd, raw, held, prompt)

        if self.mode == "holding":
            if cmd == "m":
                if self.pending:
                    self._drop()
                    print("deleted the latest correction")
                else:
                    print("nothing to delete: earlier corrections are already saved")
            elif cmd in ("p", "r"):
                self._save_pending()
                self._park_leaders()
                if cmd == "r":
                    return self._go_home()
                self.mode = "policy"
                print("policy drives again")
                return "resume", None
            elif cmd == "b":
                self._save_pending()
                gap = self._gap(held)
                if gap:
                    print(f"leaders don't match the followers ({gap}): realigning, keep your hands clear...")
                    self._move_leaders(held, 1.5)
                    print("press b again to record")
                    return "send", held
                try:
                    self._check_disk(0.5)
                except RuntimeError as e:
                    print(f"NOT recording: {e}")
                    return "send", held
                self._prompt, self._from, self._frames = prompt, dict(held), 0
                self._release_leaders()
                self._t0 = time.perf_counter()
                self.mode = "recording"
                print(f"RECORDING correction {self.saved + 1} [{prompt}]: you drive (n = stop, m = delete)")
            return "send", held

        # recording
        if cmd == "m":
            self._drop()
            self.mode = "holding"
            self._hold_leaders()
            print("deleted. b = record again, p = policy, r = back to the starting pose")
            return "send", held
        if cmd == "n":
            self._stop_recording()
            return "send", held
        lead = self.leader.get_action()
        a = min(1.0, (time.perf_counter() - self._t0) / RAMP_S)
        return "send", {k: self._from[k] + (lead[k] - self._from[k]) * a for k in self._from}

    def record(self, raw, sent):
        """Call after sending a step's action: stores the frame if recording."""
        if self.mode != "recording":
            return
        from lerobot.utils.feature_utils import build_dataset_frame
        self.dataset.add_frame({**build_dataset_frame(self.features, raw, prefix="observation"),
                                **build_dataset_frame(self.features, sent, prefix="action"), "task": self._prompt})
        self._frames += 1
        if self._frames >= self.max_episode_s * self.fps:
            print(f"hit the {self.max_episode_s:.0f} s limit")
            self._stop_recording()

    # ------------------------------------------------------------ end
    def close(self):
        """Save what was kept, rest the leaders, restore the terminal. Never raises: the followers still
        have to be brought home after this."""
        self._busy = True

        def save():
            if self.dataset is None:
                return
            if self.mode == "recording":
                self._drop()
                print("dropped the unfinished correction")
            self._save_pending()
            self.dataset.finalize()
            print(f"{self.saved} corrections saved this session, {self.dataset.num_episodes} in total, at {self.root}\n"
                  f"upload with:  python scripts/upload_dataset.py {self.repo_id} --private")

        for what, fn in (("saving", save), ("resting the leader arms", self._park_leaders),
                         ("disconnecting the leader arms", self.leader.disconnect),
                         ("restoring the terminal", lambda: self.listener and self.listener.stop())):
            try:
                fn()
            except Exception as e:
                print(f"DAgger: {what} failed: {e!r}", file=sys.stderr)
