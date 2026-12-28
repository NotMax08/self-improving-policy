"""Keys for infer_pi05.py robot, so the scene can be reset without quitting and reloading the model.

    r     arms back to the starting pose, where they wait; r again: the policy starts over
    0-9   change the stage prompt (with --planner off)
    q     quit

dagger.py adds its own keys to these. The terminal must be focused.
"""


class RunKeys:
    HELP = "r = back to the starting pose (r again = start the policy over), q = quit"
    ALLOWED = {"policy": "rq", "homing": "", "waiting": "rq"}

    def __init__(self, num_stages=0):
        self.num_stages = num_stages
        self.mode = "policy"          # policy -> homing -> waiting -> policy
        self.listener = None
        self._cmd, self._busy = None, True

    def start(self):
        from lerobot.utils.keyboard_input import TerminalKeyListener
        # Not the global (X11) listener: a key typed in another window must not start the arms.
        self.listener = TerminalKeyListener(self._on_key)
        self.listener.start()
        self._busy = False
        stages = f", 0-{self.num_stages - 1} = stage" if self.num_stages else ""
        print(f"\nKeep this terminal focused.\n  {self.HELP}{stages}\n")

    @property
    def waiting(self):
        """True while the arms wait at the starting pose."""
        return self.mode == "waiting"

    def _on_key(self, name):
        """Listener thread: only leaves a command for the control loop."""
        key = name.lower()
        if len(key) != 1:
            return
        is_stage = key.isdecimal() and int(key) < self.num_stages
        if self._busy and (is_stage or any(key in keys for keys in self.ALLOWED.values())):
            print(f"(busy, '{key}' ignored: press it again)")
            return
        if (key in self.ALLOWED[self.mode] or (is_stage and self.mode != "recording")) and not self._cmd:
            self._cmd = key

    def step(self, raw, held, prompt):
        """Once per control step. held: the last command sent to the followers.
        Returns (what, value):
            ("policy", None)   the policy drives this step
            ("resume", None)   the policy takes over now: reset it first
            ("home", None)     glide the followers home, then call arrived()
            ("start", None)    start the policy over from the starting pose
            ("stage", n)       change the stage prompt
            ("send", action)   send this instead of asking the policy
            ("quit", None)
        """
        cmd, self._busy = self._cmd, True
        self._cmd = None
        try:
            return self._step(cmd, raw, held, prompt)
        finally:
            self._busy = self.mode == "homing"   # until arrived(): a second r on the way must not start the policy

    def _step(self, cmd, raw, held, prompt):
        if cmd == "q":
            return "quit", None
        if cmd and cmd.isdecimal():
            return "stage", int(cmd)
        if self.mode == "waiting":
            if cmd in ("r", "p"):
                self.mode = "policy"
                print("policy starts over")
                return "start", None
            return "send", held
        return self._go_home() if cmd == "r" else ("policy", None)

    def _go_home(self):
        self.mode = "homing"
        return "home", None

    def arrived(self, note=""):
        """The arms are at the starting pose: hold them there until r is pressed."""
        self.mode = "waiting"
        self._cmd, self._busy = None, False
        print(f"waiting at the starting pose{note}. Reset the scene, then press r to start the policy")

    def record(self, raw, sent):
        pass

    def close(self):
        self._busy = True
        if self.listener:
            self.listener.stop()
