"""After a failed run, work out which arm caused it. Read-only: it never moves a motor.

Usage: python scripts/diagnose_arms.py [--log FILE] "left follower" PORT "right leader" PORT ...

For each arm it checks the port exists, that all 6 motors answer, and the supply voltage.
With --log (the failed run's error output) it also reports which arm the error came from.
"""
import argparse
import os
import re

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
LIMITS = {"follower": (9.0, 13.0), "leader": (4.0, 9.0)}  # same coarse check as check_voltage.py


def probe(name: str, port: str) -> str | None:
    """Return a problem description, or None if the arm looks healthy."""
    if not os.path.exists(port):
        return f"port not found ({port}): USB unplugged, or the arm's board has no power"
    motors = {j: Motor(i, "sts3215", MotorNormMode.RANGE_0_100) for i, j in enumerate(JOINTS, 1)}
    bus = FeetechMotorsBus(port=port, motors=motors)
    try:
        bus.connect(handshake=False)
    except Exception as e:
        return f"port exists but could not be opened: {str(e).strip().splitlines()[0]}"
    try:
        silent = [f"{j} (ID {motors[j].id})" for j in JOINTS if bus.ping(j, num_retry=2) is None]
        if len(silent) == len(JOINTS):
            return "no motor answers: arm power is off or the supply is unplugged"
        if silent:
            return f"motor(s) not answering: {', '.join(silent)}: check the cable into that motor"
        low, high = LIMITS[name.split()[-1]]
        volts = bus.read("Present_Voltage", JOINTS[0], normalize=False, num_retry=2) / 10
        if not low <= volts <= high:
            return f"supply voltage {volts:.1f} V, expected {low}-{high} V: wrong power supply?"
    except Exception as e:
        return f"error while reading motors: {str(e).strip().splitlines()[0]}"
    finally:
        bus.disconnect(disable_torque=False)
    return None


def arm_from_log(log: str, arms: dict[str, str]) -> tuple[str | None, str | None]:
    """Guess the failing arm from the traceback, and return the last error line."""
    lines = [ln for ln in log.splitlines() if ln.strip()]
    idx = next((i for i in range(len(lines) - 1, -1, -1) if re.match(r"^\w*(Error|Exception)\b", lines[i])), None)
    error = None if idx is None else lines[idx].strip()
    if error and error.endswith(":") and idx + 1 < len(lines):  # message starts on the next line
        error += " " + lines[idx + 1].strip()
    for name, port in arms.items():  # an error that names the port
        if port in log:
            return name, error
    # Otherwise the traceback says it: the last `self.left_arm` / `self.right_arm` call gives
    # the side, and the so_follower.py / so_leader.py frame after it gives the kind of arm.
    side, role = None, None
    for i, ln in enumerate(lines):
        s = re.search(r"self\.(left|right)_arm\b", ln)
        if s and not ln.lstrip().startswith("File "):
            side = s.group(1)
            later = "\n".join(lines[i + 1:])
            m = re.search(r"so_(follower|leader)\.py", later)
            role = m.group(1) if m else None
    if side and role is None:  # the bimanual wrapper's own file name gives the kind of arm
        m = re.search(r"bi_so_(follower|leader)\.py", log)
        role = m.group(1) if m else None
    return (f"{side} {role}" if side and role else None), error


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log")
    ap.add_argument("pairs", nargs="+")
    args = ap.parse_args()
    arms = dict(zip(args.pairs[::2], args.pairs[1::2]))

    print("\nChecking each arm...")
    problems = {}
    for name, port in arms.items():
        problems[name] = probe(name, port)
        print(f"  {name:15s} {'ok' if problems[name] is None else 'PROBLEM: ' + problems[name]}")

    from_log, error = (None, None)
    if args.log and os.path.exists(args.log):
        from_log, error = arm_from_log(open(args.log, errors="replace").read(), arms)

    bad = [n for n, p in problems.items() if p]
    print()
    if bad:
        for n in bad:
            print(f">>> FAILED ARM: {n.upper()}: {problems[n]}")
    elif from_log:
        print(f">>> FAILED ARM: {from_log.upper()} (from the error; it answers now, so likely a loose cable,")
        print("    a brief power drop, or a motor that overheated or stalled)")
    elif args.log:
        print(">>> All arms answer now, and the error doesn't say which arm failed.")
    else:
        print(">>> All arms OK.")
    if error:
        print(f"    Error was: {error}")


if __name__ == "__main__":
    main()
