"""Abort if an arm is on the wrong supply class (12V follower vs 5-7.4V leader). Read-only.

Usage: python scripts/check_voltage.py follower PORT [leader PORT ...]
   or: python scripts/check_voltage.py "left follower" PORT ...   (names the arm in messages)

This only works once the motors are powered, so it cannot prevent damage done at plug-in.
"""
import sys

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

LIMITS = {"follower": (9.0, 13.0), "leader": (4.0, 9.0)}  # volts: coarse 12V-class vs 5V/7.4V-class check


def check(role: str, port: str) -> bool:
    low, high = LIMITS[role.split()[-1]]  # "left follower" -> follower
    motors = {str(i): Motor(i, "sts3215", MotorNormMode.RANGE_0_100) for i in range(1, 7)}
    bus = FeetechMotorsBus(port=port, motors=motors)
    ok = True
    try:
        bus.connect(handshake=False)
        for name in motors:
            volts = bus.read("Present_Voltage", name, normalize=False, num_retry=2) / 10
            good = low <= volts <= high
            ok &= good
            print(f"{role} motor {name}: {volts:.1f} V {'ok' if good else f'OUT OF RANGE ({low}-{high} V)'}")
    except Exception as e:  # any failed reading counts as unsafe
        print(f"{role} on {port}: could not read voltage: {e}")
        ok = False
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)
    return ok


args = sys.argv[1:]
if not args or len(args) % 2:
    sys.exit(__doc__)
arms = list(zip(args[::2], args[1::2]))
failed = [role for (role, port) in arms if not check(role, port)]
if failed:
    sys.exit(f"Voltage check FAILED on: {', '.join(failed)}. Unplug that arm's power and check which supply is connected.")
