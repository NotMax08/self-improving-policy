#!/usr/bin/env bash
# Turns the follower motors off so the arms go limp. Hold or support the arms first: they drop.
# Use it after infer_pi05.py, which leaves the arms holding their pose when it stops.
#
#   ./scripts/release_arms.sh
source "$(dirname "$0")/_common.sh"

python -W ignore - "${LEFT_FOLLOWER_PORT}" "${RIGHT_FOLLOWER_PORT}" <<'EOF'
import sys
from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
for side, port in zip(["left", "right"], sys.argv[1:]):
    bus = FeetechMotorsBus(port=port, motors={j: Motor(i, "sts3215", MotorNormMode.RANGE_0_100) for i, j in enumerate(JOINTS, 1)})
    try:
        bus.connect(handshake=False)
        bus.disable_torque()
        still_on = [j for j in JOINTS if bus.read("Torque_Enable", j, normalize=False)]
        print(f"{side} follower: " + ("motors off" if not still_on else f"STILL ON: {still_on}"))
    except Exception as e:
        print(f"{side} follower: could not release ({str(e).splitlines()[0]}). Switch off its 12 V supply instead.")
    finally:
        if bus.is_connected:
            bus.disconnect(disable_torque=False)
EOF
