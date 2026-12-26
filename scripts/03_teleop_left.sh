#!/usr/bin/env bash
# Teleoperates the left pair only, after a coarse 5V-vs-12V supply check.
# If it fails, it checks both left arms and prints which one caused it.
source "$(dirname "$0")/_common.sh"

LEFT_ARMS=("left follower" "$LEFT_FOLLOWER_PORT" "left leader" "$LEFT_LEADER_PORT")

python "${ROOT}/scripts/check_voltage.py" "${LEFT_ARMS[@]}"

run_with_arm_check "${LEFT_ARMS[@]}" -- lerobot-teleoperate \
  --robot.type=so101_follower --robot.id="${FOLLOWER_ID}_left" --robot.port="$LEFT_FOLLOWER_PORT" --robot.position_p_coefficient="${FOLLOWER_P_COEFFICIENT:-16}" \
  --teleop.type=so101_leader --teleop.id="${LEADER_ID}_left" --teleop.port="$LEFT_LEADER_PORT"
