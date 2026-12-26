#!/usr/bin/env bash
# Move the leader arms by hand and the followers copy them. Nothing is recorded.
# Use it to check calibration and practise the task before recording.
# If it fails, it checks each arm and prints which one caused it.
#
#   ./scripts/03_teleop.sh          # arms only
#   ./scripts/03_teleop.sh --cams   # arms plus cameras, shown in Rerun
source "$(dirname "$0")/_common.sh"

# Fails closed if any arm is on the wrong supply. Needs the arms powered, so it
# cannot protect against plugging a leader into 12V in the first place.
python "${ROOT}/scripts/check_voltage.py" "${ALL_ARMS[@]}"

if [[ "${1:-}" == "--cams" ]]; then
  run_with_arm_check "${ALL_ARMS[@]}" -- \
    lerobot-teleoperate "${ROBOT_CAM_ARGS[@]}" "${TELEOP_ARGS[@]}" --display_data=true
else
  run_with_arm_check "${ALL_ARMS[@]}" -- lerobot-teleoperate "${ROBOT_ARGS[@]}" "${TELEOP_ARGS[@]}"
fi
