#!/usr/bin/env bash
# Move the leader arms by hand and the followers copy them. Nothing is recorded.
# Use it to check calibration and practise the task before recording.
#
#   ./scripts/03_teleop.sh          # arms only
#   ./scripts/03_teleop.sh --cams   # arms plus cameras, shown in Rerun
source "$(dirname "$0")/_common.sh"

if [[ "${1:-}" == "--cams" ]]; then
  run lerobot-teleoperate "${ROBOT_CAM_ARGS[@]}" "${TELEOP_ARGS[@]}" --display_data=true
else
  run lerobot-teleoperate "${ROBOT_ARGS[@]}" "${TELEOP_ARGS[@]}"
fi
