#!/usr/bin/env bash
# shellcheck disable=SC2034  # variables here are used by the scripts that source this file
# Shared setup for every script: loads config.env and builds the argument
# lists LeRobot needs for the two follower arms and the two leader arms.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG="${ROOT}/config.env"

if [[ ! -f "$CONFIG" ]]; then
  echo "Missing config.env. Run:  cp config.env.example config.env  and edit it." >&2
  exit 1
fi
# shellcheck source=/dev/null
source "$CONFIG"

if ! command -v lerobot-teleoperate >/dev/null 2>&1; then
  echo "LeRobot commands not found. Activate your environment and run ./setup.sh first." >&2
  exit 1
fi

DATASET_REPO="${HF_USER}/${DATASET_NAME}"

# The two follower arms, driven as one "bi_so_follower" robot.
# LeRobot adds left_/right_ prefixes to every joint, e.g. left_shoulder_pan.pos
ROBOT_ARGS=(
  --robot.type=bi_so_follower
  --robot.id="${FOLLOWER_ID}"
  --robot.left_arm_config.port="${LEFT_FOLLOWER_PORT}"
  --robot.right_arm_config.port="${RIGHT_FOLLOWER_PORT}"
)

# Same robot plus cameras (used when recording and running policies).
ROBOT_CAM_ARGS=("${ROBOT_ARGS[@]}" --robot.cameras="${CAMERAS}")

# The two leader arms you move by hand, as one "bi_so_leader" teleoperator.
TELEOP_ARGS=(
  --teleop.type=bi_so_leader
  --teleop.id="${LEADER_ID}"
  --teleop.left_arm_config.port="${LEFT_LEADER_PORT}"
  --teleop.right_arm_config.port="${RIGHT_LEADER_PORT}"
)

run() {
  echo "+ $*"
  "$@"
}
