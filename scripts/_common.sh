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
  --robot.left_arm_config.position_p_coefficient="${FOLLOWER_P_COEFFICIENT:-16}"
  --robot.right_arm_config.position_p_coefficient="${FOLLOWER_P_COEFFICIENT:-16}"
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

# The four arms by name, for check_voltage.py and diagnose_arms.py.
ALL_ARMS=(
  "left follower" "${LEFT_FOLLOWER_PORT}"
  "right follower" "${RIGHT_FOLLOWER_PORT}"
  "left leader" "${LEFT_LEADER_PORT}"
  "right leader" "${RIGHT_LEADER_PORT}"
)

# Like run, but if the command fails it checks each arm and prints which one failed.
#   run_with_arm_check "left follower" PORT ... -- command args...
run_with_arm_check() {
  local arms=()
  while [[ "$1" != "--" ]]; do arms+=("$1"); shift; done
  shift
  local log status
  log="$(mktemp)"
  echo "+ $*"
  # Copy the error output to a log; normal output still goes straight to the terminal.
  # tee ignores Ctrl+C so the command can still shut down cleanly.
  set +e
  { "$@" 2>&1 1>&3 3>&- | (trap '' INT; tee "$log" >&2); } 3>&1
  status=${PIPESTATUS[0]}
  set -e
  if (( status != 0 && status != 130 )) && ! grep -q KeyboardInterrupt "$log"; then
    echo "Failed (exit code $status)." >&2
    python "${ROOT}/scripts/diagnose_arms.py" --log "$log" "${arms[@]}" || true
  fi
  rm -f "$log"
  return "$status"
}
