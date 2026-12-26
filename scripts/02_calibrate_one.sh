#!/usr/bin/env bash
# Calibrates ONE arm, after a coarse 5V-vs-12V supply check. Use it while only some arms are connected.
#
#   ./scripts/02_calibrate_one.sh follower left
#   ./scripts/02_calibrate_one.sh leader right
#
# Saves the same calibration file the bimanual scripts use (e.g. bi_follower_right.json).
source "$(dirname "$0")/_common.sh"

role="${1:-}"; side="${2:-}"
[[ "$side" == left || "$side" == right ]] || { echo "Usage: $0 follower|leader left|right" >&2; exit 1; }
port_var="${side^^}_${role^^}_PORT"
port="${!port_var:-}"
[[ -n "$port" ]] || { echo "$port_var is empty in config.env" >&2; exit 1; }
[[ -e "$port" ]] || { echo "$port_var=$port is not plugged in" >&2; exit 1; }

python "${ROOT}/scripts/check_voltage.py" "$role" "$port"


case "$role" in
  follower) run lerobot-calibrate --robot.type=so101_follower --robot.id="${FOLLOWER_ID}_${side}" --robot.port="$port" ;;
  leader)   run lerobot-calibrate --teleop.type=so101_leader --teleop.id="${LEADER_ID}_${side}" --teleop.port="$port" ;;
  *) echo "Usage: $0 follower|leader left|right" >&2; exit 1 ;;
esac
