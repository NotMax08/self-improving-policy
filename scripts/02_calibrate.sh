#!/usr/bin/env bash
# Calibrates both arms of a pair, left then right. Do it once per pair:
#
#   ./scripts/02_calibrate.sh follower
#   ./scripts/02_calibrate.sh leader
#
# Before starting, move every joint to roughly the middle of its range.
# When asked, move each joint slowly through its FULL range, then press Enter.
# Files are saved under ~/.cache/huggingface/lerobot/calibration/
source "$(dirname "$0")/_common.sh"

case "${1:-}" in
  follower) run lerobot-calibrate "${ROBOT_ARGS[@]}" ;;
  leader)   run lerobot-calibrate "${TELEOP_ARGS[@]}" ;;
  *) echo "Usage: $0 follower|leader" >&2; exit 1 ;;
esac
