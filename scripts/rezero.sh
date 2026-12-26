#!/usr/bin/env bash
# Re-zeroes (recalibrates from scratch) ONE arm. The old calibration file is backed up
# next to the new one, and restored if you cancel or the calibration fails.
#
#   ./scripts/rezero.sh follower left
#   ./scripts/rezero.sh leader right
#
# Before starting, move every joint to roughly the middle of its range.
source "$(dirname "$0")/_common.sh"

role="${1:-}"; side="${2:-}"
[[ "$role" == follower || "$role" == leader ]] && [[ "$side" == left || "$side" == right ]] \
  || { echo "Usage: $0 follower|leader left|right" >&2; exit 1; }

home="${HF_LEROBOT_HOME:-$HOME/.cache/huggingface/lerobot}/calibration"
if [[ "$role" == follower ]]; then
  file="$home/robots/so_follower/${FOLLOWER_ID}_${side}.json"
else
  file="$home/teleoperators/so_leader/${LEADER_ID}_${side}.json"
fi

backup=""
if [[ -f "$file" ]]; then
  backup="${file}.bak.$(date +%Y%m%d-%H%M%S)"
  read -r -p "Replace calibration $(basename "$file")? Old one is kept as a backup. [y/N] " ok
  [[ "$ok" == [yY] ]] || { echo "Cancelled."; exit 0; }
  mv "$file" "$backup"
fi

# 02_calibrate_one.sh checks the port and supply voltage, then calibrates.
if "$(dirname "$0")/02_calibrate_one.sh" "$role" "$side" && [[ -f "$file" ]]; then
  echo "Done. New calibration saved to $file"
else
  echo "Calibration did not finish." >&2
  [[ -n "$backup" ]] && mv "$backup" "$file" && echo "Restored the old calibration." >&2
  exit 1
fi
