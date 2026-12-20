#!/usr/bin/env bash
# Runs a trained policy on the robot. Keep a hand near the power switch.
#
#   ./scripts/08_rollout.sh outputs/train/act_bimanual_cable_v1/checkpoints/last/pretrained_model
#   ./scripts/08_rollout.sh yourname/act_bimanual_cable_v1      # or a Hub repo id
#
# For smolvla, add the same --rename_map you used in training as extra flags.
source "$(dirname "$0")/_common.sh"

POLICY_PATH="${1:?Usage: $0 <policy path or hub id> [duration_s] [extra flags]}"
DURATION="${2:-60}"
shift; shift || true

run lerobot-rollout \
  --strategy.type=base \
  --policy.path="${POLICY_PATH}" \
  "${ROBOT_CAM_ARGS[@]}" \
  --task="${TASK}" \
  --duration="${DURATION}" \
  --display_data=true \
  "$@"
