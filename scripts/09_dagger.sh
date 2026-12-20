#!/usr/bin/env bash
# Human-in-the-loop improvement (DAgger). The policy runs, you step in when it
# is about to fail, and your corrections are recorded as new training data.
#
# Keys:
#   Space  pause the policy (the leader arms move to match the robot)
#   Tab    start / stop a correction while paused. Corrections are recorded
#   Space  hand control back to the policy
#   Esc    stop the session
#
#   ./scripts/09_dagger.sh outputs/train/act_bimanual_cable_v1/checkpoints/last/pretrained_model
#
# Then retrain on both datasets, for example with act:
#   ./scripts/07_train.sh act --dataset.repo_id='["you/bimanual_cable_v1","you/bimanual_cable_v1_dagger1"]'
source "$(dirname "$0")/_common.sh"

POLICY_PATH="${1:?Usage: $0 <policy path or hub id> [round number]}"
ROUND="${2:-1}"

run lerobot-rollout \
  --strategy.type=dagger \
  --strategy.num_episodes=20 \
  --policy.path="${POLICY_PATH}" \
  "${ROBOT_CAM_ARGS[@]}" \
  "${TELEOP_ARGS[@]}" \
  --dataset.repo_id="${DATASET_REPO}_dagger${ROUND}" \
  --dataset.single_task="${TASK}" \
  --dataset.fps=30 \
  --display_data=true
