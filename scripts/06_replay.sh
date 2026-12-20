#!/usr/bin/env bash
# Plays a recorded episode back on the follower arms. A quick check that the
# data is clean: the robot should repeat exactly what you did.
#
#   ./scripts/06_replay.sh 0     # replay episode 0
source "$(dirname "$0")/_common.sh"

EPISODE="${1:-0}"
run lerobot-replay \
  "${ROBOT_ARGS[@]}" \
  --dataset.repo_id="${DATASET_REPO}" \
  --dataset.episode="${EPISODE}"
