#!/usr/bin/env bash
# DAgger: the policy drives, you take over with the leader arms when it goes wrong, and your
# correction is recorded as a training episode (saved locally, in ${DATASET_NAME}_dagger).
#
#   b        stop the policy; the leaders move to match. Take hold, press b again: drive + record
#   n        stop recording         m   delete the latest one
#   p        back to the policy     r   back to the starting pose and wait; r again starts the policy over
#   0-3      change the stage       q   quit
#
#   ./scripts/09b_dagger_pi05.sh                             # "pick up the case"
#   ./scripts/09b_dagger_pi05.sh --start-stage 1             # another stage
#   ./scripts/09b_dagger_pi05.sh --model REPO --revision main
#   ./scripts/09b_dagger_pi05.sh --rtc                       # plan in the background, no stop for each plan
source "$(dirname "$0")/_common.sh"

run python "${ROOT}/pi05_finetune/infer_pi05.py" robot --dagger \
  --model "${HF_USER}/pi05_airpods_v2_delta" --revision best \
  --planner off --start-stage 0 --replan-every 30 "$@"
