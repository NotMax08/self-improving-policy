#!/usr/bin/env bash
# Records teleoperated demos with single keys. Saves locally; upload with 05c_upload.sh.
#
# Keys (the arms stay teleoperated the whole time):
#   b   start recording
#   n   stop recording
#   m   delete the latest episode
#   q   quit
#
#   ./scripts/05b_record_keys.sh                     # adds to the dataset if it already exists
#   ./scripts/05b_record_keys.sh --display_data=true # also show cameras in Rerun
#
# Episodes stop on their own after EPISODE_TIME_S (config.env) if you don't press n.
source "$(dirname "$0")/_common.sh"

# Fails closed if any arm is on the wrong supply. Needs the arms powered, so it
# cannot protect against plugging a leader into 12V in the first place.
python "${ROOT}/scripts/check_voltage.py" "${ALL_ARMS[@]}"

if [[ -n "${RIGHT_WRIST_EXPOSURE:-}" ]]; then
  python "${ROOT}/scripts/set_exposure.py" "${RIGHT_WRIST_EXPOSURE}"
fi

run_with_arm_check "${ALL_ARMS[@]}" -- python "${ROOT}/scripts/record_keys.py" \
  "${ROBOT_CAM_ARGS[@]}" \
  "${TELEOP_ARGS[@]}" \
  --dataset.repo_id="${DATASET_REPO}" \
  --dataset.single_task="${TASK}" \
  --dataset.episode_time_s="${EPISODE_TIME_S}" \
  --dataset.streaming_encoding=true \
  "$@"
