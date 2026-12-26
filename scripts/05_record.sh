#!/usr/bin/env bash
# Records teleoperated demos into a LeRobot dataset.
#
# Keys while recording:
#   Right arrow or n  save this episode, start the next
#   Left arrow or r   throw away this episode and redo it
#   Esc or q          stop, encode videos and upload
#
#   ./scripts/05_record.sh            # new dataset
#   ./scripts/05_record.sh --resume   # add more episodes to the same dataset
source "$(dirname "$0")/_common.sh"

EXTRA=()
if [[ "${1:-}" == "--resume" ]]; then
  EXTRA+=(--resume=true)
fi

if [[ -n "${RIGHT_WRIST_EXPOSURE:-}" ]]; then
  python "${ROOT}/scripts/set_exposure.py" "${RIGHT_WRIST_EXPOSURE}"
fi

run lerobot-record \
  "${ROBOT_CAM_ARGS[@]}" \
  "${TELEOP_ARGS[@]}" \
  --dataset.repo_id="${DATASET_REPO}" \
  --dataset.no_stamp=true \
  --dataset.single_task="${TASK}" \
  --dataset.num_episodes="${NUM_EPISODES}" \
  --dataset.episode_time_s="${EPISODE_TIME_S}" \
  --dataset.reset_time_s="${RESET_TIME_S}" \
  --dataset.streaming_encoding=true \
  --display_data=true \
  ${EXTRA[@]+"${EXTRA[@]}"}
