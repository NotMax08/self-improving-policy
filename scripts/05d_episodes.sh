#!/usr/bin/env bash
# Opens a page in your browser to watch the recorded episodes and delete any of them.
# Changes the local dataset only; run 05c_upload.sh afterwards to update Hugging Face.
#
#   ./scripts/05d_episodes.sh
source "$(dirname "$0")/_common.sh"

run python "${ROOT}/scripts/manage_episodes.py" "${DATASET_REPO}" "$@"
