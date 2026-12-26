#!/usr/bin/env bash
# Uploads the locally recorded dataset (DATASET_NAME in config.env) to Hugging Face.
#
#   ./scripts/05c_upload.sh            # public dataset
#   ./scripts/05c_upload.sh --private  # private dataset
source "$(dirname "$0")/_common.sh"

run python "${ROOT}/scripts/upload_dataset.py" "${DATASET_REPO}" "$@"
