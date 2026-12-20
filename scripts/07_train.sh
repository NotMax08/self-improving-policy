#!/usr/bin/env bash
# Trains a policy on your dataset.
#
#   ./scripts/07_train.sh act       # small, fast, trains from scratch. Start here.
#   ./scripts/07_train.sh smolvla   # fine-tunes a 450M VLA. Needs ./setup.sh --vla
#   ./scripts/07_train.sh pi05      # fine-tunes pi0.5 (3B). Needs ./setup.sh --vla and ~24-40 GB VRAM
#
# Rough VRAM: act ~2-6 GB, smolvla ~10-16 GB, pi05 ~24-40 GB.
# No GPU? Add  --job.target=a10g-small  at the end to train on Hugging Face Jobs.
source "$(dirname "$0")/_common.sh"

POLICY="${1:-act}"
shift || true
OUT="outputs/train/${POLICY}_${DATASET_NAME}"

COMMON=(
  --dataset.repo_id="${DATASET_REPO}"
  --output_dir="${OUT}"
  --job_name="${POLICY}_${DATASET_NAME}"
  --policy.device="${DEVICE}"
  --policy.repo_id="${HF_USER}/${POLICY}_${DATASET_NAME}"
  --steps="${STEPS}"
)

case "$POLICY" in
  act)
    run lerobot-train "${COMMON[@]}" --policy.type=act --batch_size=8 "$@"
    ;;
  smolvla)
    # smolvla_base expects cameras named camera1..3, so map ours onto them.
    run lerobot-train "${COMMON[@]}" \
      --policy.path=lerobot/smolvla_base \
      --rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.left_wrist": "observation.images.camera2", "observation.images.right_wrist": "observation.images.camera3"}' \
      --batch_size=16 "$@"
    ;;
  pi05)
    # pi0.5 uses a gated tokenizer: accept the license at
    # https://huggingface.co/google/paligemma-3b-pt-224 first.
    run lerobot-train "${COMMON[@]}" \
      --policy.type=pi05 \
      --policy.pretrained_path=lerobot/pi05_base \
      --policy.dtype=bfloat16 \
      --policy.gradient_checkpointing=true \
      --batch_size=4 "$@"
    ;;
  *) echo "Usage: $0 act|smolvla|pi05 [extra lerobot-train flags]" >&2; exit 1 ;;
esac

echo
echo "Checkpoints are in ${OUT}/checkpoints/. Run it with: ./scripts/08_rollout.sh ${OUT}/checkpoints/last/pretrained_model"
