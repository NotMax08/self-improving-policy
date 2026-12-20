#!/usr/bin/env bash
# Installs LeRobot into your ACTIVE Python environment (Python 3.12+).
#
#   conda create -y -n lerobot python=3.12
#   conda activate lerobot
#   conda install -y ffmpeg -c conda-forge
#   ./setup.sh            # robot tools only (teleop, record, ACT training)
#   ./setup.sh --vla      # also installs SmolVLA and pi0 / pi0.5 support
set -euo pipefail

# Pinned so this repo keeps working when LeRobot changes. Bump it on purpose.
LEROBOT_COMMIT="7b8becc3678ce997f3ed942d2f46db538642b266"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LEROBOT_DIR="${ROOT}/third_party/lerobot"

EXTRAS="core_scripts,feetech"
if [[ "${1:-}" == "--vla" ]]; then
  EXTRAS="${EXTRAS},smolvla,pi"
fi

python - <<'EOF'
import sys
if sys.version_info < (3, 12):
    sys.exit(f"Python 3.12+ required, found {sys.version.split()[0]}. Activate the right environment.")
EOF

if [[ ! -d "$LEROBOT_DIR/.git" ]]; then
  mkdir -p "${ROOT}/third_party"
  git clone https://github.com/huggingface/lerobot.git "$LEROBOT_DIR"
fi
git -C "$LEROBOT_DIR" fetch --quiet origin "$LEROBOT_COMMIT" || git -C "$LEROBOT_DIR" fetch --quiet origin
git -C "$LEROBOT_DIR" checkout --quiet "$LEROBOT_COMMIT"

pip install -e "${LEROBOT_DIR}[${EXTRAS}]"

if [[ ! -f "${ROOT}/config.env" ]]; then
  cp "${ROOT}/config.env.example" "${ROOT}/config.env"
  echo "Created config.env. Edit it with your ports, cameras and HF username."
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "Warning: ffmpeg not found. Install it with: conda install -y ffmpeg -c conda-forge"
fi

echo
echo "Done. Next:  hf auth login   then   ./scripts/00_find_ports.sh"
