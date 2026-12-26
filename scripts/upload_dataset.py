"""Upload a locally recorded LeRobot dataset to the Hugging Face Hub.

Usage: python scripts/upload_dataset.py REPO_ID [--private] [--root PATH]

Run it through scripts/05c_upload.sh, which takes REPO_ID from config.env.
Re-running it after recording more episodes uploads the new ones too.
"""

import argparse
import sys
from pathlib import Path

from huggingface_hub import whoami

from lerobot.datasets import LeRobotDataset
from lerobot.utils.constants import HF_LEROBOT_HOME

ap = argparse.ArgumentParser()
ap.add_argument("repo_id")
ap.add_argument("--private", action="store_true", help="make the Hub dataset private")
ap.add_argument("--root", help="local dataset folder (default: $HF_LEROBOT_HOME/REPO_ID)")
args = ap.parse_args()

root = Path(args.root) if args.root else HF_LEROBOT_HOME / args.repo_id
if not (root / "meta" / "info.json").exists():
    sys.exit(f"No dataset found at {root}. Record some episodes first with ./scripts/05b_record_keys.sh")

try:
    user = whoami()["name"]
except Exception:
    sys.exit("Not logged in to Hugging Face. Run:  hf auth login")
owner = args.repo_id.split("/")[0]
if owner != user:
    print(f"Note: logged in as '{user}' but uploading to '{owner}/...'. That only works if you can write there.")

dataset = LeRobotDataset(args.repo_id, root=root)
print(f"Uploading {dataset.num_episodes} episodes ({dataset.num_frames} frames) from {root}")
print(f"  to https://huggingface.co/datasets/{args.repo_id}")
dataset.push_to_hub(private=args.private)
print("Done. Train on it with:  ./scripts/07_train.sh act")
