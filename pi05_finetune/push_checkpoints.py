"""Upload checkpoints to the Hub while train_pi05.py is still running, so a crash or a pod
restart loses nothing that was already saved.

    python push_checkpoints.py OUT_DIR HUB_REPO [--every 60]

Every --every seconds it looks in OUT_DIR (train_pi05.py --out-dir) and uploads:
  step_XXXXXX/  -> branch step-N   (once, when its train_info.json exists: it is written last)
  best/         -> branch best     (again whenever its train_info.json changes)
  train_log.csv -> main            (every 15 minutes; small)
Stops by itself once --stop-file (the training log) shows the final upload, or with Ctrl+C.
"""
import argparse
import json
import os
import time

from huggingface_hub import HfApi

ap = argparse.ArgumentParser()
ap.add_argument("out_dir")
ap.add_argument("hub_repo")
ap.add_argument("--every", type=int, default=60)
ap.add_argument("--stop-file", help="stop after a pass once this file contains 'uploaded best checkpoint' or 'upload failed'")
args = ap.parse_args()

api = HfApi()
api.create_repo(args.hub_repo, private=True, exist_ok=True)
done_steps = set()
best_step = None
last_log = 0.0


def info(path):
    try:
        with open(os.path.join(path, "train_info.json")) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def push(path, branch, message):
    api.create_branch(args.hub_repo, branch=branch, exist_ok=True)
    api.upload_folder(repo_id=args.hub_repo, folder_path=path, revision=branch, commit_message=message)
    print(time.strftime("%H:%M:%S"), f"uploaded {path} -> {args.hub_repo}@{branch}", flush=True)


def push_log():
    """Small and independent of the weights: a failed checkpoint upload must not freeze the curves."""
    global last_log
    log = os.path.join(args.out_dir, "train_log.csv")
    if os.path.exists(log) and time.time() - last_log > 900:
        last_log = time.time()
        api.upload_file(path_or_fileobj=log, path_in_repo="train_log.csv", repo_id=args.hub_repo,
                        commit_message="training log (during training)")


while True:
    try:
        push_log()
    except Exception as e:
        print(time.strftime("%H:%M:%S"), "log upload failed:", repr(e)[:300], flush=True)
    try:
        if os.path.isdir(args.out_dir):
            for d in sorted(os.listdir(args.out_dir)):
                path = os.path.join(args.out_dir, d)
                if d.startswith("step_") and d not in done_steps and info(path):
                    push(path, f"step-{int(d[5:])}", f"{d} (pushed during training)")
                    done_steps.add(d)
            best = os.path.join(args.out_dir, "best")
            i = info(best)
            if i and i["step"] != best_step:
                push(best, "best", f"best so far: step {i['step']}, val loss {i.get('val_loss')}")
                if (info(best) or {}).get("step") == i["step"]:   # not overwritten mid-upload
                    best_step = i["step"]
    except Exception as e:   # a checkpoint being rewritten or a network hiccup: try again next pass
        print(time.strftime("%H:%M:%S"), "retrying next pass:", repr(e)[:300], flush=True)
    if args.stop_file and os.path.exists(args.stop_file):
        with open(args.stop_file, errors="ignore") as f:
            tail = f.read()[-5000:]
        if "uploaded best checkpoint" in tail or "upload failed" in tail:
            print("training finished its own upload; stopping", flush=True)
            break
    time.sleep(args.every)
