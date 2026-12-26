"""Mirror a training run's train_log.csv from the Hub into Weights & Biases, from a machine
that is logged in to W&B (e.g. this laptop) when the training pod is not.

    python wandb_mirror.py HUB_REPO --steps 4500 [--name subtasks4-delta-4500steps] [--every 300]
    python wandb_mirror.py HUB_REPO --steps 4500 --log-file OUT_DIR/train_log.csv --every 60   # on the pod

With --log-file it reads that local CSV instead of the Hub copy, so it can run on the training pod
next to train_pi05.py --no-wandb: a W&B outage then delays the curves instead of killing training.

Every --every seconds it downloads train_log.csv from HUB_REPO (pushed there during training by
push_checkpoints.py, and at the end by train_pi05.py) and logs the rows it hasn't logged yet.
It stops once the log reaches --steps. Re-running continues the same W&B run.
"""
import argparse
import csv
import time

import wandb
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError

ap = argparse.ArgumentParser()
ap.add_argument("hub_repo")
ap.add_argument("--steps", type=int, required=True)
ap.add_argument("--name", default=None)
ap.add_argument("--project", default="pi05-airpods")
ap.add_argument("--every", type=int, default=300)
ap.add_argument("--log-file", default=None, help="read this local train_log.csv instead of the Hub copy")
args = ap.parse_args()

name = args.name or args.hub_repo.split("/")[-1]
while True:  # W&B can be down for a while; keep trying instead of giving up
    try:
        run = wandb.init(project=args.project, name=name, id=name.replace("/", "-"), resume="allow",
                         config={"hub_repo": args.hub_repo, "steps": args.steps, "mirrored_from": "train_log.csv"},
                         settings=wandb.Settings(init_timeout=180))
        break
    except Exception as e:
        print(time.strftime("%H:%M:%S"), "wandb.init failed, retrying in 60 s:", repr(e)[:200], flush=True)
        time.sleep(60)
last = int(run.summary.get("mirrored_step", 0))
print(f"W&B run {run.url}  (continuing after step {last})", flush=True)

while True:
    try:
        path = args.log_file or hf_hub_download(args.hub_repo, "train_log.csv", force_download=True)
        with open(path) as f:
            rows = [r for r in csv.DictReader(f) if int(r["step"]) > last]
        for r in rows:
            step = int(r["step"])
            m = {"loss/train": float(r["train_loss"]), "lr": float(r["lr"]), "grad_norm": float(r["grad_norm"])}
            if r["val_loss"]:
                m["loss/val"] = float(r["val_loss"])
            wandb.log(m, step=step)
            last = step
        if rows:
            run.summary["mirrored_step"] = last
            print(time.strftime("%H:%M:%S"), f"logged up to step {last}", flush=True)
    except (EntryNotFoundError, FileNotFoundError):
        print(time.strftime("%H:%M:%S"), "no train_log.csv on the Hub yet", flush=True)
    except Exception as e:
        print(time.strftime("%H:%M:%S"), "retrying:", repr(e)[:200], flush=True)
    if last >= args.steps:
        break
    time.sleep(args.every)
wandb.finish()
print("done", flush=True)
