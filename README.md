# Self-improving VLA

A project to recreate the core idea of Physical Intelligence's [π\*0.6](https://www.pi.website/blog/pistar06) on low-cost hardware: a VLA that gets better from its own attempts and from human corrections, not just from demos.

Hardware: **2 leader + 2 follower SO-101 arms**, built on [LeRobot](https://github.com/huggingface/lerobot).

**Follow along:** [the journey so far](journey/README.md), with pictures of what worked and what didn't.

## Roadmap

| Stage | Goal | Status |
|---|---|---|
| 0. Hardware | Bimanual teleop, recording, replay | Scripts ready (`00`-`06`) |
| 1. Baseline | Train ACT, then fine-tune SmolVLA or π0.5 on demos | Script ready (`07`, `08`) |
| 2. Human corrections | DAgger: step in when the policy fails, retrain on corrections | Script ready (`09`) |
| 3. Rewards | Label each episode success or failure, with a camera-based success detector | To build |
| 4. Value function | Learn how close each moment is to success | To build |
| 5. Advantage conditioning | Tag actions as better or worse than expected, train the policy to produce the "better" kind (RECAP) | To build |
| 6. Loop | Run, label, retrain, repeat, and track success rate each round | To build |

Stages 3 to 5 are the π\*0.6 part. Stages 0 to 2 are what you need before they're possible.

## Getting started

Scripts on top of LeRobot for **2 leader arms + 2 follower arms**.
You set your ports, cameras and task once in `config.env`, then run numbered scripts in order.

LeRobot is pinned to commit `7b8becc` (v0.7.2, 19 Dec 2026) so the scripts don't break when LeRobot changes.

## Quick start

```bash
# 1. Python environment (Python 3.12+)
conda create -y -n lerobot python=3.12
conda activate lerobot
conda install -y ffmpeg -c conda-forge

# 2. Install LeRobot (add --vla later for SmolVLA / pi0.5)
./setup.sh
hf auth login                       # needed to upload datasets and models

# 3. Hardware setup, once
./scripts/00_find_ports.sh          # run once per arm, put ports in config.env
./scripts/01_setup_motors.sh follower   # ONLY for brand-new, never-configured arms
./scripts/01_setup_motors.sh leader
./scripts/02_calibrate.sh follower
./scripts/02_calibrate.sh leader
./scripts/04_find_cameras.sh        # put camera indices in config.env

# 4. Check it works
./scripts/03_teleop.sh              # move the leaders, followers copy
./scripts/03_teleop.sh --cams       # same, with camera views in Rerun

# 5. Collect, train, run
./scripts/05_record.sh              # record demos
#   or, to control it by key: b record, n stop, m delete latest, q quit
./scripts/05b_record_keys.sh        # record locally with single keys
./scripts/05d_episodes.sh           # watch episodes in the browser, delete bad ones
./scripts/05c_upload.sh             # then upload to Hugging Face for training
./scripts/06_replay.sh 0            # sanity check: replay episode 0
./scripts/07_train.sh act           # train
./scripts/08_rollout.sh outputs/train/act_<dataset>/checkpoints/last/pretrained_model

# 6. Improve with your corrections
./scripts/09_dagger.sh outputs/train/act_<dataset>/checkpoints/last/pretrained_model
```

## What each script does

| Script | LeRobot command | What it's for |
|---|---|---|
| `00_find_ports.sh` | `lerobot-find-port` | Which USB port is which arm |
| `01_setup_motors.sh` | `lerobot-setup-motors` | Give motor IDs to brand-new arms |
| `02_calibrate.sh` | `lerobot-calibrate` | Teach LeRobot each joint's range |
| `03_teleop.sh` | `lerobot-teleoperate` | Live leader to follower control, no recording |
| `04_find_cameras.sh` | `lerobot-find-cameras` | Which index is which camera |
| `05_record.sh` | `lerobot-record` | Record demos into a dataset |
| `05b_record_keys.sh` | `record_keys.py` (uses LeRobot's record loop) | Record with b / n / m / q keys, saved locally, no upload |
| `05d_episodes.sh` | `manage_episodes.py` (`lerobot-edit-dataset`) | Browser page to watch episodes and delete any of them |
| `05c_upload.sh` | `upload_dataset.py` (`push_to_hub`) | Upload the local dataset to the Hub |
| `06_replay.sh` | `lerobot-replay` | Play a recorded episode back on the robot |
| `07_train.sh` | `lerobot-train` | Train ACT, SmolVLA or pi0.5 |
| `08_rollout.sh` | `lerobot-rollout --strategy.type=base` | Run a trained policy |
| `09_dagger.sh` | `lerobot-rollout --strategy.type=dagger` | Policy runs, you correct it, corrections are recorded |
| `09b_dagger_pi05.sh` | `infer_pi05.py robot --dagger` | Run pi0.5, take over with the leaders (`b`), and record corrections |

Each script prints the full LeRobot command before running it (lines starting with `+`), so you can see and copy what it does.

## How it works

### The pieces

- **Follower arms** are the robot. LeRobot drives both as one robot of type `bi_so_follower`.
- **Leader arms** are the controller you move by hand. Both together are one teleoperator of type `bi_so_leader`.
- Every joint gets a `left_` or `right_` prefix, so one action is a single list of 12 numbers, for example `left_shoulder_pan.pos ... right_gripper.pos`.

### The control loop

About 30 times per second:

1. Read the leader joint angles.
2. Send them as targets to the follower arms.
3. Read follower joint angles and camera frames.
4. When recording, save that frame as one step of the dataset.

During a rollout, step 1 is replaced by the policy: it sees camera frames and joint angles, and outputs the next joint targets.

### Calibration

Every motor reports a raw number from 0 to 4095. Calibration records each joint's range and middle, so leader and follower agree on what "elbow at 90°" means. Files are saved as `<id>_left.json` and `<id>_right.json` under `~/.cache/huggingface/lerobot/calibration/`. Keep the same IDs in `config.env`, or LeRobot will ask you to calibrate again.

### The dataset

A LeRobot dataset stores each episode as:
- `observation.state`: follower joint angles (12 numbers)
- `observation.images.top`, `.left_wrist`, `.right_wrist`: camera videos
- `action`: the leader joint targets you sent (12 numbers)
- `task`: your task text, used by VLAs like SmolVLA and pi0.5

It's saved locally in `~/.cache/huggingface/lerobot/<HF_USER>/<DATASET_NAME>` and uploaded to the Hugging Face Hub at the end.

### Training choices

| Policy | Size | VRAM | Notes |
|---|---|---|---|
| `act` | Small | ~2-6 GB | Trains from scratch, fast. Start here to check your data |
| `smolvla` | 450M | ~10-16 GB | Small VLA, uses the task text |
| `pi05` | ~3B | ~24-40 GB | Accept the PaliGemma license on Hugging Face first |

For SmolVLA and pi0.5, run `./setup.sh --vla` first. No GPU: add `--job.target=a10g-small` to the train command to run it on Hugging Face Jobs.

### Improving the policy (DAgger)

`09_dagger.sh` runs your policy while you watch. Press `Space` to pause when it's about to fail. The leader arms move to match the robot, so there's no jump. Press `Tab` to take over and fix it, then `Tab` and `Space` to hand control back. Only your corrections are recorded, into a new dataset ending in `_dagger1`, `_dagger2` and so on. Retrain on the original plus the correction datasets, and repeat.

## Tips

- **Ports swap.** On Linux, use `/dev/serial/by-id/...` paths in `config.env`. `/dev/ttyACM0` can point to a different arm after a reboot.
- **Keep camera names fixed.** A policy trained with `top`, `left_wrist` and `right_wrist` needs those exact names at rollout.
- **Start small.** 30-50 clean demos of one task with ACT, before trying VLAs.
- **Vary the scene.** Move objects a little between demos, or the policy only learns one exact setup.
- **Safety.** Keep a hand near the power switch for the first rollouts. You can also set `--robot.left_arm_config.max_relative_target=10` (and the right one) to limit how far a joint can jump per step.
- **macOS:** ports look like `/dev/tty.usbmodemXXXX`, and use `DEVICE="mps"` for training.

## Files

```
config.env.example   your settings (copy to config.env)
setup.sh             installs pinned LeRobot into the active environment
scripts/_common.sh   loads config.env, builds the arm arguments
scripts/00-09        one script per step
third_party/lerobot  LeRobot source (created by setup.sh, not committed)
outputs/             training runs (not committed)
```
