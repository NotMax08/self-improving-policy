# pi0.5 fine-tuning on `airpods_manipulation`

A port of the Pioneer pi0.5 training script to the bimanual SO-101. It fine-tunes `lerobot/pi05_base`, or any LeRobot pi0.5 checkpoint, on `notmaxxx/airpods_manipulation`. The VLM stays frozen and only the action expert trains (430M of 4.1B parameters).

| File | What it does |
|---|---|
| `train_pi05.py` | Trains the model and uploads the final checkpoint to a private Hugging Face repo. |
| `infer_pi05.py` | Loads a trained checkpoint and runs it: `offline` compares predictions with held-out episodes, `robot` drives the arms. While it runs, `r` brings the arms back to the starting pose and holds them there, `r` again starts the policy over without reloading the model, and `q` quits. |
| `rtc.py` | Real-time chunking, `infer_pi05.py robot --rtc` (off by default): plans in the background while the arms keep moving, and blends each new chunk into the old one. Also works with `--dagger`. |
| `run_keys.py` | The `r` / `0-9` / `q` keys of `infer_pi05.py robot`. |
| `dagger.py` | Used by `infer_pi05.py robot --dagger` (`scripts/09b_dagger_pi05.sh`): press `b` to take over with the leader arms and record the correction as a training episode. |
| `stage_planner.py` | Used by `infer_pi05.py robot` with subtask models: Claude looks at the cameras every 3 s and switches the stage prompt once two answers agree (log in `planner_logs/`). `python stage_planner.py eval --episode 21` checks it against a labelled episode. Needs `pip install anthropic` and `ant auth login` or `ANTHROPIC_API_KEY`. |
| `push_checkpoints.py` | Runs next to training on the pod and uploads each checkpoint (`step-N` branches, `best`) as soon as it is written. |
| `wandb_mirror.py` | Copies the training log from the Hub into W&B when the pod can't log to W&B itself. |
| `run_recorder.py`, `chunk_overlay.py` | `infer_pi05.py robot --record` (off by default): films every attempt, from start to `r` or `q`, into `recordings/` (not committed). When the run ends it draws the chunk being played, plus 16 other chunks the policy could have picked, on the videos. `infer_pi05.py overlay --recording DIR` does the drawing later. |
| `arm_view.py`, `top_camera.json`, `top_camera_ref.jpg` | Where the gripper tips are in the top camera picture, for those drawings. Good to about 1 cm on the table; refit it if an arm base is moved. |
| `attention_viz.py` | Opened by `infer_pi05.py` (on by default, `--no-attention` to skip): a browser page showing where the action expert's middle layers look in each camera. Robot runs play back in real time, with the heatmap of the plan being executed. |
| `action_space.py` | Delta-action helpers: which values become deltas (every joint, but not the grippers), and the matching normalization stats. |

## Run it on a cloud GPU

It needs **one 48 GB GPU** (A40, A6000 or L40S) and about 40 GB of disk. It won't fit on a 12 GB laptop GPU.

```bash
git clone <this repo> && cd self-improving-policy
conda create -y -n lerobot python=3.12 && conda activate lerobot
conda install -y ffmpeg -c conda-forge
./setup.sh --vla          # LeRobot at the pinned commit, with pi0.5 support
pip install wandb
hf auth login             # write token: the final checkpoint is pushed to your account
wandb login               # or pass --no-wandb
cd pi05_finetune
python train_pi05.py --task "Take the AirPod out of its case and place it on the table"
```

## Loading from Hugging Face

The base model and the dataset both download from the Hub:

```bash
python train_pi05.py                                   # starts from lerobot/pi05_base
python train_pi05.py --model notmaxxx/pi05_airpods_manipulation_delta --steps 2000   # continue a previous run
python train_pi05.py --model ./checkpoints/step_006000  # or a local checkpoint
python train_pi05.py --dataset notmaxxx/some_other_dataset
```

If the checkpoint you continue from was trained on deltas, keep training it on deltas. If it was trained on absolute targets, pass `--absolute`. The script checks this and stops if they don't match.

## Things to know

- **Fix the task text.** The dataset's task label is still "Pick up the cable and plug it into the port". pi0.5 reads the instruction, so pass `--task "..."` with the real task, or fix the label in the dataset. Give the same sentence when you run the policy on the robot.
- **Delta actions:** each predicted step is an offset from the arm's position when the chunk was planned, and the grippers stay absolute. Training uses LeRobot's own `RelativeActionsProcessorStep`, which gives the same result as `to_delta()`. The checkpoint's postprocessor converts predictions back to absolute targets by itself, so `lerobot-record` and `08_rollout.sh` can run it like any other policy. Pass `--absolute` to train without deltas.
- **Camera names:** pi0.5's base model knows `base_0_rgb`, `left_wrist_0_rgb` and `right_wrist_0_rgb`. The script maps `top`, `left_wrist` and `right_wrist` to those names, and saves the mapping in the checkpoint.
- **Checkpoints:** each one is about 14.5 GB (fp32), and only the newest is kept (`--keep-last`). `checkpoints/train_log.csv` records the losses.
- **Defaults:** 6000 updates of 32 samples (batch 16, 2 accumulation steps). The learning rate warms up over 100 updates, holds, then follows a cosine decay over the last 1000. 3 episodes are held out for validation.
