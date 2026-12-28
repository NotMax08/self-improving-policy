# Claude notebook

Context for Claude. Last updated: 2026-12-28.

## Goal
Recreate the core of π\*0.6 (improve from own attempts and human corrections) on two leader + two follower SO-101 arms. Task: pick up an AirPods case, open it, take an AirPod out, put it on the table, close the case and put it down. Roadmap: root `README.md`. Stages 0-2 (hardware, baseline, DAgger) are in use; rewards, value function and RECAP are not started.

## Where things stand
- The policy finds the case and reaches for it, but often misses the grasp. Misses tend to land near the centre of the table (the user's observation, not yet measured).
- Newest finished model: `notmaxxx/pi05_airpods_v2_dagger_delta`, branch `best` (same weights as `main`, step 5000).
- **Run 5 is training** (started 2026-12-28, see below). It adds 43 demos at new positions and angles, plus 6 DAgger corrections.
- **No success rate has been measured for any model.** Don't claim that a change helped on the robot.

**Next, in order**
1. Check run 5 (below), then fill in its loss in the Models table here and in the runs table in `journey/README.md`.
2. Five-spot test (centre, left, right, near, far; 3 tries each) with the run 4 and run 5 models: do misses still lean towards the centre?
3. Compare 20 identical trials per model.
4. Try `--rtc` on the real arms.

## Run 5: how to check it
- Dataset `notmaxxx/airpods_v2_dagger2_combined` (public), model repo `notmaxxx/pi05_airpods_v2_dagger2_delta` (public). Same recipe as run 4: 5000 steps, `--augment`, 6 held-out episodes.
- Runpod pod `pi05-airpods-v2-dagger2` (id `17menqq0d4hg7p`), A40 at $0.59/hr. It stops itself after the last upload, and at 2026-12-28 16:30 UTC (11:30 AM EST) at the latest. Nothing on the laptop is needed for that.
- **Done when** branches `step-1750`, `step-3500` and `best` exist, and `main` has `model.safetensors`. `train_log.csv` on `main` is updated every 15 minutes and shows the current step and losses.
- If it stopped early: logs are on the pod in `/workspace` (`run_all.log`, `train_dagger2.log`, `push_dagger2.log`). Checkpoints that were uploaded are safe.
- W&B curves come from the laptop, so they stop at a restart. Continue them (same run, no duplicates) with:
  ```bash
  ~/anaconda3/envs/lerobot/bin/python pi05_finetune/wandb_mirror.py notmaxxx/pi05_airpods_v2_dagger2_delta --steps 5000 --name airpods-v2-dagger2-5000steps
  ```
- Stopped pods keep charging for storage: `pi05-airpods-v2-dagger2`, `pi05-airpods-v2-dagger`, `pi05-airpods-v2` and `pi05-airpods-subtasks4-v3`. Ask the user before deleting any. The last one hasn't been checked for files that were never uploaded.

## Findings
**Measured**
- Case positions (first frame, top camera), 115 demos: the middle 80% spans about 3.5 × 1.3 case widths. All 135 episodes: 3.9 × 1.4. The 20 DAgger positions were read by eye.
- The 43 demos of run 5 were placed outside the old patch: their middle 80% spans 6.5 × 3.3 case widths, in a ring around it (`journey/images/11_new_positions.png`). The 6 new corrections aren't counted, because the arm hides the case or already holds it.
- Held-out loss levels off near step 2000 while training loss keeps falling. Held-out episodes share the same position patch, so this loss can't reveal the centre bias.
- Attention: the action expert's last layer is misleading (5-12% on images, fixed bright spots). Layers 6-14 carry the image attention (15-44%). `attention_viz.py` averages those and subtracts the pattern shared by all cameras.
- Replaying a demo on the arms works, so calibration and motors aren't the main cause of misses.
- RTC on recorded frames: planning about 0.25 s, about 10 GB of GPU memory with the viewer, no waits after the first plan. A new plan is on its own again after about 18 steps, so use `--replan-every` 20-30 with it, not 10.
- The normal mode pauses about 0.25 s per plan.

**Suspected**
- The centre bias comes from the concentrated case positions, not from classic overfitting.
- Demos are too clean, so the policy seldom saw how to recover from a near miss.
- The frozen vision-language part may limit precision (only the action expert is trained).

## Data (`~/.cache/huggingface/lerobot/notmaxxx/`)
| Dataset | Episodes | Notes |
|---|---|---|
| `airpods_v2_dagger2_combined` | 184 | **Train on this.** 163,304 frames. 0-62 old full demos (right wrist brightened afterwards), 63-114 mostly pickup only, 115-157 new positions (29 full tasks, 14 pickup only), 158-183 DAgger |
| `airpods_v2_dagger_combined` | 135 | Run 4's data |
| `airpods_v2_combined` | 115 | Run 3's data, without DAgger |
| `pick_airpods_v2` | 95 | Raw demos, where `05b_record_keys.sh` adds new ones |
| `pick_airpods_v2_dagger` | 26 | Raw corrections, where `09b` adds new ones. All labelled stage 0, but 15-19, 20-23 and 25 go further |
| `pick_airpods_v2_r2_subtasks`, `pick_airpods_v2_dagger_r2_subtasks` | 95, 26 | The two above with stage labels and idle endings cut. Labels: `meta/subtasks.json` |

Stage prompts, exact text: 0 `pick up the case`, 1 `open the case`, 2 `take the AirPod out and put it on the table`, 3 `close the case and put it on the table`.

**New recordings are not in the merged dataset until they are merged again.** The steps used for run 5:
1. Label: write `labels.json` (one entry per episode, `{"episode": n, "segments": [[start_s, stage], ...]}`), reusing `meta/subtasks.json` of the last labelled copy for the old episodes. Then `scripts/apply_subtasks.py labels.json RAW_DIR LABELLED_DIR`.
   - Stage 1 starts about 1 s after the right hand lets go in the hand-over. Stage 2 starts once the lid is open, about 1 s before the right gripper closes on the AirPod. Stage 3 starts when it lets go of the AirPod. Find these from the gripper values, then check each in the right wrist video.
   - A stage can repeat: in raw demos 53 and 87 the lid fell shut and was opened again. Pickup-only episodes are stage 0 to the end.
2. Cut idle endings on the labelled copy, not the raw data: `scripts/trim_episodes.py REPO --write`.
3. Merge: `scripts/merge_datasets.py OUT airpods_manipulation_subtasks_bright pick_airpods_v2_r2_subtasks pick_airpods_v2_dagger_r2_subtasks` (each with `notmaxxx/`). Don't merge from `airpods_v2_combined`: its `meta/episodes` has stale `file_index` values.
4. Compare the merged frames and labels with the sources, then `scripts/upload_dataset.py`.

## Models (Hugging Face, `notmaxxx/`)
| Model | Data | Best held-out loss | Held-out episodes |
|---|---|---|---|
| `pi05_airpods_manipulation_delta` | 63, one instruction | 0.0385 @ 2000 | 21, 36, 41 |
| `pi05_airpods_manipulation_subtasks_delta` | 63, four stages | 0.0386 @ 2000 | 21, 36, 41 |
| `pi05_airpods_v2_delta` | 115 | 0.0372 @ 3500 | 16, 49, 65, 67, 109, 114 |
| `pi05_airpods_v2_dagger_delta` | 135 | 0.0353 @ 5000 | 9, 16, 23, 63, 128, 133 |
| `pi05_airpods_v2_dagger2_delta` | 184 | training | 2, 14, 116, 121, 145, 158 (expected) |

Losses are only comparable between the first two. The first two were trained on dark right wrist images (exposure 83); the others expect 320, which `infer_pi05.py robot` sets from `config.env`.

## Running it
```bash
python pi05_finetune/infer_pi05.py robot --model notmaxxx/pi05_airpods_v2_dagger_delta --revision best \
  --planner off --start-stage 0 --replan-every 30      # or: --rtc --replan-every 25
./scripts/09b_dagger_pi05.sh --model notmaxxx/pi05_airpods_v2_dagger_delta
```
- Keys: `r` home and wait, `r` again start over, `0`-`3` stage, `q` quit. DAgger adds `b` take over / record, `n` stop, `m` delete, `p` policy.
- The `09b` script loads the older `pi05_airpods_v2_delta` unless `--model` is given.
- A chunk is 50 steps at 30 fps. Actions are deltas from the pose at planning time; grippers are absolute.
- Training: `pi05_finetune/cloud/run_all.sh` on a rented 48 GB A40 (image `runpod/pytorch:3.1.1-cu1320-torch2150-ubuntu2404`, 100 GB at `/workspace`), about 8 hours and $5 for 5000 steps. Its header says how to start it. `push_checkpoints.py` uploads during training; `wandb_mirror.py` on the laptop sends the curves to W&B.

## Pitfalls
- **Voltage:** followers use 12 V, leaders 7.4 V. Every script that moves the arms must check the supply first and stop if it's wrong. The user cares about this a lot.
- **Right follower silent after a replug:** nearly always a badly seated motor plug. Power off, push it in until it clicks. Don't call the board dead.
- **GPU:** the laptop has 12 GB and the model needs about 10. Check for a running `infer_pi05.py` before using the GPU, and never stop the user's run. The attention viewer keeps the GPU busy until Ctrl+C.
- **Disk** is often nearly full; each model is about 16 GB.
- **Environment:** conda env `lerobot`; LeRobot is `third_party/lerobot` (pinned). `~/lerobot` is an older, unrelated copy.
- Isaac Sim was removed on 2026-12-27 to free space. Reinstall notes: `~/isaac_reinstall_notes`.
- Renting GPUs costs money: give the price and get a go first. Stopped pods still charge for storage.

## Code map
- `pi05_finetune/infer_pi05.py`: offline checks and the robot loop. `run_keys.py`: keys. `dagger.py`: takeover and recording. `rtc.py`: real-time chunking. `stage_planner.py`: Claude picks the stage from the cameras. `attention_viz.py`: attention page.
- `scripts/`: numbered steps, all reading `config.env` (not committed).
- `journey/`: the story and its images. `make_images/`: chart helpers (`jf.py`) and the training-curve figure (add run 5 to its list `R`; it's laid out for two runs per panel, so the right panel needs a third colour and label). They need `matplotlib`, which isn't in the `lerobot` env: `pip install --target /tmp/mpl matplotlib` and set `PYTHONPATH=/tmp/mpl`.
- `pi05_finetune/cloud/run_all.sh`: what runs on the rented GPU.
