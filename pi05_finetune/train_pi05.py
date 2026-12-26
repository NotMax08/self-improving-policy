"""Fine-tune pi0.5 on notmaxxx/airpods_manipulation, the bimanual SO-101 (2 arms, 3 cameras).

Port of the Pioneer script (~/humanoid/src/robot_learning/pi05/pioneer_train_cloud.py) to this
robot. The base model and the dataset both load from Hugging Face:

    --model    lerobot/pi05_base (default), or any LeRobot pi0.5 checkpoint on the Hub or on disk,
               e.g. a previous run of this script (notmaxxx/pi05_airpods_manipulation_delta)
               to keep fine-tuning it
    --dataset  notmaxxx/airpods_manipulation (default); downloaded to the LeRobot cache

Sized for one 48 GB GPU (A40 / A6000 / L40S); the VLM is frozen and only the action expert
trains. It will not fit a 12 GB laptop GPU. Before running: `hf auth login` (write token: the
final checkpoint is pushed to --hub-repo), `wandb login` (or --no-wandb), and ~40 GB of disk
(pi05_base + one fp32 checkpoint + the dataset).

    cd pi05_finetune && python train_pi05.py
    python train_pi05.py --model notmaxxx/pi05_airpods_manipulation_delta --steps 2000   # continue

Writes checkpoints/step_XXXXXX/ (keeps the newest --keep-last), checkpoints/best/ (lowest val
loss so far, --no-keep-best to skip) and checkpoints/train_log.csv; --out-dir changes the folder.
Delta actions use LeRobot's own RelativeActionsProcessorStep (same conversion and gripper mask as
action_space.py), so each checkpoint's postprocessor turns predicted deltas back into absolute
joint targets by itself: lerobot-record / 08_rollout.sh can run it like any other policy.
Cameras are renamed to the names pi05_base was trained with (top -> base_0_rgb, ...).
"""
import argparse
import csv
import json
import math
import os
import random
import shutil

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.errors import EntryNotFoundError
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.utils.constants import HF_LEROBOT_HOME
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.processor.rename_processor import RenameObservationsProcessorStep, rename_stats
from lerobot.processor.relative_action_processor import RelativeActionsProcessorStep
import lerobot.policies.pi05.modeling_pi05 as pi05_modeling

from action_space import MARKER, delta_action_stats, delta_mask, save_action_space_delta

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--model", default="lerobot/pi05_base", help="base pi0.5 checkpoint: Hub repo id or local folder")
ap.add_argument("--model-revision", default=None, help="Hub branch, tag or commit of --model")
ap.add_argument("--dataset", default="notmaxxx/airpods_manipulation")
ap.add_argument("--dataset-revision", default="v3.0")
ap.add_argument("--task", default=None,
                help="instruction for every frame, replacing the dataset's task text; give the same one at inference")
ap.add_argument("--absolute", action="store_true", help="train on absolute joint targets instead of deltas")
ap.add_argument("--rename", default=json.dumps({
    "observation.images.top": "observation.images.base_0_rgb",
    "observation.images.left_wrist": "observation.images.left_wrist_0_rgb",
    "observation.images.right_wrist": "observation.images.right_wrist_0_rgb"}),
    help="JSON map from dataset camera keys to the policy's camera keys")
ap.add_argument("--steps", type=int, default=6000, help="weight updates")
ap.add_argument("--batch-size", type=int, default=16, help="samples per forward pass (limited by GPU memory)")
ap.add_argument("--accum-steps", type=int, default=2, help="batches per weight update")
ap.add_argument("--val-episodes", type=int, default=3, help="episodes held out for validation")
ap.add_argument("--val-every", type=int, default=250)
ap.add_argument("--save-every", type=int, default=3000)
ap.add_argument("--keep-last", type=int, default=1, help="checkpoints kept on disk (~14.5 GB each, fp32)")
ap.add_argument("--keep-best", action=argparse.BooleanOptionalAction, default=True,
                help="also keep the checkpoint with the lowest val loss in <out-dir>/best (pushed to the 'best' branch)")
ap.add_argument("--best-after", type=int, default=500, help="start tracking the best checkpoint at this step")
ap.add_argument("--out-dir", default=None, help="checkpoint folder (default: pi05_finetune/checkpoints)")
ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 4) - 2)))
ap.add_argument("--hub-repo", default=None,
                help="private model repo for the final checkpoint (default <you>/pi05_<dataset>_<delta|absolute>); 'none' keeps it local")
ap.add_argument("--no-wandb", action="store_true")
ap.add_argument("--augment", action="store_true",
                help="vary each training image's brightness, contrast and colour at random (most for the right wrist camera)")
ap.add_argument("--wandb-name", default=None, help="W&B run name (default <delta|absolute>-<steps>steps)")
args = ap.parse_args()

"""
In joint VLA models like pi0.5, the action expert attends to every VLM layer, so by default
autograd caches all VLM activations and traces back through the frozen 2B backbone. With the
backbone frozen that is wasted: the attention mask stops action tokens from changing the VLM
tokens, so the VLM stream needs no gradient at all. LeRobot's compute_layer_complete has a
suppress_prefix_grads flag that runs the VLM stream under no_grad, but nothing turns it on;
force it on for every layer. (The Pioneer script detached each layer's VLM output instead;
this also skips caching the VLM's attention inputs inside each layer.)
"""
_compute_layer_complete = pi05_modeling.compute_layer_complete


def _compute_layer_frozen_prefix(*a, **kw):
    kw["suppress_prefix_grads"] = True
    return _compute_layer_complete(*a, **kw)


pi05_modeling.compute_layer_complete = _compute_layer_frozen_prefix

torch.manual_seed(42)
random.seed(42)

MODEL = args.model
REPO_ID = args.dataset
ACTION_SPACE_DELTA = not args.absolute
WARMUP_STEPS = 100   # ramp LR linearly so the first updates don't wreck the weights
DECAY_STEPS = 1000   # LR holds constant, then decays over the final DECAY_STEPS updates
MIN_LR_FRAC = 0.1    # LR at the last update, as a fraction of the peak
CKPT_DIR = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
LOG_PATH = os.path.join(CKPT_DIR, "train_log.csv")
USE_WANDB = not args.no_wandb

api = HfApi()
if args.hub_repo is None:
    HUB_REPO_ID = f"{api.whoami()['name']}/pi05_{REPO_ID.split('/')[-1]}_{'delta' if ACTION_SPACE_DELTA else 'absolute'}"
else:
    HUB_REPO_ID = None if args.hub_repo.lower() == "none" else args.hub_repo
if HUB_REPO_ID:
    # create the repo now so a read-only token fails before training, not after it
    api.create_repo(HUB_REPO_ID, private=True, exist_ok=True)

if USE_WANDB:
    import wandb
    # check the login now, not after the model loads; under nohup/tmux an unauthenticated
    # wandb.init would wait on an API-key prompt nobody can answer
    if not wandb.login(anonymous="never", timeout=30):
        raise SystemExit("wandb is not logged in: run `wandb login` (or set WANDB_API_KEY), or pass --no-wandb")

ROOT = snapshot_download(REPO_ID, repo_type="dataset", revision=args.dataset_revision,
                         local_dir=HF_LEROBOT_HOME / REPO_ID)
meta = LeRobotDatasetMetadata(REPO_ID, root=ROOT)
action_names = meta.features["action"]["names"]
if meta.features["observation.state"]["names"] != action_names:
    raise SystemExit("observation.state and action have different joints: deltas would subtract the wrong values")
MASK = delta_mask(action_names)
print(f"dataset {REPO_ID}: {meta.total_episodes} episodes, {meta.total_frames} frames, tasks {list(meta.tasks.index)}")
print("delta dims:" if ACTION_SPACE_DELTA else "absolute; (delta dims would be):",
      [n for n, m in zip(action_names, MASK) if m])

# A fine-tuned checkpoint (e.g. from an earlier run) must be continued in the action space it learned.
try:
    marker = (os.path.join(MODEL, MARKER) if os.path.isdir(MODEL)
              else hf_hub_download(MODEL, MARKER, revision=args.model_revision))
    trained_delta = json.load(open(marker))["action_space_delta"] if os.path.exists(marker) else None
    if trained_delta is not None and trained_delta != ACTION_SPACE_DELTA:
        raise SystemExit(f"{MODEL} was trained {'on deltas' if trained_delta else 'on absolute actions'}; "
                         f"{'drop' if args.absolute else 'pass'} --absolute to continue it")
except EntryNotFoundError:
    pass   # a base model such as lerobot/pi05_base: no marker

cfg = PreTrainedConfig.from_pretrained(MODEL, revision=args.model_revision)
if cfg.type != "pi05":
    raise SystemExit(f"{MODEL} is a '{cfg.type}' policy; this script trains pi0.5 (type 'pi05') only")
cfg.pretrained_path = MODEL
cfg.use_relative_actions = ACTION_SPACE_DELTA   # LeRobot's DeltaActions: action - state, inside the processors
cfg.relative_exclude_joints = ["gripper"]       # grippers stay absolute targets
cfg.device = "cuda"
cfg.dtype = torch.float32  # fp32 weights so small AdamW updates aren't rounded away; autocast does the math in bf16

RENAME = {k: v for k, v in json.loads(args.rename).items() if k in meta.features}
policy = make_policy(cfg, ds_meta=meta, rename_map=RENAME)  # matches the policy's inputs to this dataset
if policy.config.action_feature_names != action_names:
    raise SystemExit(f"policy action names {policy.config.action_feature_names} != dataset {action_names}")
policy.model.paligemma_with_expert.gemma_expert.lm_head.to("cpu")  # unused by the action loss: free VRAM

# hold out whole episodes for validation
episodes = list(range(meta.total_episodes))
random.shuffle(episodes)
val_eps, train_eps = sorted(episodes[:args.val_episodes]), sorted(episodes[args.val_episodes:])
print(f"val episodes {val_eps}, {len(train_eps)} train episodes")

delta_timestamps = resolve_delta_timestamps(policy.config, meta)
train_ds = LeRobotDataset(REPO_ID, episodes=train_eps, delta_timestamps=delta_timestamps, root=ROOT)
val_ds = LeRobotDataset(REPO_ID, episodes=val_eps, delta_timestamps=delta_timestamps, root=ROOT)
train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                          num_workers=args.workers, persistent_workers=True)
val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=2)  # runs every --val-every updates

stats = rename_stats(train_ds.meta.stats, RENAME)
if ACTION_SPACE_DELTA:
    # normalize by the spread of the deltas, not of the absolute joint angles
    stats = {**stats, "action": delta_action_stats(ROOT, train_eps, policy.config.chunk_size, stats["action"], MASK)}
preprocess, postprocess = make_pre_post_processors(policy.config, dataset_stats=stats)
for s in preprocess.steps:
    if isinstance(s, RenameObservationsProcessorStep):
        s.rename_map = RENAME   # saved with the checkpoint, so a rollout can feed the robot's camera names
    if isinstance(s, RelativeActionsProcessorStep) and s.enabled != ACTION_SPACE_DELTA:
        raise SystemExit("the preprocessor's relative-actions step does not match ACTION_SPACE_DELTA")
    if isinstance(s, RelativeActionsProcessorStep) and s.enabled and s._build_mask(len(action_names)) != MASK:
        raise SystemExit("LeRobot's delta mask differs from action_space.delta_mask: the stats would not match")

# freeze the backbone: train only the action expert and its projections
TRAIN_PREFIXES = (
    "model.paligemma_with_expert.gemma_expert.",  # action expert transformer
    "model.action_in_proj.",
    "model.action_out_proj.",
    "model.time_mlp_in.",
    "model.time_mlp_out.",
)
trainable_params = []
for name, p in policy.named_parameters():
    p.requires_grad = name.startswith(TRAIN_PREFIXES) and "lm_head" not in name
    if p.requires_grad:
        trainable_params.append(p)
print(f"training {sum(p.numel() for p in trainable_params) / 1e6:.0f}M of "
      f"{sum(p.numel() for p in policy.parameters()) / 1e6:.0f}M parameters")
if not trainable_params:
    raise SystemExit("no parameter matched TRAIN_PREFIXES: the pi0.5 module names changed")

optimizer = AdamW(trainable_params, lr=policy.config.optimizer_lr, foreach=False)


def lr_factor(step):
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS   # 0 -> 1
    decay_start = args.steps - DECAY_STEPS
    if step < decay_start:
        return 1.0                         # constant through the middle
    progress = (step - decay_start) / DECAY_STEPS                                     # 0 -> 1
    return MIN_LR_FRAC + (1 - MIN_LR_FRAC) * 0.5 * (1 + math.cos(math.pi * progress))  # 1 -> MIN_LR_FRAC


scheduler = LambdaLR(optimizer, lr_factor)


def to_action_space(batch):
    """Dataset batch -> preprocessor input. The preprocessor itself renames the cameras and,
    in delta mode, subtracts the state (RelativeActionsProcessorStep)."""
    for key in meta.camera_keys:
        if key in batch and batch[key].dtype == torch.uint8:
            batch[key] = batch[key].float() / 255.0
    if args.task:
        batch["task"] = [args.task] * len(batch["task"])
    return batch


if args.augment:
    from lerobot.transforms.transforms import BatchedColorJitter, BatchedGammaCorrection
    _aug_rng = torch.Generator("cuda").manual_seed(42)   # its own generator: the policy's noise stays reproducible
    _jitter = BatchedColorJitter(brightness=0.2, contrast=0.2, saturation=0.15)
    _gamma = {key: BatchedGammaCorrection((0.6, 1.6) if "right_wrist" in key else (0.8, 1.25)) for key in meta.camera_keys}


@torch.no_grad()
def augment(batch):
    """Random lighting per image, for training batches only (validation images stay as recorded)."""
    if args.augment:
        for key in meta.camera_keys:
            x = batch[key].to("cuda", non_blocking=True).unsqueeze(1)          # (B, C, H, W) -> (B, 1, C, H, W)
            batch[key] = _jitter(_gamma[key](x, _aug_rng), _aug_rng).clamp(0, 1).squeeze(1)
    return batch


@torch.no_grad()
def validate():
    policy.eval()
    losses = []
    # same noise + flow times every call, so a change in val loss comes from the weights, not the dice
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(0)
        for batch in val_loader:   # the whole val set
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = policy.forward(preprocess(to_action_space(batch)))
            losses.append(loss.item())
    policy.train()
    return sum(losses) / len(losses)


def save_checkpoint(step, best_val=None):
    """Weights + processors + action space, so any checkpoint can be loaded and run on its own.
    best_val given: overwrite <CKPT_DIR>/best instead of writing a step_ folder."""
    os.makedirs(CKPT_DIR, exist_ok=True)
    if best_val is not None:
        path = os.path.join(CKPT_DIR, "best")
        if os.path.exists(path):
            shutil.rmtree(path)
    else:
        # delete old ones BEFORE writing so the disk never holds more than --keep-last at once
        old = sorted(d for d in os.listdir(CKPT_DIR) if d.startswith("step_"))
        for d in old[:max(len(old) - args.keep_last + 1, 0)]:
            shutil.rmtree(os.path.join(CKPT_DIR, d))
        path = os.path.join(CKPT_DIR, f"step_{step:06d}")
    policy.save_pretrained(path)
    preprocess.save_pretrained(path)
    postprocess.save_pretrained(path)
    save_action_space_delta(path, ACTION_SPACE_DELTA, MASK, action_names)
    with open(os.path.join(path, "train_info.json"), "w") as f:
        json.dump({"base_model": MODEL, "base_model_revision": args.model_revision, "dataset": REPO_ID,
                   "dataset_revision": args.dataset_revision, "task_override": args.task,
                   "dataset_tasks": list(meta.tasks.index), "val_episodes": val_eps, "step": step,
                   "val_loss": best_val}, f, indent=1)
    print(f"step {step} | saved {path}" + (f" (best val_loss {best_val:.4f})" if best_val is not None else ""))


os.makedirs(CKPT_DIR, exist_ok=True)
log_file = open(LOG_PATH, "w", newline="")
log = csv.writer(log_file)
log.writerow(["step", "train_loss", "val_loss", "lr", "grad_norm"])

if USE_WANDB:
    wandb.init(
        project="pi05-airpods",
        name=args.wandb_name or f"{'delta' if ACTION_SPACE_DELTA else 'absolute'}-{args.steps}steps",
        config={**vars(args), "lr": policy.config.optimizer_lr, "val_eps": val_eps,
                "warmup_steps": WARMUP_STEPS, "decay_steps": DECAY_STEPS, "min_lr_frac": MIN_LR_FRAC},
    )

policy.train()
step = 0        # weight updates
running_loss = 0
step_loss = 0   # loss of the current weight update, for the CSV
micro = 0       # batches seen
done = False
best_val = float("inf")

while not done:
    for batch in train_loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = policy.forward(preprocess(augment(to_action_space(batch))))

        (loss / args.accum_steps).backward()
        loss = loss.item() / args.accum_steps   # one GPU->CPU sync per batch instead of two
        running_loss += loss
        step_loss += loss
        micro += 1
        if micro % args.accum_steps != 0:
            continue

        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        step += 1

        if step % 10 == 0:
            print(f"step {step} | loss {running_loss / 10:.4f} | grad {grad_norm:.2f} | lr {scheduler.get_last_lr()[0]:.2e}")
            running_loss = 0
        val_loss = validate() if step % args.val_every == 0 else None
        if val_loss is not None:
            print(f"step {step} | val_loss {val_loss:.4f}")
            if args.keep_best and step >= args.best_after and val_loss < best_val:
                best_val = val_loss
                save_checkpoint(step, best_val=val_loss)
        log.writerow([step, step_loss, val_loss, scheduler.get_last_lr()[0], grad_norm.item()])
        log_file.flush()
        if USE_WANDB:
            metrics = {"loss/train": step_loss, "lr": scheduler.get_last_lr()[0], "grad_norm": grad_norm.item()}
            if val_loss is not None:
                metrics["loss/val"] = val_loss
            wandb.log(metrics, step=step)
        step_loss = 0
        if step % args.save_every == 0:
            save_checkpoint(step)
        if step >= args.steps:
            done = True
            break

if step % args.save_every != 0:
    save_checkpoint(step)
log_file.close()
if USE_WANDB:
    wandb.finish()

if HUB_REPO_ID:
    final = os.path.join(CKPT_DIR, f"step_{step:06d}")
    shutil.copy(LOG_PATH, final)
    try:
        api.upload_folder(repo_id=HUB_REPO_ID, folder_path=final,
                          commit_message=f"step {step} ({'delta' if ACTION_SPACE_DELTA else 'absolute'})")
        print(f"uploaded {final} -> https://huggingface.co/{HUB_REPO_ID}")
        print(f"continue training from it with:  python train_pi05.py --model {HUB_REPO_ID}")
        best = os.path.join(CKPT_DIR, "best")
        if os.path.isdir(best):
            shutil.copy(LOG_PATH, best)
            api.create_branch(HUB_REPO_ID, branch="best", exist_ok=True)
            api.upload_folder(repo_id=HUB_REPO_ID, folder_path=best, revision="best",
                              commit_message=f"lowest val loss {best_val:.4f}")
            print(f"uploaded best checkpoint -> https://huggingface.co/{HUB_REPO_ID}/tree/best")
        # the other kept checkpoints go to branches: --model <repo> --model-revision step-9000
        for d in sorted(os.listdir(CKPT_DIR)):
            if d.startswith("step_") and d != os.path.basename(final):
                branch = f"step-{int(d[5:])}"
                api.create_branch(HUB_REPO_ID, branch=branch, exist_ok=True)
                api.upload_folder(repo_id=HUB_REPO_ID, folder_path=os.path.join(CKPT_DIR, d), revision=branch,
                                  commit_message=f"{d} ({'delta' if ACTION_SPACE_DELTA else 'absolute'})")
                print(f"uploaded {d} -> https://huggingface.co/{HUB_REPO_ID}/tree/{branch}")
    except Exception as e:   # the checkpoint is already on disk, so a network error doesn't lose the run
        print(f"upload failed: {e}\nretry with: hf upload {HUB_REPO_ID} {final} . --repo-type model --private")
