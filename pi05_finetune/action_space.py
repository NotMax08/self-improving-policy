"""Delta (relative) joint actions for the bimanual SO-101 pi0.5 policy.

The dataset stores ABSOLUTE joint targets. In delta mode the policy instead predicts each step
of its 50-step chunk as an offset from the arms' measured joint state when the chunk was planned:

    delta[t, k] = action[t + k] - state[t]        for every arm joint (both arms)

The grippers stay absolute -- "open" / "closed" is a target, not a motion. This follows
openpi's DeltaActions transform (pi0/pi0.5 on joint-space robots such as ALOHA).

Why: an absolute policy that hasn't learned to read the state falls back to a common pose (the
start pose); a delta policy in the same spot predicts ~0 and holds where the arms are.

It can't be baked into the dataset: the same recorded frame sits in 50 different chunks, each
relative to a different start state. Training does the conversion per batch with LeRobot's
RelativeActionsProcessorStep (the same formula and gripper mask as to_delta() here), which is
saved in the checkpoint's preprocessor; the paired AbsoluteActionsProcessorStep in its
postprocessor converts predictions back, so LeRobot's own rollout tools get absolute targets.
to_delta() / to_absolute() here are for custom code that handles raw model outputs. Each
checkpoint folder also gets an action_space.json saying whether it was trained on deltas, and
which dims; no file means absolute.

Difference from the single-arm Pioneer version: that one converted the first 6 dims
(DELTA_DIMS = 6). The bimanual SO-101 layout interleaves the grippers,

    [left: pan, lift, elbow, wrist_flex, wrist_roll, GRIPPER, right: pan, ..., wrist_roll, GRIPPER]

so which dims are deltas is a boolean mask, built from the dataset's action names.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

MARKER = "action_space.json"


def delta_mask(action_names):
    """True for each action dim that becomes a delta: every joint except the grippers."""
    mask = [("gripper" not in name) for name in action_names]
    if all(mask):
        raise ValueError(f"no gripper dim found in {action_names}: refusing to guess which dims stay absolute")
    return mask


def _mask_like(mask, x):
    return torch.as_tensor(mask, dtype=x.dtype, device=x.device)


def to_delta(action, state, mask):
    """Absolute chunk (..., K, D) + the state it was planned from (..., D) -> delta chunk."""
    return action - state.unsqueeze(-2) * _mask_like(mask, action)


def to_absolute(action, state, mask):
    """Inverse of to_delta: delta chunk (..., K, D) + its planning state (..., D) -> absolute chunk."""
    return action + state.unsqueeze(-2) * _mask_like(mask, action)


def delta_action_stats(root, episodes, chunk_size, base_stats, mask):
    """Normalization stats for delta actions, over every (start frame, look-ahead) pair in training.

    The masked dims' stats are recomputed for action[t + k] - state[t]; the gripper dims keep the
    dataset's own. Past an episode's end LeRobot pads the chunk by repeating the last frame, so
    the same is done here.
    """
    dims = np.flatnonzero(mask)
    df = pd.read_parquet(Path(root) / "data", columns=["episode_index", "action", "observation.state"])
    deltas = []
    for _, ep in df[df["episode_index"].isin(episodes)].groupby("episode_index"):
        action = np.stack(ep["action"].to_numpy())[:, dims]
        state = np.stack(ep["observation.state"].to_numpy())[:, dims]
        T = len(ep)
        idx = np.minimum(np.arange(T)[:, None] + np.arange(chunk_size), T - 1)   # (T, K) frame indices
        deltas.append((action[idx] - state[:, None]).reshape(-1, len(dims)))
    d = np.concatenate(deltas)

    stats = {k: np.array(v, copy=True) for k, v in base_stats.items()}
    stats["min"][dims] = d.min(axis=0)
    stats["max"][dims] = d.max(axis=0)
    stats["mean"][dims] = d.mean(axis=0)
    stats["std"][dims] = d.std(axis=0)
    for key in stats:
        if key.startswith("q") and key[1:].isdigit():   # q01, q10, q50, q90, q99
            stats[key][dims] = np.quantile(d, int(key[1:]) / 100, axis=0)
    return stats


def save_action_space_delta(checkpoint_dir, action_space_delta, mask, action_names):
    with open(Path(checkpoint_dir) / MARKER, "w") as f:
        json.dump({"action_space_delta": action_space_delta, "delta_mask": list(map(bool, mask)),
                   "action_names": list(action_names)}, f, indent=1)


def load_action_space(checkpoint_dir):
    """(action_space_delta, delta_mask) for a checkpoint folder. No marker -> (False, None): absolute."""
    path = Path(checkpoint_dir) / MARKER
    if not path.exists():
        return False, None
    info = json.load(open(path))
    return info["action_space_delta"], info.get("delta_mask")
