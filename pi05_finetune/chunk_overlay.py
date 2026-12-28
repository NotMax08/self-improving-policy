"""Draws the policy's action chunks on the recordings of infer_pi05.py robot --record.

    python chunk_overlay.py ../recordings/20261228-153000             # every attempt in it
    python chunk_overlay.py ../recordings/20261228-153000/attempt_02

This program only draws: it needs no GPU and no robot. The alternatives it shows are drawn from the model
beforehand by infer_pi05.py: at the end of a --record run, or later with infer_pi05.py overlay.

overlay.mp4, on the top camera, for the next 50 steps (1.7 s) of each gripper tip:
    thin lines    chunks the policy could also have picked in that spot: same pictures, other random noise
    thick line    the chunk the arms are playing
    rings         where a chunk closes that gripper
    bottom strip  how far apart the alternatives are, 0.8 s ahead

What it says about Q planning (score several chunks with a value function, play the best): that can only pick
among the thin lines. If some of them go to the right place while the thick one misses, it has something to
gain. If they all miss in the same way, it hasn't, and new data (DAgger, demos) is the way.
The pixels are good to about 1 cm on the table (arm_view.py), so don't read more than that into them.
"""
import json
import sys
from pathlib import Path

import av
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from arm_view import GRIPPER, Aligner, ArmView
from run_recorder import VideoWriter

AHEAD = 25              # steps ahead at which the spread is measured
CLOSING = 10            # a gripper closes when it goes this far (percent of travel) below its widest so far
COLORS = {"left": (70, 200, 255), "right": (255, 160, 40)}     # RGB
W, HGT, STRIP = 1280, 720, 80
TOP = (853, 640)


def attempts_in(folder):
    folder = Path(folder)
    if (folder / "log.npz").exists():
        return [folder]
    return sorted(p.parent for p in folder.glob("attempt_*/log.npz"))


def read_video(path):
    with av.open(str(path)) as f:
        for picture in f.decode(video=0):
            yield picture.to_ndarray(format="rgb24")


# ---------------------------------------------------------------- model side, called by infer_pi05.py
def draw_chunks(policy, batch, n):
    """n chunks for one preprocessed observation, like policy.predict_action_chunk with n different noises.
    The pictures and the text go through the model once; only the action part runs n times, side by side."""
    import torch
    from lerobot.policies.common.flow_matching import euler_integrate
    from lerobot.policies.common.vla_utils import make_att_2d_masks
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    model, cfg = policy.model, policy.config
    if cfg.use_visual_memory or cfg.use_proprioceptive_memory:
        raise ValueError("draw_chunks doesn't handle checkpoints with memory")
    with torch.no_grad():
        images, image_masks = policy._preprocess_images(batch)
        tokens = batch[OBS_LANGUAGE_TOKENS]
        embs, pad, att = model.embed_prefix(images, image_masks, tokens, batch[OBS_LANGUAGE_ATTENTION_MASK], None, None)
        mask = model._prepare_attention_masks_4d(
            make_att_2d_masks(pad, att), dtype=embs.dtype if model.use_typed_attention_masks else None)
        model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
        _, cache = model.paligemma_with_expert.forward(
            attention_mask=mask, position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None,
            inputs_embeds=[embs, None], use_cache=True)
        cache.batch_repeat_interleave(n)
        pad = pad.expand(n, -1)
        noise = model.sample_noise((n, cfg.chunk_size, cfg.max_action_dim), tokens.device)
        chunks = euler_integrate(
            lambda x, t: model.denoise_step(prefix_pad_masks=pad, past_key_values=cache, x_t=x, timestep=t),
            noise, cfg.num_inference_steps, precompute_times=model.precompute_denoise_times)
    return chunks[:, :, : cfg.output_features["action"].shape[0]]


def sample_attempt(policy, preprocess, postprocess, folder, n=16, every=15):
    """Draw n chunks at every `every`-th frame of a recorded attempt -> samples.npz."""
    import torch
    folder = Path(folder)
    meta, log = json.loads((folder / "meta.json").read_text()), np.load(folder / "log.npz")
    state, prompt = log["state"], log["prompt"]
    frames, chunks, at_once = [], [], n
    for i, pictures in enumerate(zip(*(read_video(folder / f"{c}.mp4") for c in meta["cameras"]))):
        if i % every or i >= len(state):
            continue
        batch = {f"observation.images.{c}": torch.from_numpy(p).permute(2, 0, 1)[None].float() / 255
                 for c, p in zip(meta["cameras"], pictures)}
        batch["observation.state"] = torch.from_numpy(state[i])[None]
        batch["task"] = [meta["prompts"][prompt[i]]]
        policy.reset(), preprocess.reset(), postprocess.reset()
        ready, parts = preprocess(batch), []
        while (missing := n - sum(map(len, parts))) > 0:
            try:
                parts.append(draw_chunks(policy, ready, min(at_once, missing)))
            except torch.cuda.OutOfMemoryError:
                if at_once == 1:
                    raise
                at_once = max(1, at_once // 2)      # slower, but it fits
                torch.cuda.empty_cache()
        with torch.no_grad():
            out = postprocess(torch.cat(parts))
        frames.append(i)
        chunks.append(out.float().cpu().numpy())
    np.savez_compressed(folder / "samples.npz", frame=np.array(frames), chunk=np.array(chunks, np.float32))
    return len(frames)


# ---------------------------------------------------------------- drawing
def closes_at(gripper):
    """Step at which a gripper track (steps,) closes, or None."""
    below = np.maximum.accumulate(gripper) - gripper >= CLOSING
    return int(below.argmax()) if below.any() else None


def spread_cm(view, chunks, arm):
    """(plans, n, steps, 12) -> (plans,): how far the n tips are from their middle, AHEAD steps on."""
    p = view.tips(chunks[:, :, min(AHEAD, chunks.shape[2] - 1)], arm)
    return 100 * np.sqrt(((p - p.mean(1, keepdims=True)) ** 2).sum(-1).mean(1))


class Drawer:
    def __init__(self, folder):
        self.meta, self.log = json.loads((folder / "meta.json").read_text()), np.load(folder / "log.npz")
        s = np.load(folder / "samples.npz") if (folder / "samples.npz").exists() else None
        self.frames = s["frame"] if s is not None else np.zeros(0, int)
        self.view, self.fps = ArmView(), self.meta["fps"]
        self.shift, self.scale = None, np.array(TOP) / (640, 480)
        self.lines, self.rings, self.spread = {}, {}, {}
        self.chunk = chunk = s["chunk"] if len(self.frames) else None
        self.plan_lines, self.plan_rings = {}, {}
        for arm in COLORS:
            self.plan_lines[arm] = self.view.pixels(self.view.tips(self.log["plan"], arm)) if len(self.log["plan"]) else []
            self.plan_rings[arm] = [closes_at(p[:, GRIPPER[arm]]) for p in self.log["plan"]]
            if chunk is not None:
                self.lines[arm] = self.view.pixels(self.view.tips(chunk, arm))
                self.rings[arm] = [[closes_at(c[:, GRIPPER[arm]]) for c in one] for one in chunk]
                self.spread[arm] = spread_cm(self.view, chunk, arm)
        self.strip = self._strip()

    def _to_screen(self, px):
        px = px if self.shift is None else px @ self.shift[:, :2].T + self.shift[:, 2]
        return np.clip(px * self.scale, -4000, 4000)

    def _path(self, im, px, color, width):
        if len(px) > 1:
            cv2.polylines(im, [np.round(self._to_screen(px) * 8).astype(np.int32)], False, color, width, cv2.LINE_AA, 3)

    def _ring(self, im, px, color, radius, width):
        x, y = self._to_screen(px)
        cv2.circle(im, (int(x), int(y)), radius, color, width, cv2.LINE_AA)

    def picture(self, i, cams):
        """The finished 1280x720 picture for frame i. cams: {camera: rgb}"""
        out = np.zeros((HGT, W, 3), np.uint8)
        top = cv2.resize(cams["top"], TOP, interpolation=cv2.INTER_LINEAR)
        k = int(np.searchsorted(self.frames, i, side="right")) - 1
        if k >= 0:
            layer, gone = top.copy(), i - self.frames[k]
            for arm, color in COLORS.items():
                for px, ring in zip(self.lines[arm][k], self.rings[arm][k]):
                    self._path(layer, px[gone:], color, 1)
                    if ring is not None and ring >= gone:
                        self._ring(layer, px[ring], color, 5, 2)
            top = cv2.addWeighted(layer, .7, top, .3, 0)
        j = int(np.searchsorted(self.log["plan_start"], i, side="right")) - 1
        if j >= 0:
            gone = int(self.log["count"][i] - self.log["count"][self.log["plan_obs"][j]])   # actions already played
            gone = max(0, gone)             # below 0: the policy was reset and has no new plan yet
            for arm, color in COLORS.items():
                px, ring = self.plan_lines[arm][j], self.plan_rings[arm][j]
                self._path(top, px[gone:], (0, 0, 0), 6)
                self._path(top, px[gone:], color, 3)
                if ring is not None and ring >= gone:
                    self._ring(top, px[ring], (0, 0, 0), 11, 5)
                    self._ring(top, px[ring], (255, 255, 255), 11, 2)
        out[: TOP[1], : TOP[0]] = top
        side = [c for c in self.meta["cameras"] if c != "top"][:2]
        for n, c in enumerate(side):
            out[n * 320:(n + 1) * 320, TOP[0]:] = cv2.resize(cams[c], (W - TOP[0], 320), interpolation=cv2.INTER_AREA)
            self._text(out, c.replace("_", " "), (TOP[0] + 10, n * 320 + 24))
        t = self.log["time"][i]
        self._text(out, f"{t:5.1f}s  {self.meta['prompts'][self.log['prompt'][i]]}", (12, 26), .6)
        for n, (arm, color) in enumerate(COLORS.items()):
            self._text(out, f"{arm} gripper", (12, 50 + 20 * n), .5, color)
        out[TOP[1]:] = self.strip
        x = self._x(i)
        cv2.line(out, (x, TOP[1]), (x, HGT), (255, 255, 255), 1)
        return out

    @staticmethod
    def _text(im, text, at, size=.5, color=(255, 255, 255)):
        cv2.putText(im, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(im, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    def _x(self, i):
        return int(60 + (W - 80) * i / max(1, len(self.log["time"]) - 1))

    def _strip(self):
        im = np.full((STRIP, W, 3), 22, np.uint8)
        if not self.spread:
            self._text(im, "no alternatives drawn from the model yet: infer_pi05.py overlay --recording ...", (12, 45))
            return im
        high = max(2.0, float(np.ceil(max(s.max() for s in self.spread.values()))))
        y = lambda cm: int(STRIP - 8 - (STRIP - 30) * cm / high)
        for cm in (0, high):
            cv2.line(im, (60, y(cm)), (W - 20, y(cm)), (70, 70, 70), 1)
            self._text(im, f"{cm:.0f} cm", (8, y(cm) + 4), .4, (190, 190, 190))
        for arm, s in self.spread.items():
            points = np.array([(self._x(f), y(v)) for f, v in zip(self.frames, s)], np.int32)
            cv2.polylines(im, [points], False, COLORS[arm], 2, cv2.LINE_AA)
        self._text(im, f"how far apart the alternative chunks are, {AHEAD / self.fps:.1f} s ahead", (70, 13), .42, (210, 210, 210))
        return im

    def summary(self):
        """Numbers per arm: the spread, and what the alternatives do just before the gripper really closes."""
        out = {"alternatives_per_frame": int(len(self.lines["left"][0])) if len(self.frames) else 0, "arms": {}}
        for arm in COLORS if len(self.frames) else ():
            row = {"median_spread_cm": round(float(np.median(self.spread[arm])), 2),
                   "largest_spread_cm": round(float(self.spread[arm].max()), 2)}
            close = closes_at(self.log["action"][:, GRIPPER[arm]])
            before = np.where(self.frames <= close - 5)[0] if close is not None else []
            if len(before):
                k = before[-1]
                ends = [(c, r) for c, r in zip(self.chunk[k], self.rings[arm][k]) if r is not None]
                row |= {"first_close_s": round(float(self.log["time"][close]), 2), "sampled_at_s": round(float(self.log["time"][self.frames[k]]), 2),
                        "alternatives_that_close": len(ends), "frame": int(self.frames[k])}
                if len(ends) > 1:
                    p = np.array([self.view.tips(c[r], arm) for c, r in ends])
                    row["closing_points_spread_cm"] = round(float(100 * np.sqrt(((p - p.mean(0)) ** 2).sum(1).mean())), 2)
            out["arms"][arm] = row
        return out


def render(folder):
    folder = Path(folder)
    d = Drawer(folder)
    summary = d.summary()
    closes = [a["frame"] for a in summary["arms"].values() if "frame" in a]
    still = min(closes) if closes else (int(d.frames[int(sum(d.spread.values()).argmax())]) if len(d.frames) else 0)
    part = folder / "overlay.part.mp4"
    out = VideoWriter(part, W, HGT, d.fps, crf=21)
    names = d.meta["cameras"]
    n = len(d.log["time"])
    for i, pictures in enumerate(zip(*(read_video(folder / f"{c}.mp4") for c in names))):
        if i >= n:
            break
        cams = dict(zip(names, pictures))
        if i == 0:
            d.shift = Aligner()(cams["top"])
            summary["lined_up_with_background"] = d.shift is not None
        picture = d.picture(i, cams)
        out.write(picture)
        if i == still:
            cv2.imwrite(str(folder / "still.png"), picture[..., ::-1])
    out.close()
    part.replace(folder / "overlay.mp4")
    (folder / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{folder / 'overlay.mp4'}  ({d.log['time'][-1]:.0f} s, ended by {d.meta['ended_by']})")
    if d.shift is None:
        print("  the background didn't match top_camera_ref.jpg: the lines may be off by more than 1 cm")
    for arm, a in summary["arms"].items():
        text = f"  {arm}: alternatives {a['median_spread_cm']} cm apart (median), at most {a['largest_spread_cm']} cm"
        if "closing_points_spread_cm" in a:
            text += (f"; first close at {a['first_close_s']} s: {a['alternatives_that_close']} of "
                     f"{summary['alternatives_per_frame']} also close, {a['closing_points_spread_cm']} cm apart")
        print(text)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    found = attempts_in(sys.argv[1])
    if not found:
        sys.exit(f"no recorded attempts in {sys.argv[1]}")
    for one in found:
        render(one)
