"""Load a fine-tuned pi0.5 checkpoint and run inference with it.

Two modes:

    # No robot needed: predict on frames from the episodes held out of training and compare
    # the predicted 50-step chunk with what was actually recorded.
    python infer_pi05.py offline

    # Drive the bimanual SO-101 (ports, cameras and P gain come from ../config.env).
    python infer_pi05.py robot            # runs until q or Ctrl+C, then glides back to the starting pose
    python infer_pi05.py robot --rtc      # plans in the background, so the arms don't stop for each plan
    # r: arms back to the starting pose, where they wait; r again: start over, without reloading the model
    python infer_pi05.py robot --rtc --record     # also films every attempt (from start to r or q); at the end it
                                                  # draws the action chunks on the videos (chunk_overlay.py)
    # Both modes open the attention viewer in your browser by itself; --no-attention turns it off.

Subtask models (trained on notmaxxx/airpods_manipulation_subtasks) take one stage prompt at a
time, e.g. "open the case". In robot mode a VLM (stage_planner.py, Claude) watches the cameras
every few seconds and switches the prompt when a stage is done; it needs ANTHROPIC_API_KEY or
`ant auth login`. --planner off --start-stage N holds one stage instead. Offline mode uses each
frame's recorded label as the prompt.

    # No robot needed: draw the chunks on a recording that hasn't got them yet, with the model it was made with
    python infer_pi05.py overlay --recording ../recordings/20261228-153000

Pick the checkpoint with --model / --revision:

    (default) notmaxxx/pi05_airpods_manipulation_subtasks_delta @ best      # 4 subtasks, lowest val loss
    --revision step-4500 / step-3000 / step-1500 / main                     # other saves of that run
    --model notmaxxx/pi05_airpods_manipulation_delta                        # old one-sentence model, step 3000
    --model notmaxxx/pi05_airpods_manipulation_delta --revision step-6000   # old model, step 6000
    --model ./checkpoints/step_003000                                       # a local folder

The weights load in bfloat16 by default (about 8.5 GB of VRAM), which fits a 12 GB GPU; pass
--dtype fp32 on a bigger GPU. The checkpoint's own processors do the rest: camera renaming
(top -> base_0_rgb, ...), normalization, and turning predicted deltas back into absolute
joint targets, so what comes out is ready to send to the arms.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from huggingface_hub import hf_hub_download
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.processor import bind_relative_anchor

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_MODEL = "notmaxxx/pi05_airpods_manipulation_subtasks_delta"
DEFAULT_REVISION = "best"   # branch holding the lowest-validation-loss checkpoint of that run
DEFAULT_TASK = "Take the AirPod out of its case and place it on the table"   # the --task used in training

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("mode", choices=["offline", "robot", "overlay"])
ap.add_argument("--model", default=DEFAULT_MODEL, help="Hub repo id or local checkpoint folder")
ap.add_argument("--revision", default=None, help=f"Hub branch, e.g. step-4500 (default for the default model: {DEFAULT_REVISION})")
ap.add_argument("--task", default=None, help="instruction; default: the one the checkpoint was trained with")
ap.add_argument("--planner", choices=["vlm", "off"], default="vlm",
                help="robot, subtask models: 'vlm' (default) lets Claude switch stages; 'off' holds --start-stage")
ap.add_argument("--planner-model", default="claude-opus-5-5")
ap.add_argument("--planner-every", type=float, default=3.0, help="seconds between planner decisions")
ap.add_argument("--planner-confirm", type=int, default=2,
                help="decisions in a row that must agree before the stage changes")
ap.add_argument("--start-stage", type=int, default=None,
                help="stage index to start in; default: the planner looks before the arms move (or 0 with --planner off)")
ap.add_argument("--stop-when-done", action="store_true",
                help="robot: end the run (and glide home) once the planner says the last stage is finished")
ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--attn-layers", default="6-14",
                help="action-expert layers averaged in the attention view (of 0-17), e.g. 6-14, 9, or 17 for the last")
ap.add_argument("--attention", action=argparse.BooleanOptionalAction, default=True,
                help="browser page with the action expert's attention drawn over each camera (attention_viz.py); "
                     "on by default and opens by itself, --no-attention turns it off")
# offline
ap.add_argument("--dataset", default=None, help="default: the dataset the checkpoint was trained on")
ap.add_argument("--samples", type=int, default=5, help="offline: random frames to test from the held-out episodes")
ap.add_argument("--episode", type=int, default=None,
                help="offline: instead of random frames, step through this whole episode (good with --attention)")
ap.add_argument("--stride", type=int, default=10, help="offline --episode: predict every Nth frame")
# robot
ap.add_argument("--duration", type=float, default=0, help="robot: seconds to run (from each start, if restarted with r); "
                "0 (default) runs until q or Ctrl+C")
ap.add_argument("--return-time", type=float, default=3.0,
                help="robot: when stopped, seconds to glide back to the starting pose; 0 holds where it stopped")
ap.add_argument("--release", action="store_true",
                help="robot: turn the motors off at the end (the arms go limp); by default they keep holding")
ap.add_argument("--fps", type=float, default=30, help="robot: control rate (the dataset's rate)")
ap.add_argument("--replan-every", type=int, default=None,
                help="robot: predict a new chunk every N steps instead of every 50 (more attention snapshots and "
                     "a more reactive policy, but one ~0.3 s pause per plan, so the motion gets choppier)")
ap.add_argument("--rtc", action=argparse.BooleanOptionalAction, default=False,
                help="robot: real-time chunking: plan in the background while the arms keep moving, and blend each "
                     "new chunk into the old one (rtc.py). Plans every --replan-every steps, default 25")
ap.add_argument("--record", action="store_true",
                help="robot: film every attempt and log its action chunks to recordings/; when the run ends, draw them on "
                     "the videos, next to other chunks the policy could have picked (run_recorder.py, chunk_overlay.py)")
ap.add_argument("--samples-per-frame", type=int, default=16, help="--record, overlay: how many alternative chunks")
ap.add_argument("--sample-every", type=int, default=15, help="--record, overlay: draw alternatives every N frames")
ap.add_argument("--recording", default=None, help="overlay: a folder in recordings/, or one attempt in it")
ap.add_argument("--dagger", action="store_true",
                help="robot: take over with the leader arms (key b) and record the corrections; see dagger.py")
ap.add_argument("--dagger-dataset", default=None,
                help="local dataset for the corrections (default: HF_USER/DATASET_NAME_dagger from config.env)")
ap.add_argument("--exposure", type=int, default=None,
                help="robot: right wrist camera exposure in 0.1 ms; default: RIGHT_WRIST_EXPOSURE from config.env")
ap.add_argument("--max-step", type=float, default=None,
                help="robot: cap on how far any joint may move per command (motor units); off by default")
args = ap.parse_args()
if args.model == DEFAULT_MODEL and args.revision is None:
    args.revision = DEFAULT_REVISION
if args.samples_per_frame < 2 or args.sample_every < 1:
    sys.exit("--samples-per-frame must be at least 2 and --sample-every at least 1")
if args.mode == "overlay":
    from chunk_overlay import attempts_in
    RECORDED = attempts_in(args.recording) if args.recording else []
    if not RECORDED:
        sys.exit("overlay needs --recording: a folder in recordings/ with at least one finished attempt")
    made_with = json.loads((RECORDED[0] / "meta.json").read_text())
    args.model, args.revision = made_with["model"], made_with["revision"]


def checkpoint_file(name):
    """A file from the checkpoint folder or Hub repo, or None if it isn't there."""
    if os.path.isdir(args.model):
        path = Path(args.model) / name
        return path if path.exists() else None
    try:
        return Path(hf_hub_download(args.model, name, revision=args.revision))
    except Exception:
        return None


def load_policy():
    """Policy + pre/post processors, exactly as saved by train_pi05.py."""
    cfg = PreTrainedConfig.from_pretrained(args.model, revision=args.revision)
    if cfg.type != "pi05":
        sys.exit(f"{args.model} is a '{cfg.type}' policy, not pi05")
    cfg.device = args.device
    cfg.dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    cfg.pretrained_path = args.model

    print(f"loading {args.model}{'@' + args.revision if args.revision else ''} ({args.dtype}, {args.device}) ...")
    t = time.time()
    policy = PI05Policy.from_pretrained(args.model, config=cfg, revision=args.revision)
    policy.to(args.device).eval()
    preprocess, postprocess = make_pre_post_processors(
        cfg, pretrained_path=args.model, pretrained_revision=args.revision,
        preprocessor_overrides={"device_processor": {"device": args.device}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    # Delta policy: hold each chunk's anchor state until the chunk has been played out,
    # instead of re-anchoring queued actions to wherever the arm has moved since.
    delta = bind_relative_anchor(policy, preprocess) is not None
    print(f"loaded in {time.time() - t:.0f}s | actions: {'delta (converted back to absolute)' if delta else 'absolute'}"
          f" | chunk {policy.config.chunk_size}, executes {policy.config.n_action_steps} per plan")
    if args.device.startswith("cuda"):
        print(f"GPU memory: {torch.cuda.memory_allocated() / 2**30:.1f} GB")
    return policy, preprocess, postprocess


info_path = checkpoint_file("train_info.json")
train_info = json.load(open(info_path)) if info_path else {}
TASK = args.task or train_info.get("task_override") or DEFAULT_TASK
# Trained on several per-frame prompts (subtasks) and not overridden with one --task?
STAGES = [] if (args.task or train_info.get("task_override")) else list(train_info.get("dataset_tasks") or [])
STAGES = STAGES if len(STAGES) > 1 else []
if STAGES:
    print("subtask model, stages:\n" + "\n".join(f"  {i}. {s}" for i, s in enumerate(STAGES)))
    if args.start_stage is not None and not 0 <= args.start_stage < len(STAGES):
        sys.exit(f"--start-stage must be 0-{len(STAGES) - 1}")
else:
    print(f"task: {TASK!r}")


def make_viz(policy, preprocess):
    if not args.attention:
        return None
    from attention_viz import AttentionViz
    lo, _, hi = args.attn_layers.partition("-")
    return AttentionViz(policy, preprocess, layers=range(int(lo), int(hi or lo) + 1))


def reset(policy, preprocess, postprocess):
    policy.reset()
    preprocess.reset()
    postprocess.reset()


def draw_overlays(folders, policy, preprocess, postprocess):
    """Draw alternative chunks from the model for each recorded attempt, then make the videos. Ctrl+C skips the rest."""
    from chunk_overlay import sample_attempt
    renders = []
    try:
        for d in folders:
            t = time.time()
            n = sample_attempt(policy, preprocess, postprocess, d, args.samples_per_frame, args.sample_every)
            print(f"{d.name}: {args.samples_per_frame} chunks at each of {n} frames ({time.time() - t:.0f}s)")
            while sum(r.poll() is None for r in renders) >= 3:
                time.sleep(.2)
            # Its own program, not multiprocessing: that would import this file again and start a second robot run.
            renders.append(subprocess.Popen([sys.executable, str(HERE / "chunk_overlay.py"), str(d)],
                                            start_new_session=True))   # Ctrl+C here lets a video under way finish
        for r in renders:
            r.wait()
    except KeyboardInterrupt:
        for r in renders:
            r.wait()
        print(f"skipped the rest. Later:  python pi05_finetune/infer_pi05.py overlay --recording {folders[0].parent}")


# ---------------------------------------------------------------- offline
def run_offline():
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    policy, preprocess, postprocess = load_policy()
    viz = make_viz(policy, preprocess)
    repo = args.dataset or train_info.get("dataset", "notmaxxx/airpods_manipulation")
    revision = train_info.get("dataset_revision", "v3.0")
    episodes = [args.episode] if args.episode is not None else (train_info.get("val_episodes") or [0])
    meta = LeRobotDatasetMetadata(repo, revision=revision)
    # load each sample with its recorded 50-step future, to compare against the prediction
    ds = LeRobotDataset(repo, revision=revision, episodes=episodes,
                        delta_timestamps=resolve_delta_timestamps(policy.config, meta))
    names = meta.features["action"]["names"]
    print(f"dataset {repo}, held-out episodes {episodes} ({len(ds)} frames)")

    rng = np.random.default_rng(0)
    errors = []
    if args.episode is not None:
        held_out = args.episode in (train_info.get("val_episodes") or [])
        print(f"episode {args.episode} ({'held out of training' if held_out else 'WAS IN TRAINING: expect it to look better than reality'})"
              f", every {args.stride}th frame")
        frame_ids = range(0, len(ds), args.stride)
    else:
        frame_ids = sorted(rng.choice(len(ds), size=min(args.samples, len(ds)), replace=False))
    for i in frame_ids:
        item = ds[int(i)]
        batch = {k: v.unsqueeze(0) for k, v in item.items()
                 if isinstance(v, torch.Tensor) and (k.startswith("observation.") and not k.endswith("_is_pad"))}
        for k in meta.camera_keys:
            if batch[k].dtype == torch.uint8:
                batch[k] = batch[k].float() / 255
            if batch[k].ndim == 5:            # (B, T, C, H, W) -> current frame
                batch[k] = batch[k][:, -1]
        if batch["observation.state"].ndim == 3:
            batch["observation.state"] = batch["observation.state"][:, -1]
        batch["task"] = [item["task"] if STAGES else TASK]   # subtask models: the frame's recorded stage
        frames = {k.removeprefix("observation.images."): (batch[k][0].permute(1, 2, 0) * 255).byte().numpy()
                  for k in meta.camera_keys}

        reset(policy, preprocess, postprocess)
        if viz:
            viz.begin()
        t = time.time()
        with torch.no_grad():
            chunk = policy.predict_action_chunk(preprocess(batch))
        if viz:
            viz.show(frames, f"ep {int(item['episode_index'])} · frame {int(item['frame_index'])}"
                             + (f" · stage {STAGES.index(item['task'])}" if STAGES else ""))
        chunk = postprocess(chunk)[0].float().numpy()              # (50, 12) absolute joint targets
        dt = time.time() - t
        truth = item["action"].numpy()                              # (50, 12) recorded
        valid = ~item["action_is_pad"].numpy() if "action_is_pad" in item else np.ones(len(truth), bool)
        err = np.abs(chunk[valid] - truth[valid]).mean(axis=0)
        errors.append(err)
        print(f"frame {int(i):5d} (episode {int(item['episode_index'])})"
              + (f" [{item['task']}]" if STAGES else "") + f" | {dt * 1000:.0f} ms | "
              f"mean |pred - recorded| {err.mean():.2f}, worst joint {names[err.argmax()]} {err.max():.2f}")

    errors = np.mean(errors, axis=0)
    print("\nmean absolute error per joint over the chunk (same units as the dataset):")
    for n, e in zip(names, errors):
        print(f"  {n:28s} {e:6.2f}")
    print("For scale: the first call includes warm-up and is slow; later calls show the real speed.")
    if viz:
        print(f"\nattention viewer still open at {viz.url} : press Ctrl+C to quit")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass


# ---------------------------------------------------------------- robot
def read_config_env():
    """config.env as a dict, via bash so quoting and multi-line values work as in the shell scripts."""
    cfg = REPO_ROOT / "config.env"
    if not cfg.exists():
        sys.exit("Missing config.env: cp config.env.example config.env and edit it.")
    out = subprocess.run(["bash", "-c", f'set -a; source "{cfg}"; env -0'], capture_output=True, check=True).stdout
    return dict(kv.split("=", 1) for kv in out.decode().split("\0") if "=" in kv)


def run_robot():
    import yaml
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from lerobot.policies.utils import build_inference_frame, make_robot_action
    from lerobot.robots.bi_so_follower import BiSOFollower, BiSOFollowerConfig
    from lerobot.robots.so_follower import SOFollowerConfig
    from lerobot.utils.feature_utils import hw_to_dataset_features

    env = read_config_env()
    left, right = env["LEFT_FOLLOWER_PORT"], env["RIGHT_FOLLOWER_PORT"]

    planner = None
    if STAGES and args.planner == "vlm":
        try:
            from stage_planner import StagePlanner
        except ImportError:
            sys.exit("The stage planner needs the Anthropic SDK: pip install anthropic "
                     "(or run with --planner off --start-stage N)")
        log_dir = HERE / "planner_logs"
        log_dir.mkdir(exist_ok=True)
        planner = StagePlanner(STAGES, model=args.planner_model, interval=args.planner_every,
                               confirm=args.planner_confirm, start_stage=args.start_stage or 0,
                               log_path=log_dir / time.strftime("%Y%m%d-%H%M%S.jsonl"))
        problem = planner.check()          # before the 3-minute model load, not after
        if problem:
            sys.exit(f"Stage planner: {problem}. Fix that, or run with --planner off --start-stage N.")

    if args.dagger:
        if not sys.stdin.isatty():
            sys.exit("--dagger reads single keys: run it in a terminal.")
        if args.fps != int(args.fps):
            sys.exit("--dagger needs a whole number for --fps")

    # The followers must be on the 12 V supply (and the leaders on 7.4 V) before anything moves.
    arms = ["left follower", left, "right follower", right]
    if args.dagger:
        arms += ["left leader", env["LEFT_LEADER_PORT"], "right leader", env["RIGHT_LEADER_PORT"]]
    check = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "check_voltage.py"), *arms])
    if check.returncode != 0:
        sys.exit("Voltage check failed: not moving the arms.")

    # Same right wrist camera exposure as the demos (the recording scripts set it the same way).
    exposure = args.exposure if args.exposure is not None else env.get("RIGHT_WRIST_EXPOSURE")
    if exposure:
        if subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "set_exposure.py"), str(exposure)]).returncode != 0:
            sys.exit("Could not set the right wrist camera's exposure: not moving the arms.")

    cameras = {name: OpenCVCameraConfig(**{k: v for k, v in c.items() if k != "type"})
               for name, c in yaml.safe_load(env["CAMERAS"]).items()}
    p_gain = int(env.get("FOLLOWER_P_COEFFICIENT", 16))
    arm = dict(position_p_coefficient=p_gain, max_relative_target=args.max_step,
               disable_torque_on_disconnect=args.release)   # default: keep holding after the script exits
    robot = BiSOFollower(BiSOFollowerConfig(
        id=env["FOLLOWER_ID"], cameras=cameras,
        left_arm_config=SOFollowerConfig(port=left, **arm),
        right_arm_config=SOFollowerConfig(port=right, **arm)))

    dagger = None
    if args.dagger:                        # before the slow model load, so problems show up at once
        from dagger import Dagger
        from lerobot.teleoperators.bi_so_leader import BiSOLeader, BiSOLeaderConfig
        from lerobot.teleoperators.so_leader import SOLeaderConfig
        leader = BiSOLeader(BiSOLeaderConfig(
            id=env["LEADER_ID"], left_arm_config=SOLeaderConfig(port=env["LEFT_LEADER_PORT"]),
            right_arm_config=SOLeaderConfig(port=env["RIGHT_LEADER_PORT"])))
        try:
            dagger = Dagger(leader, {**hw_to_dataset_features(robot.action_features, "action"),
                                     **hw_to_dataset_features(robot.observation_features, "observation")},
                            robot.robot_type, int(args.fps),
                            args.dagger_dataset or f"{env['HF_USER']}/{env['DATASET_NAME']}_dagger",
                            max_episode_s=float(env.get("EPISODE_TIME_S", 120)),
                            num_stages=0 if planner else len(STAGES))
        except (RuntimeError, ValueError) as e:
            sys.exit(f"DAgger: {e}")
        leader.connect()

    policy, preprocess, postprocess = load_policy()
    viz = make_viz(policy, preprocess)
    features = {**hw_to_dataset_features(robot.observation_features, "observation"),
                **hw_to_dataset_features(robot.action_features, "action")}
    if features["action"]["names"] != policy.config.action_feature_names:
        sys.exit(f"robot joints {features['action']['names']} != checkpoint joints {policy.config.action_feature_names}")
    if args.replan_every is not None:
        if not 1 <= args.replan_every <= policy.config.chunk_size:
            sys.exit(f"--replan-every must be 1-{policy.config.chunk_size}")
        policy.config.n_action_steps = args.replan_every   # reset() below sizes the action queue from this
    if args.replan_every and not args.rtc:
        print(f"replanning every {args.replan_every} steps ({args.fps / args.replan_every:.1f} plans/s)")

    robot.connect()
    reset(policy, preprocess, postprocess)
    joints = features["action"]["names"]
    first = robot.get_observation()
    home = {k: first[k] for k in joints}   # starting pose, to glide back to at the end
    cams = list(cameras)
    stage = lambda: planner.current_text if planner else (STAGES[args.start_stage or 0] if STAGES else TASK)
    first_stage = args.start_stage         # the 0-9 keys change args.start_stage; a restart goes back to this

    def planner_look(raw):
        """Let the planner pick the stage before anything moves (unless --start-stage did). False: no answer."""
        if args.start_stage is not None:
            return True
        d = planner.ask({c: raw[c] for c in cams})
        if d is None:
            return False
        planner.current = d["stage"]
        print(f"planner: starting at stage {d['stage']} ({d['latency']:.1f}s) {d['reason']}")
        return True

    if planner:
        if not planner_look(first):
            robot.disconnect()
            sys.exit("Stage planner gave no answer: not moving the arms.")
        planner.update({c: first[c] for c in cams})
        planner.start()
    elif STAGES:
        print(f"planner off: holding stage {args.start_stage or 0} \"{stage()}\"")
    keys = dagger                          # the keys that steer the run (r, q, ...); needs a terminal
    if keys is None and sys.stdin.isatty():
        from run_keys import RunKeys
        keys = RunKeys(num_stages=0 if planner else len(STAGES))
    rec, how_it_ended = None, "end of run"
    if args.record:
        from run_recorder import RunRecorder
        rec = RunRecorder(REPO_ROOT / "recordings" / time.strftime("%Y%m%d-%H%M%S"), joints, cams, args.fps, {
            "model": args.model if not os.path.isdir(args.model) else str(Path(args.model).resolve()),
            "revision": args.revision, "rtc": args.rtc, "replan_every": args.replan_every,
            "chunk_size": policy.config.chunk_size})
        print(f"recording every attempt to {rec.folder}")
    fresh = []                             # without RTC: the chunk select_action just planned, for the recorder
    if rec and not args.rtc:
        predict = policy.predict_action_chunk
        def predict_and_keep(*a, **k):
            fresh[:] = [predict(*a, **k)]
            return fresh[0]
        policy.predict_action_chunk = predict_and_keep
    rtc = None
    if args.rtc:                           # from here on only its thread uses the model
        from rtc import RTC
        rtc = RTC(policy, preprocess, postprocess, features, args.device, args.fps, args.replan_every, viz)
        rtc.warm_up(first, stage())
    limit = f"for {args.duration:.0f}s" if args.duration > 0 else "until you press " + ("q or Ctrl+C" if keys else "Ctrl+C")
    print(f"running {limit} at {args.fps:.0f} fps. Keep a hand near the power switch.")
    viz_label = lambda s, prompt: f"{s:.1f}s" + (f" · stage {STAGES.index(prompt)}" if STAGES else "")
    period = 1 / args.fps
    start = time.perf_counter()
    steps = played = 0                     # played: steps since the policy was last reset
    held = dict(home)                      # last command sent to the followers
    try:
        if keys:
            keys.start()
        while args.duration <= 0 or time.perf_counter() - start < args.duration:
            t = time.perf_counter()
            raw = robot.get_observation()
            if planner and not (keys and keys.waiting):   # no questions while the scene is being reset
                planner.update({c: raw[c] for c in cams})
                if args.stop_when_done and planner.complete:
                    print("planner says the task is done: stopping")
                    break
            if keys:
                what, value = keys.step(raw, held, stage())
                if what == "quit":
                    how_it_ended = "q"
                    break
                if what == "send":         # you are driving, or the arms hold
                    held = robot.send_action(value)
                    keys.record(raw, held)
                    if keys.waiting:
                        start = time.perf_counter()   # the next run's clock starts when the policy does
                    time.sleep(max(0.0, period - (time.perf_counter() - t)))
                    continue
                if what == "home":
                    if rec:
                        rec.end("r")
                    if not glide(robot, home, args.return_time or 3.0, args.fps):
                        break              # Ctrl+C on the way: quit
                    held, steps = dict(home), 0
                    args.start_stage = first_stage
                    if planner:
                        planner.restart(first_stage or 0)
                    keys.arrived(f' (stage {first_stage or 0}: "{stage()}")' if STAGES and not planner else "")
                    continue
                if what == "start" and planner and not planner_look(raw):
                    print("stage planner gave no answer: not moving the arms")
                    keys.arrived()
                    continue
                if what == "stage":
                    args.start_stage = value
                    print(f"stage {value}: {stage()}")
                if what != "policy":       # plan afresh, from where the arms are now
                    if rec:
                        rec.cut()
                    played = 0
                    if rtc:
                        rtc.reset()
                    else:
                        reset(policy, preprocess, postprocess)
                    continue
            prompt, new_plan = stage(), None
            if rtc:
                played = rtc.played
                action, started = rtc.step(raw, prompt, t)   # None: no plan is ready yet, hold
                if viz and started:
                    seen, maps, planned_for = started
                    viz.show({cam: seen[cam] for cam in viz.cams if cam in seen}, viz_label(t - start, planned_for),
                             maps=maps, when=t)
                if rec and started:
                    new_plan = rtc.playing
            else:
                obs = build_inference_frame(raw, torch.device(args.device), features, task=prompt)
                if viz and policy.count_queued_actions() == 0:   # a new chunk is about to be planned
                    viz.begin(t)
                with torch.no_grad():
                    action = postprocess(policy.select_action(preprocess(obs)))
                if viz and viz.has_new():
                    viz.show({cam: raw[cam] for cam in viz.cams if cam in raw}, viz_label(t - start, prompt))
                if fresh:
                    new_plan = postprocess(fresh.pop())[0].float().cpu().numpy(), played
            held = robot.send_action(held if action is None else make_robot_action(action, features))
            if rec:
                rec.frame(raw, held, prompt, played, new_plan)
            if not rtc:
                played += 1
            if viz and steps % 2 == 0:   # video between plans, at half the control rate
                viz.frame({cam: raw[cam] for cam in viz.cams if cam in raw}, t)
            steps += 1
            if steps % int(args.fps * 5) == 0:
                print(f"{time.perf_counter() - start:5.1f}s | {steps} steps" + (f" | stage: {prompt}" if STAGES else "")
                      + (f" | {rtc.stats()}" if rtc else ""))
            time.sleep(max(0.0, period - (time.perf_counter() - t)))
    except KeyboardInterrupt:
        how_it_ended = "ctrl-c"
        print("stopped")
    finally:
        if planner:
            planner.stop()
            print(f"planner log: {planner._log.name if planner._log else '-'}")
        try:
            if keys:
                keys.close()
            if rtc:
                rtc.close()
            if args.return_time > 0:
                glide(robot, home, args.return_time, args.fps)
        finally:
            robot.disconnect()
            recorded = rec.close(how_it_ended) if rec else []
            print("motors off: the arms are limp" if args.release else
                  "the arms keep holding their pose; switch off the 12 V supply once they're resting")
            if recorded:
                print("drawing the action chunks on the videos (Ctrl+C skips it; it can be done later)...")
                if viz:
                    for hook in viz._hook_handles:     # the page stays, without attention for these extra chunks
                        hook.remove()
                draw_overlays(recorded, policy, preprocess, postprocess)
            if viz:
                print(f"attention viewer still open at {viz.url} : press Ctrl+C to quit")
                try:
                    while True:
                        time.sleep(1)
                except KeyboardInterrupt:
                    pass


def glide(robot, target, seconds, fps):
    """Move the arms in a straight line (in joint space) to `target` over `seconds`. Ctrl+C stops it where it is.
    True if it got there."""
    print(f"gliding back to the starting pose over {seconds:.0f}s (Ctrl+C to stop here)...")
    now = robot.get_observation()
    start = {k: now[k] for k in target}
    n = max(1, int(seconds * fps))
    try:
        for i in range(1, n + 1):
            a = i / n
            a = a * a * (3 - 2 * a)   # ease in and out
            robot.send_action({k: start[k] + (target[k] - start[k]) * a for k in target})
            time.sleep(1 / fps)
    except KeyboardInterrupt:
        print("glide stopped: holding here")
        return False
    return True


if args.mode == "offline":
    run_offline()
elif args.mode == "overlay":
    draw_overlays(RECORDED, *load_policy())
else:
    run_robot()
