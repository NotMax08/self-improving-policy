"""Record teleoperated episodes with single keys, saved locally (no upload).

Keys:
    b   start recording an episode
    n   stop recording (the episode is kept)
    m   delete the latest episode (the one in progress, or the one you just stopped)
    q   quit, saving the latest episode (even one still recording)
    Ctrl+C  quit, saving the latest stopped episode but dropping one still recording

The arms are teleoperated the whole time, recording or not, so you can set up
and reset the scene between episodes.

How "delete" works: a stopped episode stays in memory until you press b again
(or quit), and only then is it written to disk. That is why m can only undo the
most recent episode. Episodes already written stay; remove them later with
`lerobot-edit-dataset --operation.type=delete_episodes`.

If the dataset folder already exists locally, new episodes are added to it.
Run it through scripts/05b_record_keys.sh, which checks motor voltage first and
passes the robot, teleop and dataset settings from config.env.
"""

import logging
from pathlib import Path

from lerobot.configs import parser
from lerobot.datasets import (
    LeRobotDataset,
    VideoEncodingManager,
    aggregate_pipeline_dataset_features,
    create_initial_features,
)
from lerobot.common.control_utils import sanity_check_dataset_robot_compatibility
from lerobot.processor import make_default_processors, make_default_teleop_action_processor
from lerobot.robots import make_robot_from_config
from lerobot.scripts.lerobot_record import RecordConfig, record_loop  # also registers robot/teleop types
from lerobot.teleoperators import make_teleoperator_from_config
from lerobot.utils.constants import HF_LEROBOT_HOME
from lerobot.utils.feature_utils import combine_feature_dicts
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.keyboard_input import create_key_listener
from lerobot.utils.utils import init_logging, log_say
from lerobot.utils.visualization_utils import init_visualization, shutdown_visualization

KEYS_HELP = "b = record, n = stop, m = delete latest, q = quit"


def open_dataset(cfg: RecordConfig, robot, features) -> LeRobotDataset:
    root = Path(cfg.dataset.root) if cfg.dataset.root else HF_LEROBOT_HOME / cfg.dataset.repo_id
    num_cameras = len(getattr(robot, "cameras", {}))
    writer_args = dict(
        batch_encoding_size=cfg.dataset.video_encoding_batch_size,
        rgb_encoder=cfg.dataset.rgb_encoder,
        depth_encoder=cfg.dataset.depth_encoder,
        encoder_threads=cfg.dataset.encoder_threads,
        streaming_encoding=cfg.dataset.streaming_encoding,
        encoder_queue_maxsize=cfg.dataset.encoder_queue_maxsize,
        image_writer_processes=cfg.dataset.num_image_writer_processes,
        image_writer_threads=cfg.dataset.num_image_writer_threads_per_camera * num_cameras,
    )
    if (root / "meta" / "info.json").exists():
        dataset = LeRobotDataset.resume(cfg.dataset.repo_id, root=root, **writer_args)
        sanity_check_dataset_robot_compatibility(dataset, robot, cfg.dataset.fps, features)
        print(f"Adding to existing dataset at {root} ({dataset.num_episodes} episodes so far).")
    else:
        dataset = LeRobotDataset.create(
            cfg.dataset.repo_id,
            cfg.dataset.fps,
            root=root,
            robot_type=robot.robot_type,
            features=features,
            use_videos=cfg.dataset.video,
            **writer_args,
        )
        print(f"Created new dataset at {root}.")
    return dataset


@parser.wrap()
def main(cfg: RecordConfig) -> None:
    init_logging()
    if cfg.display_data:
        init_visualization(cfg.display_mode, session_name="recording", ip=cfg.display_ip, port=cfg.display_port)

    robot = make_robot_from_config(cfg.robot)
    teleop = make_teleoperator_from_config(cfg.teleop, arm_action_prefix=getattr(robot, "arm_action_prefix", ""))
    teleop_proc, robot_proc, obs_proc = make_default_processors()
    teleop_proc = make_default_teleop_action_processor(teleop, robot, teleop_proc)
    features = combine_feature_dicts(
        aggregate_pipeline_dataset_features(
            pipeline=teleop_proc,
            initial_features=create_initial_features(action=robot.action_features),
            use_videos=cfg.dataset.video,
        ),
        aggregate_pipeline_dataset_features(
            pipeline=obs_proc,
            initial_features=create_initial_features(observation=robot.observation_features),
            use_videos=cfg.dataset.video,
        ),
    )

    # The key listener runs on its own thread. It only sets a command and asks the
    # running control loop to exit; the main thread then acts on the command.
    # Accepting a command switches to "busy" at once, so keys pressed while an
    # episode is being saved or deleted are ignored instead of misread.
    state = {"mode": "busy"}
    events = {"exit_early": False, "cmd": None}

    def on_key(name: str) -> None:
        key = name.lower()
        mode = state["mode"]
        if mode == "busy":
            if key in ("b", "n", "m", "q", "esc"):
                print(f"(busy, '{key}' ignored: wait for the next prompt)")
            return
        if key in ("q", "esc"):
            cmd = "quit"
        elif mode == "idle" and key == "b":
            cmd = "start"
        elif mode == "idle" and key == "m":
            cmd = "delete"
        elif mode == "recording" and key == "n":
            cmd = "stop"
        elif mode == "recording" and key == "m":
            cmd = "discard"
        else:
            return
        state["mode"] = "busy"
        events["cmd"] = cmd
        events["exit_early"] = True

    def run_phase(record: bool) -> str | None:
        """Teleoperate until a key command arrives (or the episode time limit, when recording)."""
        events["cmd"], events["exit_early"] = None, False
        state["mode"] = "recording" if record else "idle"
        record_loop(
            robot=robot,
            events=events,
            fps=cfg.dataset.fps,
            teleop_action_processor=teleop_proc,
            robot_action_processor=robot_proc,
            robot_observation_processor=obs_proc,
            teleop=teleop,
            dataset=dataset if record else None,
            control_time_s=cfg.dataset.episode_time_s if record else float("inf"),
            single_task=cfg.dataset.single_task,
            display_data=cfg.display_data,
            display_mode=cfg.display_mode,
        )
        state["mode"] = "busy"  # also covers the episode time limit, where no key was pressed
        return events["cmd"]

    dataset = None
    listener = None
    pending = False  # a stopped episode that is still in memory, not yet on disk
    recording = False
    saved_this_session = 0

    def save_pending() -> None:
        nonlocal pending, saved_this_session
        dataset.save_episode()
        pending = False
        saved_this_session += 1
        print(f"Saved. Dataset now has {dataset.num_episodes} episodes.")

    def command_loop() -> None:
        nonlocal pending, recording
        print(f"\nReady. Teleoperating. {KEYS_HELP}\n")
        while True:
            cmd = run_phase(record=False)
            if cmd == "quit":
                return
            if cmd == "delete":
                if pending:
                    dataset.clear_episode_buffer()
                    pending = False
                    log_say("Deleted", cfg.play_sounds)
                    print("Deleted the latest episode.")
                else:
                    print("Nothing to delete: earlier episodes are already saved to disk.")
                continue
            if cmd != "start":
                continue

            if pending:
                save_pending()
            log_say("Recording", cfg.play_sounds)
            print(f"RECORDING episode {dataset.num_episodes}  (n = stop, m = delete)")
            recording = True
            cmd = run_phase(record=True)
            recording = False
            if cmd == "discard":
                dataset.clear_episode_buffer()
                log_say("Deleted", cfg.play_sounds)
                print("Deleted the episode in progress.")
                continue
            if not dataset.has_pending_frames():
                print("Episode was empty, nothing kept.")
                continue
            pending = True
            if cmd is None:
                print(f"Hit the {cfg.dataset.episode_time_s}s limit, stopped.")
            log_say("Stopped", cfg.play_sounds)
            print("Stopped. Press m to delete it, or b to keep it and record the next one.")
            if cmd == "quit":
                return

    try:
        dataset = open_dataset(cfg, robot, features)
        teleop.connect()  # leader first, so the follower is not left idle during teleop init
        robot.connect()
        listener = create_key_listener(on_key, controls_help=KEYS_HELP)
        if listener is None:
            raise RuntimeError("No keyboard input available. Run this from an interactive terminal.")

        # Leaving this block finalizes the dataset, so the last episode must be
        # saved (or dropped) inside it.
        with VideoEncodingManager(dataset):
            try:
                command_loop()
            except KeyboardInterrupt:
                print("\nCtrl+C")
            if recording:
                dataset.clear_episode_buffer()  # Ctrl+C mid-episode: drop the partial episode
                print("Dropped the unfinished episode.")
            elif pending:
                save_pending()
    finally:
        if dataset is not None:
            dataset.finalize()
        if robot.is_connected:
            robot.disconnect()
        if teleop.is_connected:
            teleop.disconnect()
        if listener is not None:
            listener.stop()
        if cfg.display_data:
            shutdown_visualization(cfg.display_mode)
        if dataset is not None:
            print(f"\nDone. Saved {saved_this_session} episodes this session, "
                  f"{dataset.num_episodes} in total, at {dataset.root}.")
            print("Upload with:  ./scripts/05c_upload.sh")
        logging.info("Exiting")


if __name__ == "__main__":
    register_third_party_plugins()
    main()
