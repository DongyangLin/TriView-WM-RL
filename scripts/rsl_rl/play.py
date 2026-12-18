# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import pathlib

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip


def _append_local_isaac_asset_root_kit_args(args_cli):
    local_asset_root = pathlib.Path(
        os.environ.get(
            "UNITREE_ISAAC_ASSET_ROOT",
            "/opt/ci/ws0001/ws_build_0001/isaac_assets_local/Assets/Isaac/5.1",
        )
    )
    if not local_asset_root.exists():
        return

    root = str(local_asset_root)
    local_asset_root_args = [
        f"--/persistent/isaac/asset_root/default={root}",
        f"--/persistent/isaac/asset_root/cloud={root}",
        f"--/persistent/isaac/asset_root/nvidia={root}",
    ]
    args_cli.kit_args = " ".join([args_cli.kit_args or "", *local_asset_root_args]).strip()


# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument(
    "--video", action="store_true", default=False, help="Record videos during training."
)
parser.add_argument(
    "--video_length", type=int, default=200, help="Length of the recorded video (in steps)."
)
parser.add_argument(
    "--follow-camera",
    action="store_true",
    default=False,
    help="Keep the configured asset-root viewport camera tracking while recording video.",
)
parser.add_argument(
    "--disable_fabric",
    action="store_true",
    default=False,
    help="Disable fabric and use USD I/O operations.",
)
parser.add_argument(
    "--num_envs", type=int, default=None, help="Number of environments to simulate."
)
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument(
    "--real-time", action="store_true", default=False, help="Run in real-time, if possible."
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

_append_local_isaac_asset_root_kit_args(args_cli)

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import time
import torch

from rsl_rl.runners import (
    OnPolicyRunner,
    PerceptiveSonicTeacherOnPolicyRunner,
)

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlVecEnvWrapper,
    export_policy_as_jit,
    export_policy_as_onnx,
)
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
from isaaclab_tasks.utils import get_checkpoint_path

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg


def _build_runner(env, agent_cfg: RslRlOnPolicyRunnerCfg, log_dir: str | None):
    runner_cls = {
        "OnPolicyRunner": OnPolicyRunner,
        "PerceptiveSonicTeacherOnPolicyRunner": PerceptiveSonicTeacherOnPolicyRunner,
    }.get(agent_cfg.class_name)
    if runner_cls is None:
        raise ValueError(
            f"Unsupported runner class_name={agent_cfg.class_name!r}. "
            "Expected one of: OnPolicyRunner, PerceptiveSonicTeacherOnPolicyRunner, "
        )
    return runner_cls(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)


def _detach_viewport_camera_tracking(env) -> None:
    """Stop Isaac Lab from rewriting the viewport camera every render frame.

    ``ViewportCameraController`` keeps a post-update callback that re-applies
    eye/lookat when follow mode is ``asset_root`` / ``asset_body``. Even in
    ``world``/``env`` mode the subscription can interfere with mouse orbit.
    Play only needs the initial pose from ``ViewerCfg``.
    """
    base = env.unwrapped if hasattr(env, "unwrapped") else env
    vcc = getattr(base, "viewport_camera_controller", None)
    if vcc is None:
        return
    handle = getattr(vcc, "_viewport_camera_update_handle", None)
    if handle is not None:
        handle.unsubscribe()
        vcc._viewport_camera_update_handle = None
        print("[INFO] Detached viewport camera tracking (free mouse orbit).")


def main():
    """Play with RSL-RL agent."""
    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric,
        entry_point_key="play_env_cfg_entry_point",
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", args_cli.task)
        if not resume_path:
            print(
                "[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task."
            )
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(
            log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint
        )

    log_dir = os.path.dirname(resume_path)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # Detach Isaac Lab's per-frame viewport tracker so RMB/MMB orbit works like
    # vanilla Isaac Sim. Initial eye/lookat still come from env ViewerCfg.
    if not (args_cli.video and args_cli.follow_camera):
        _detach_viewport_camera_tracking(env)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    runner = _build_runner(env, agent_cfg, log_dir=None)
    runner.load(resume_path)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # extract the neural network module
    # we do this in a try-except to maintain backwards compatibility.
    try:
        # version 2.3 onwards
        policy_nn = runner.alg.policy
    except AttributeError:
        # version 2.2 and below
        policy_nn = runner.alg.actor_critic

    # extract the normalizer
    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer
    else:
        normalizer = None

    # export policy to onnx/jit (standard ActorCritic only; Teacher uses Δh+SONIC decode)
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    try:
        export_policy_as_jit(
            policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt"
        )
        export_policy_as_onnx(
            policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx"
        )
    except (ValueError, AttributeError, RuntimeError) as exc:
        print(f"[WARN] Skipping JIT/ONNX export for this policy ({exc}). Continuing play.")

    dt = env.unwrapped.step_dt

    # reset environment
    # Current Isaac Lab wrapper returns a TensorDict; convert to the policy tensor
    # expected by this project's rsl-rl inference policy.
    obs, extras = runner._get_observations(env)
    obs, extras = runner._split_observation_groups(obs, extras)
    obs = runner._prepare_rollout_obs(obs, extras)
    timestep = 0
    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        if args_cli.video and args_cli.follow_camera:
            base = env.unwrapped
            viewer_cfg = base.cfg.viewer
            if viewer_cfg.origin_type == "asset_root" and viewer_cfg.asset_name is not None:
                base.viewport_camera_controller.update_view_to_asset_root(viewer_cfg.asset_name)
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping (Teacher: joints via Δh decode; others: policy actions)
            actions = policy(obs)
            # env stepping
            obs, _, _, extras = env.step(actions)
            obs, extras = runner._split_observation_groups(obs, extras)
            obs = runner._prepare_rollout_obs(obs, extras)
        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
