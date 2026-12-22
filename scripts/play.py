"""Script to play RL agent with RSL-RL."""

import os
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.os import get_wandb_checkpoint_path
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer


@dataclass(frozen=True)
class PlayConfig:
  agent: Literal["zero", "random", "trained"] = "trained"
  terrain_encoder: Literal["flat_mlp", "cnn", "cnn_spatial"] | None = None
  history_length: int | None = None
  terrain_type: str | None = None
  """MultiTerrain patch name; None randomizes types on reset."""
  terrain_level: int | None = None
  """MultiTerrain generator difficulty row, from 0 to num_rows-1."""
  terrain_profile: Literal["train", "test"] = "train"
  registry_name: str | None = None
  wandb_run_path: str | None = None
  wandb_checkpoint_name: str | None = None
  """Optional checkpoint name within a W&B run to load."""
  checkpoint_file: str | None = None
  motion_file: str | None = None
  num_envs: int | None = None
  device: str | None = None
  video: bool = False
  video_length: int = 200
  video_height: int | None = None
  video_width: int | None = None
  camera: int | str | None = None
  viewer: Literal["auto", "native", "viser"] = "auto"
  no_terminations: bool = False
  """Disable all termination conditions for viewing motions with dummy agents."""

  # Internal flag used by demo script.
  _demo_mode: tyro.conf.Suppress[bool] = False


def run_play(task_id: str, cfg: PlayConfig):
  configure_torch_backends()

  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)

  # MultiTerrain teacher checkpoints use one standard deployment shape. Apply
  # these defaults only to MultiTerrain tasks; Flat/Rough/Mimic keep the
  # generic play.py defaults and their existing CLI behavior.
  if "MultiTerrain" in task_id:
    cfg = replace(
      cfg,
      terrain_encoder=cfg.terrain_encoder or "cnn",
      history_length=cfg.history_length or 5,
      viewer="native" if cfg.viewer == "auto" else cfg.viewer,
    )
    print(
      "[MultiTerrain defaults] encoder=cnn history=5 "
      "terrain=reset-random viewer=native"
    )

  terrain_sampling = (
    env_cfg.events.get("randomize_terrain") if "MultiTerrain" in task_id else None
  )
  if terrain_sampling is not None:
    if cfg.terrain_profile == "test":
      if task_id.endswith("Unseen"):
        raise ValueError("Unseen already has a separate held-out terrain set")
      from src.tasks.velocity.config.g1_23dof_multiterrain.terrain_cfg import (
        multiterrain_train_cfg,
      )

      env_cfg.scene.terrain.terrain_generator = multiterrain_train_cfg(
        seed=2026, test=True
      )
    terrain_sampling.params.update(
      terrain_type=cfg.terrain_type,
      terrain_level=cfg.terrain_level,
    )
    if cfg.terrain_type is not None:
      generator = env_cfg.scene.terrain.terrain_generator
      if cfg.terrain_type not in generator.sub_terrains:
        raise ValueError(
          f"Unknown terrain type {cfg.terrain_type!r}; "
          f"choose {tuple(generator.sub_terrains)}"
        )
      # Keep the grid, filling each column with the requested terrain instead
      # of forcing all robots onto a single column's spawn origin.
      generator.sub_terrains = {
        cfg.terrain_type: generator.sub_terrains[cfg.terrain_type]
      }
    level_display = (
      cfg.terrain_level if cfg.terrain_level is not None else "random"
    )
    print(
      f"[MultiTerrain] profile={cfg.terrain_profile} "
      f"type={cfg.terrain_type or 'random'} "
      f"level={level_display}; "
      "velocity commands use the G1-23DoF Rough play configuration"
    )
  elif (
    cfg.terrain_type is not None
    or cfg.terrain_level is not None
    or cfg.terrain_profile != "train"
  ):
    raise ValueError("terrain-type/terrain-level/terrain-profile require MultiTerrain")

  if cfg.history_length is not None or cfg.terrain_encoder is not None:
    if "terrain_scan" not in env_cfg.observations:
      raise ValueError(
        "terrain_encoder/history_length overrides require a MultiTerrain task"
      )
    from src.tasks.velocity.config.g1_23dof_multiterrain.policy_cfg import (
      set_proprio_history,
      set_terrain_encoder,
    )

    if cfg.history_length is not None:
      set_proprio_history(env_cfg, cfg.history_length)
    set_terrain_encoder(
      agent_cfg,
      cfg.terrain_encoder or agent_cfg.actor.cnn_cfg["encoder_type"],
      history_length=cfg.history_length
      or getattr(env_cfg, "proprio_history_length", 1),
    )

  DUMMY_MODE = cfg.agent in {"zero", "random"}
  TRAINED_MODE = not DUMMY_MODE

  # Disable terminations if requested (useful for viewing motions).
  if cfg.no_terminations:
    env_cfg.terminations = {}
    print("[INFO]: Terminations disabled")

  # Check if this is a tracking task by checking for motion command.
  is_tracking_task = "motion" in env_cfg.commands and isinstance(
    env_cfg.commands["motion"], MotionCommandCfg
  )

  if is_tracking_task and cfg._demo_mode:
    # Demo mode: use uniform sampling to see more diversity with num_envs > 1.
    motion_cmd = env_cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.sampling_mode = "uniform"

  if is_tracking_task:
    motion_cmd = env_cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)

    # Check for local motion file first (works for both dummy and trained modes).
    if cfg.motion_file is not None:
      if not Path(cfg.motion_file).exists():
        raise FileNotFoundError(f"Motion file not found: {cfg.motion_file}")
      print(f"[INFO]: Using local motion file: {cfg.motion_file}")
      motion_cmd.motion_file = cfg.motion_file
    elif DUMMY_MODE:
      if not cfg.registry_name:
        raise ValueError(
          "Tracking tasks require either:\n"
          "  --motion-file /path/to/motion.npz (local file)\n"
          "  --registry-name your-org/motions/motion-name (download from WandB)"
        )
  log_dir: Path | None = None
  resume_path: Path | None = None
  if TRAINED_MODE:
    log_root_path = (Path("logs") / "rsl_rl" / agent_cfg.experiment_name).resolve()
    if cfg.checkpoint_file is not None:
      resume_path = Path(cfg.checkpoint_file)
      if not resume_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {resume_path}")
      print(f"[INFO]: Loading checkpoint: {resume_path.name}")
    else:
      if cfg.wandb_run_path is None:
        raise ValueError(
          "`wandb_run_path` is required when `checkpoint_file` is not provided."
        )
      resume_path, was_cached = get_wandb_checkpoint_path(
        log_root_path, Path(cfg.wandb_run_path)
      )
      # Extract run_id and checkpoint name from path for display.
      run_id = resume_path.parent.name
      checkpoint_name = resume_path.name
      cached_str = "cached" if was_cached else "downloaded"
      print(
        f"[INFO]: Loading checkpoint: {checkpoint_name} (run: {run_id}, {cached_str})"
      )
    log_dir = resume_path.parent

  if cfg.num_envs is not None:
    env_cfg.scene.num_envs = cfg.num_envs
  if cfg.video_height is not None:
    env_cfg.viewer.height = cfg.video_height
  if cfg.video_width is not None:
    env_cfg.viewer.width = cfg.video_width

  render_mode = "rgb_array" if (TRAINED_MODE and cfg.video) else None
  if cfg.video and DUMMY_MODE:
    print(
      "[WARN] Video recording with dummy agents is disabled (no checkpoint/log_dir)."
    )
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)

  if TRAINED_MODE and cfg.video:
    print("[INFO] Recording videos during play")
    assert log_dir is not None  # log_dir is set in TRAINED_MODE block
    env = VideoRecorder(
      env,
      video_folder=log_dir / "videos" / "play",
      step_trigger=lambda step: step == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )

  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  if DUMMY_MODE:
    action_shape: tuple[int, ...] = env.unwrapped.action_space.shape
    if cfg.agent == "zero":

      class PolicyZero:
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return torch.zeros(action_shape, device=env.unwrapped.device)

      policy = PolicyZero()
    else:

      class PolicyRandom:
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return 2 * torch.rand(action_shape, device=env.unwrapped.device) - 1

      policy = PolicyRandom()
  else:
    runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(
      str(resume_path), load_cfg={"actor": True}, strict=True, map_location=device
    )
    policy = runner.get_inference_policy(device=device)

  # Handle "auto" viewer selection.
  if cfg.viewer == "auto":
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    resolved_viewer = "native" if has_display else "viser"
    del has_display
  else:
    resolved_viewer = cfg.viewer

  if resolved_viewer == "native":
    NativeMujocoViewer(env, policy).run()
  elif resolved_viewer == "viser":
    ViserPlayViewer(env, policy).run()
  else:
    raise RuntimeError(f"Unsupported viewer backend: {resolved_viewer}")

  env.close()


def main():
  # Parse first argument to choose the task.
  # Import tasks to populate the registry.
  import mjlab.tasks

  import src.tasks  # noqa: F401

  all_tasks = list_tasks()
  # Keep the task positional argument backwards compatible, but make the
  # common MultiTerrain test command concise: when the first token is an
  # option, default to the trained MultiTerrain play task. ``--checkpoint``
  # is accepted as a short alias for the dataclass field ``--checkpoint-file``.
  cli_args = list(sys.argv[1:])
  default_task = "Unitree-G1-23Dof-MultiTerrain-Play"
  if not cli_args or cli_args[0].startswith("-"):
    chosen_task = default_task
    remaining_args = cli_args
  else:
    chosen_task, remaining_args = tyro.cli(
      tyro.extras.literal_type_from_choices(all_tasks),
      add_help=False,
      args=cli_args,
      return_unknown_args=True,
      config=mjlab.TYRO_FLAGS,
    )
  remaining_args = [
    "--checkpoint-file" if arg == "--checkpoint" else arg
    for arg in remaining_args
  ]

  # Parse the rest of the arguments + allow overriding env_cfg and agent_cfg.
  agent_cfg = load_rl_cfg(chosen_task)

  play_defaults = PlayConfig()
  if "MultiTerrain" in chosen_task:
    play_defaults = replace(
      play_defaults,
      terrain_encoder="cnn",
      history_length=5,
      viewer="native",
    )

  args = tyro.cli(
    PlayConfig,
    args=remaining_args,
    default=play_defaults,
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  del remaining_args, agent_cfg

  run_play(chosen_task, args)


if __name__ == "__main__":
  main()
