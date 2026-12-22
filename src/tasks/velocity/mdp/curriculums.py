from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, TypedDict, cast

import torch
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .velocity_command import UniformVelocityCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_SCENE_CFG = SceneEntityCfg("robot")


class VelocityStage(TypedDict):
  step: int
  lin_vel_x: tuple[float, float] | None
  lin_vel_y: tuple[float, float] | None
  ang_vel_z: tuple[float, float] | None


class RewardWeightStage(TypedDict):
  step: int
  weight: float


class AdaptiveVelocityCurriculum:
  """Adjust velocity command ranges from episode-level tracking quality."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    self.command_name = cfg.params["command_name"]
    self.min_level = int(cfg.params.get("min_level", 0))
    self.max_level = int(cfg.params.get("max_level", 5))
    self.level = self.min_level
    self.window = deque(maxlen=int(cfg.params.get("window_size", 128)))
    self.min_episodes = int(cfg.params.get("min_episodes", 32))
    self.update_interval = int(cfg.params.get("update_interval", 32))
    self.update_count = 0
    self._episodes_since_update = 0
    self._last_quality = 0.0
    self._last_success_rate = 0.0
    self._env = env
    self._apply_range()
    env.velocity_command_curriculum = self

  def _apply_range(self) -> None:
    command_term = self._env.command_manager.get_term(self.command_name)
    assert command_term is not None
    command_cfg = cast(UniformVelocityCommandCfg, command_term.cfg)
    fraction = (self.level - self.min_level) / max(
      1, self.max_level - self.min_level
    )
    x_min = -0.5 - 0.5 * fraction
    x_max = 1.0 + 1.0 * fraction
    y_abs = 0.5 + 0.5 * fraction
    z_abs = 0.5 + 0.5 * fraction
    command_cfg.ranges.lin_vel_x = (x_min, x_max)
    command_cfg.ranges.lin_vel_y = (-y_abs, y_abs)
    command_cfg.ranges.ang_vel_z = (-z_abs, z_abs)

  def __call__(self, env, env_ids, **kwargs):
    del kwargs
    all_ids = torch.arange(env.num_envs, device=env.device)
    ids = env_ids if isinstance(env_ids, torch.Tensor) else all_ids[env_ids]
    command_term = env.command_manager.get_term(self.command_name)
    assert command_term is not None
    episode_steps = env.episode_length_buf[ids].clamp(min=1)
    max_command_steps = (
      command_term.cfg.resampling_time_range[1] / env.step_dt
    )
    error_xy = (
      command_term.metrics["error_vel_xy"][ids] * max_command_steps / episode_steps
    )
    error_yaw = (
      command_term.metrics["error_vel_yaw"][ids] * max_command_steps / episode_steps
    )
    terminated = env.termination_manager.terminated[ids]
    if ids.numel() and env.common_step_counter > 0:
      quality = 0.5 * torch.exp(-error_xy / 1.5).mean().item() + 0.5 * torch.exp(
        -error_yaw / 1.5
      ).mean().item()
      successful = (error_xy < 1.2) & (error_yaw < 2.0) & ~terminated
      if hasattr(command_term, "tracking_ok"):
        successful = command_term.tracking_ok[ids]
      elif hasattr(command_term, "success"):
        successful = command_term.success[ids]
      self.window.extend(successful.cpu().tolist())
      self._episodes_since_update += int(ids.numel())
      self._last_quality = quality
      if (
        len(self.window) >= self.min_episodes
        and self._episodes_since_update >= self.update_interval
      ):
        self._last_success_rate = sum(self.window) / len(self.window)
        if self._last_success_rate >= 0.75:
          self.level = min(self.max_level, self.level + 1)
        elif self._last_success_rate <= 0.45:
          self.level = max(self.min_level, self.level - 1)
        self._episodes_since_update = 0
        self.update_count += 1
        self._apply_range()
    command_cfg = cast(UniformVelocityCommandCfg, command_term.cfg)
    return {
      "level": float(self.level),
      "quality": self._last_quality,
      "success_rate": self._last_success_rate,
      "updates": float(self.update_count),
      "lin_vel_x_min": command_cfg.ranges.lin_vel_x[0],
      "lin_vel_x_max": command_cfg.ranges.lin_vel_x[1],
      "lin_vel_y_abs": command_cfg.ranges.lin_vel_y[1],
      "ang_vel_z_abs": command_cfg.ranges.ang_vel_z[1],
    }

  def state_dict(self):
    return {
      "version": 1,
      "tracking_only": hasattr(self._env.command_manager.get_term(self.command_name), "tracking_ok"),
      "level": self.level,
      "window": list(self.window),
      "episodes_since_update": self._episodes_since_update,
      "update_count": self.update_count,
      "last_quality": self._last_quality,
      "last_success_rate": self._last_success_rate,
    }

  def load_state_dict(self, state):
    if state.get("version") != 1:
      raise ValueError("Unsupported velocity command curriculum checkpoint")
    self.level = min(self.max_level, max(self.min_level, int(state["level"])))
    self.window.clear()
    self.window.extend(bool(value) for value in state["window"])
    self._episodes_since_update = int(state["episodes_since_update"])
    self.update_count = int(state["update_count"])
    if not state.get("tracking_only") and hasattr(
      self._env.command_manager.get_term(self.command_name), "tracking_ok"
    ):
      self.window.clear()
      self._episodes_since_update = 0
    self._last_quality = float(state["last_quality"])
    self._last_success_rate = float(state["last_success_rate"])
    self._apply_range()


def terrain_levels_vel(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]

  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  command = env.command_manager.get_command(command_name)
  assert command is not None

  # Compute the distance the robot walked.
  distance = torch.norm(
    asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1
  )

  # Robots that walked far enough progress to harder terrains.
  move_up = distance > terrain_generator.size[0] / 2

  # Robots that walked less than half of their required distance go to simpler
  # terrains.
  move_down = (
    distance < torch.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
  )
  move_down *= ~move_up

  # Update terrain levels.
  terrain.update_env_origins(env_ids, move_up, move_down)

  return torch.mean(terrain.terrain_levels.float())


def commands_vel(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  velocity_stages: list[VelocityStage],
) -> dict[str, torch.Tensor]:
  del env_ids  # Unused.
  command_term = env.command_manager.get_term(command_name)
  assert command_term is not None
  cfg = cast(UniformVelocityCommandCfg, command_term.cfg)
  for stage in velocity_stages:
    if env.common_step_counter > stage["step"]:
      if "lin_vel_x" in stage and stage["lin_vel_x"] is not None:
        cfg.ranges.lin_vel_x = stage["lin_vel_x"]
      if "lin_vel_y" in stage and stage["lin_vel_y"] is not None:
        cfg.ranges.lin_vel_y = stage["lin_vel_y"]
      if "ang_vel_z" in stage and stage["ang_vel_z"] is not None:
        cfg.ranges.ang_vel_z = stage["ang_vel_z"]
  return {
    # "lin_vel_x_min": torch.tensor(cfg.ranges.lin_vel_x[0]),
    # "lin_vel_x_max": torch.tensor(cfg.ranges.lin_vel_x[1]),
    # "lin_vel_y_min": torch.tensor(cfg.ranges.lin_vel_y[0]),
    # "lin_vel_y_max": torch.tensor(cfg.ranges.lin_vel_y[1]),
    # "ang_vel_z_min": torch.tensor(cfg.ranges.ang_vel_z[0]),
    # "ang_vel_z_max": torch.tensor(cfg.ranges.ang_vel_z[1]),
  }


def reward_weight(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  reward_name: str,
  weight_stages: list[RewardWeightStage],
) -> torch.Tensor:
  """Update a reward term's weight based on training step stages."""
  del env_ids  # Unused.
  reward_term_cfg = env.reward_manager.get_term_cfg(reward_name)
  for stage in weight_stages:
    if env.common_step_counter > stage["step"]:
      reward_term_cfg.weight = stage["weight"]
  return torch.tensor([reward_term_cfg.weight])
