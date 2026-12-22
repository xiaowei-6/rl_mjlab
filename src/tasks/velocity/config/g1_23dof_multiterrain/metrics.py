"""Episode statistics for MultiTerrain, accumulated independently per env."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class EpisodeMetric:
  """Metric term supporting episode averages, outcomes, and episode totals."""

  def __init__(self, cfg: MetricsTermCfg, env: ManagerBasedRlEnv):
    self.metric = cfg.params["metric"]
    self.sensor_name = cfg.params.get("sensor_name", "feet_ground_contact")
    self.asset_cfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
    self._accum = torch.zeros(env.num_envs, device=env.device)
    self._step_count = torch.zeros(env.num_envs, device=env.device)
    if self.metric == "energy_consumption":
      asset: Entity = env.scene[self.asset_cfg.name]
      self._joint_ids, _ = asset.find_joints(self.asset_cfg.joint_names)
      self._actuator_ids, _ = asset.find_actuators(self.asset_cfg.joint_names)

  def __call__(self, env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    del kwargs
    # course_end already accumulated the tracking errors used by evaluation.
    # MetricsManager divides sums by the actual episode length on reset.
    if self.metric in ("xy_error_mps", "yaw_error_radps"):
      cmd = env.command_manager.get_term("twist")
      total = cmd.error if self.metric == "xy_error_mps" else cmd.turn_error
      return torch.where(env.termination_manager.dones, total, 0.0)
    self._step_count += 1
    value = self._value(env).detach()
    if self.metric in {"energy_consumption", "body_collision_count"}:
      if self.metric == "energy_consumption":
        self._accum += value * env.step_dt
      else:
        self._accum += value
      return self._episode_end_value(env, self._accum)
    if self.metric in {"episode_success", "episode_fall", "episode_timeout"}:
      return self._episode_end_value(env, value)
    return value

  def _episode_end_value(
    self, env: ManagerBasedRlEnv, terminal_value: torch.Tensor
  ) -> torch.Tensor:
    dones = env.termination_manager.dones
    return torch.where(
      dones,
      terminal_value * self._step_count,
      torch.zeros_like(terminal_value),
    )

  def _value(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    if self.metric == "terrain_type":
      terrain = env.scene["terrain"]
      if len(terrain.cfg.terrain_generator.sub_terrains) == 1:
        # Fixed-type play repeats one type across multiple physical columns.
        return torch.zeros_like(terrain.terrain_types, dtype=torch.float)
      return terrain.terrain_types.float()
    if self.metric == "terrain_level":
      return env.scene["terrain"].terrain_levels.float()
    if self.metric == "episode_success":
      return env.command_manager.get_term("twist").success.float()
    if self.metric == "episode_fall":
      return env.termination_manager.get_term("fall").float()
    if self.metric == "episode_timeout":
      return env.termination_manager.get_term("time_out").float()

    asset: Entity = env.scene[self.asset_cfg.name]
    command = env.command_manager.get_command("twist")
    assert command is not None
    if self.metric == "command_tracking_error":
      linear_error = command[:, :2] - asset.data.root_link_lin_vel_b[:, :2]
      yaw_error = command[:, 2] - asset.data.root_link_ang_vel_b[:, 2]
      return torch.sqrt(torch.sum(linear_error.square(), dim=1) + yaw_error.square())
    if self.metric == "foot_slip_rate":
      sensor: ContactSensor = env.scene[self.sensor_name]
      assert sensor.data.found is not None
      asset = env.scene[self.asset_cfg.name]
      foot_vel = asset.data.site_lin_vel_w[:, self.asset_cfg.site_ids, :2]
      slipping = torch.linalg.vector_norm(foot_vel, dim=-1) > 0.1
      contacting = sensor.data.found > 0
      return (slipping & contacting).float().mean(dim=1)
    if self.metric == "body_collision_count":
      sensor: ContactSensor = env.scene[self.sensor_name]
      assert sensor.data.found is not None
      return (sensor.data.found > 0).sum(dim=1).float()
    if self.metric == "energy_consumption":
      power = (
        asset.data.actuator_force[:, self._actuator_ids]
        * asset.data.joint_vel[:, self._joint_ids]
      )
      return torch.abs(power).sum(dim=1)
    if self.metric in {"base_roll_error", "base_pitch_error"}:
      gravity_b = asset.data.projected_gravity_b
      gx, gy, gz = gravity_b.unbind(dim=-1)
      if self.metric == "base_roll_error":
        return torch.abs(torch.atan2(gy, -gz))
      return torch.abs(torch.atan2(gx, torch.sqrt(gy.square() + gz.square())))
    raise ValueError(f"Unknown MultiTerrain metric: {self.metric}")

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._accum[env_ids] = 0.0
    self._step_count[env_ids] = 0.0
