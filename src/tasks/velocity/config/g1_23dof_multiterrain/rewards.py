"""Reward terms used only by the G1 23-DoF MultiTerrain task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def non_foot_collision_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  """Count non-foot robot collision geoms contacting the terrain."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  return (sensor.data.found > 0).sum(dim=1).float()


def torso_height_penalty(
  env: ManagerBasedRlEnv,
  foot_sensor_name: str,
  asset_cfg: SceneEntityCfg,
  target_height: float = 0.72,
) -> torch.Tensor:
  """Penalize torso height relative to the mean height of the feet."""
  asset = env.scene[asset_cfg.name]
  foot_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]
  torso_z = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2].squeeze(1)
  sensor: ContactSensor = env.scene[foot_sensor_name]
  assert sensor.data.found is not None
  in_contact = sensor.data.found > 0
  contact_count = in_contact.sum(dim=1).clamp(min=1)
  support_height = (foot_z * in_contact).sum(dim=1) / contact_count
  # No support plane is observable through contacts during flight. In particular,
  # do not accidentally use world z=0 on elevated platforms or in a trench.
  return torch.where(
    in_contact.any(dim=1),
    torch.square(torso_z - support_height - target_height),
    torch.zeros_like(torso_z),
  )


def terrain_relative_foot_clearance(
  env: ManagerBasedRlEnv,
  sensor_names: tuple[str, ...],
  contact_sensor_name: str,
  asset_cfg: SceneEntityCfg,
  target_height: float = 0.10,
  command_name: str = "twist",
  command_threshold: float = 0.1,
) -> torch.Tensor:
  """Swing-foot clearance deficit over the highest valid local terrain hit.

  This is a weak lower-bound shaping cost, not a prescribed swing trajectory.
  Higher steps and recovery motions may lift above the target without a penalty.
  Ray misses are excluded: a gap must not invent a world-zero support plane.
  """
  asset = env.scene[asset_cfg.name]
  feet = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]
  scans = [env.scene[name].data for name in sensor_names]
  hit_z = torch.stack([scan.hit_pos_w[..., 2] for scan in scans], dim=1)
  distances = torch.stack([scan.distances for scan in scans], dim=1)
  valid = (distances >= 0) & torch.isfinite(hit_z)
  ground = torch.where(valid, hit_z, -torch.inf).amax(dim=-1)
  has_ground = valid.any(dim=-1)
  clearance = feet - ground
  deficit = (target_height - clearance).clamp(min=0)
  contact = env.scene[contact_sensor_name].data.found > 0
  speed = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2].norm(dim=-1)
  cost = torch.where(has_ground & ~contact, deficit * speed, 0.0).sum(dim=1)
  command = env.command_manager.get_command(command_name)
  active = command[:, :2].norm(dim=-1) + command[:, 2].abs() > command_threshold
  return cost * active
