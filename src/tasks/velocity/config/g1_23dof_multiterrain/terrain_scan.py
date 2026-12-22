"""Task-specific terrain scan pattern and observation processing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import torch
from mjlab.envs import mdp as envs_mdp
from mjlab.sensor import GridPatternCfg, RayCastSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


TERRAIN_SCAN_HEIGHT = 17
TERRAIN_SCAN_WIDTH = 24


class ForwardGridPatternCfg(GridPatternCfg):
  """Grid pattern shifted forward in the attached frame."""

  def generate_rays(
    self, mj_model: mujoco.MjModel | None, device: str
  ) -> tuple[torch.Tensor, torch.Tensor]:
    offsets, directions = super().generate_rays(mj_model, device)
    offsets[:, 0] += 0.65
    return offsets, directions


class FootClearancePatternCfg(GridPatternCfg):
  """Cast from above the sole so a nearby stair top is not missed."""

  def generate_rays(self, mj_model, device):
    offsets, directions = super().generate_rays(mj_model, device)
    offsets[:, 2] += 0.5
    return offsets, directions


def terrain_height_scan(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  clip_min_m: float = -1.0,
) -> torch.Tensor:
  """Return a normalized ``[B, 1, 17, 24]`` scan; misses use the 4 m code."""
  sensor: RayCastSensor = env.scene[sensor_name]
  max_distance = sensor.cfg.max_distance
  heights = envs_mdp.height_scan(
    env, sensor_name=sensor_name, miss_value=max_distance
  )
  hit_mask = sensor.data.distances >= 0
  heights = torch.nan_to_num(
    heights,
    nan=max_distance,
    posinf=max_distance,
    neginf=clip_min_m,
  )
  heights = torch.where(hit_mask, heights, torch.full_like(heights, max_distance))
  heights_m = heights.clamp(min=clip_min_m, max=max_distance)

  log = env.extras.setdefault("log", {})
  log["Metrics/height_scan_min_m"] = heights_m.min().detach()
  log["Metrics/height_scan_max_m"] = heights_m.max().detach()
  log["Metrics/height_scan_mean_m"] = heights_m.mean().detach()

  if heights_m.shape[-1] != TERRAIN_SCAN_HEIGHT * TERRAIN_SCAN_WIDTH:
    raise ValueError(
      "terrain_scan ray count does not match the configured grid: "
      f"expected {TERRAIN_SCAN_HEIGHT * TERRAIN_SCAN_WIDTH}, got {heights_m.shape[-1]}"
    )
  # GridPatternCfg uses meshgrid(indexing="xy") and row-major flattening:
  # y is the row axis, x (forward) is the column axis.
  return (heights_m / max_distance).reshape(
    -1, 1, TERRAIN_SCAN_HEIGHT, TERRAIN_SCAN_WIDTH
  )
