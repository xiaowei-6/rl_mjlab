"""MultiTerrain observations that are not part of the generic velocity task."""

from __future__ import annotations

import torch


def terrain_level(env) -> torch.Tensor:
  """Return the current generator difficulty row as one critic feature."""
  return env.scene["terrain"].terrain_levels.float().unsqueeze(-1)
