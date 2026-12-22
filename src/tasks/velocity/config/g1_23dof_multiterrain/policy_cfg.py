"""Configuration helpers shared by training and evaluation entry points."""

from __future__ import annotations

from typing import Literal

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

TerrainEncoder = Literal["flat_mlp", "cnn", "cnn_spatial"]
PROPRIO_HISTORY_FIELDS = (
  "projected_gravity",
  "base_ang_vel",
  "joint_pos",
  "joint_vel",
  "previous_action",
)


def set_proprio_history(env_cfg: ManagerBasedRlEnvCfg, history_length: int) -> None:
  if history_length not in (1, 3, 5):
    raise ValueError("history_length must be one of 1, 3, or 5")
  for group_name in ("actor", "critic"):
    group = env_cfg.observations[group_name]
    group.history_length = None
    for term_name in PROPRIO_HISTORY_FIELDS:
      term = group.terms.get(term_name)
      if term is not None:
        term.history_length = history_length
        term.flatten_history_dim = True
  env_cfg.proprio_history_length = history_length


def set_terrain_encoder(
  runner_cfg: RslRlOnPolicyRunnerCfg,
  encoder: TerrainEncoder,
  history_length: int = 5,
) -> None:
  model_class = (
    "src.tasks.velocity.config.g1_23dof_multiterrain.models:TerrainEncoderModel"
  )
  for model in (runner_cfg.actor, runner_cfg.critic):
    model.class_name = model_class
    model.cnn_cfg = {
      "encoder_type": encoder,
      "latent_dim": 64,
      "grid_shape": (17, 24),
      "scan_group": "terrain_scan",
      "proprio_group": "actor" if model is runner_cfg.actor else "critic",
      "history_length": history_length,
    }
  runner_cfg.obs_groups = {
    "actor": ("actor", "terrain_scan"),
    "critic": ("critic", "terrain_scan"),
  }
