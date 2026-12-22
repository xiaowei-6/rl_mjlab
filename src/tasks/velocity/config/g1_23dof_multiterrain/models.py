"""Terrain-aware actor and critic models for the G1 MultiTerrain task."""

from __future__ import annotations

import copy

import torch
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import MLP, HiddenState
from tensordict import TensorDict
from torch import nn


class TerrainEncoderModel(MLPModel):
  """RSL-RL MLP model with a separate flat-MLP or spatial-CNN scan branch."""

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
    activation: str = "elu",
    obs_normalization: bool = True,
    distribution_cfg: dict | None = None,
    cnn_cfg: dict | None = None,
  ) -> None:
    encoder_cfg = dict(cnn_cfg or {})
    self.terrain_encoder_type = encoder_cfg.pop("encoder_type", "cnn")
    self.terrain_latent_dim = int(encoder_cfg.pop("latent_dim", 64))
    self.terrain_grid_shape = tuple(encoder_cfg.pop("grid_shape", (17, 24)))
    self.terrain_scan_group = encoder_cfg.pop("scan_group", "terrain_scan")
    self.terrain_proprio_group = encoder_cfg.pop(
      "proprio_group", obs_groups[obs_set][0]
    )
    self.history_length = int(encoder_cfg.pop("history_length", 1))
    if encoder_cfg:
      raise ValueError(f"Unknown terrain encoder settings: {sorted(encoder_cfg)}")
    if self.terrain_encoder_type not in ("flat_mlp", "cnn", "cnn_spatial"):
      raise ValueError(f"Unknown terrain_encoder_type {self.terrain_encoder_type!r}")
    if self.terrain_scan_group not in obs_groups[obs_set]:
      raise ValueError(
        f"Observation set {obs_set!r} must include {self.terrain_scan_group!r}"
      )

    # The inherited MLP normalizer and backbone only see proprio and command.
    self._terrain_obs_groups = dict(obs_groups)
    self._terrain_obs_groups[obs_set] = [
      group for group in obs_groups[obs_set] if group != self.terrain_scan_group
    ]
    super().__init__(
      obs=obs,
      obs_groups=self._terrain_obs_groups,
      obs_set=obs_set,
      output_dim=output_dim,
      hidden_dims=hidden_dims,
      activation=activation,
      obs_normalization=obs_normalization,
      distribution_cfg=distribution_cfg,
    )

    if self.terrain_encoder_type == "flat_mlp":
      scan_dim = self.terrain_grid_shape[0] * self.terrain_grid_shape[1]
      self.terrain_encoder = MLP(scan_dim, self.terrain_latent_dim, (128,), activation)
    else:
      # Retain where an obstacle is relative to the feet. Legacy cnn keeps its
      # original pooling/parameter shapes so existing checkpoints still load.
      pool_shape = (3, 3) if self.terrain_encoder_type == "cnn_spatial" else (1, 1)
      self.terrain_encoder = nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2),
        nn.ELU(),
        nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
        nn.ELU(),
        nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
        nn.ELU(),
        nn.Identity() if pool_shape == (3, 3) else nn.AdaptiveAvgPool2d(pool_shape),
        nn.Flatten(start_dim=1),
        nn.Linear(64 * pool_shape[0] * pool_shape[1], self.terrain_latent_dim),
        nn.ELU(),
      )

    output_dim_mlp = self.mlp[-1].out_features
    self.mlp = MLP(
      self.obs_dim + self.terrain_latent_dim,
      output_dim_mlp,
      hidden_dims,
      activation,
    )
    if self.distribution is not None:
      self.distribution.init_mlp_weights(self.mlp)
    print(
      f"[MultiTerrainPolicy] set={obs_set} encoder={self.terrain_encoder_type} "
      f"history_length={self.history_length} proprio_dim={self.obs_dim} "
      f"terrain_grid={self.terrain_grid_shape} terrain_latent={self.terrain_latent_dim}"
    )

  def get_latent(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state: HiddenState = None,
  ) -> torch.Tensor:
    proprio = super().get_latent(obs, masks, hidden_state)
    scan = obs[self.terrain_scan_group]
    if scan.ndim != 4 or scan.shape[1:] != (1, *self.terrain_grid_shape):
      raise ValueError(
        "Terrain scan must have shape "
        f"[batch, 1, {self.terrain_grid_shape[0]}, {self.terrain_grid_shape[1]}], "
        f"got {tuple(scan.shape)}"
      )
    if self.terrain_encoder_type == "flat_mlp":
      scan = scan.flatten(start_dim=1)
    terrain = self.terrain_encoder(scan)
    return torch.cat((proprio, terrain), dim=-1)

  def as_jit(self) -> nn.Module:
    return _TorchTerrainEncoderModel(self)

  def as_onnx(self, verbose: bool = False) -> nn.Module:
    del verbose
    return _OnnxTerrainEncoderModel(self)


class _TorchTerrainEncoderModel(nn.Module):
  """Export wrapper with separate proprio and terrain inputs."""

  def __init__(self, model: TerrainEncoderModel) -> None:
    super().__init__()
    self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
    self.terrain_encoder = copy.deepcopy(model.terrain_encoder)
    self.mlp = copy.deepcopy(model.mlp)
    self.flatten_scan = model.terrain_encoder_type == "flat_mlp"
    if model.distribution is not None:
      self.deterministic_output = model.distribution.as_deterministic_output_module()
    else:
      self.deterministic_output = nn.Identity()

  def forward(self, proprio: torch.Tensor, scan: torch.Tensor) -> torch.Tensor:
    proprio = self.obs_normalizer(proprio)
    if self.flatten_scan:
      scan = scan.flatten(start_dim=1)
    terrain = self.terrain_encoder(scan)
    return self.deterministic_output(self.mlp(torch.cat((proprio, terrain), dim=-1)))

  @torch.jit.export
  def reset(self) -> None:
    pass


class _OnnxTerrainEncoderModel(_TorchTerrainEncoderModel):
  def __init__(self, model: TerrainEncoderModel) -> None:
    super().__init__(model)
    self.grid_shape = model.terrain_grid_shape
    self.proprio_dim = model.obs_dim

  def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
    return (
      torch.zeros(1, self.proprio_dim),
      torch.zeros(1, 1, self.grid_shape[0], self.grid_shape[1]),
    )

  @property
  def input_names(self) -> list[str]:
    return ["proprio", "terrain_scan"]

  @property
  def output_names(self) -> list[str]:
    return ["actions"]
