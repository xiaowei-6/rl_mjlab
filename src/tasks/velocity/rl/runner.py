import os

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import (
  attach_metadata_to_onnx,
  get_base_metadata,
)
from mjlab.rl.runner import MjlabOnPolicyRunner

import wandb


class VelocityOnPolicyRunner(MjlabOnPolicyRunner):
  env: RslRlVecEnvWrapper

  def save(self, path: str, infos=None):
    curriculum = getattr(self.env.unwrapped, "multiterrain_curriculum", None)
    velocity_curriculum = getattr(
      self.env.unwrapped, "velocity_command_curriculum", None
    )
    if velocity_curriculum is not None:
      infos = {
        **(infos or {}),
        "velocity_command_curriculum": velocity_curriculum.state_dict(),
      }
    if curriculum is not None:
      infos = {**(infos or {}), "multiterrain_curriculum": curriculum.state_dict()}
    super().save(path, infos)
    policy_path = path.split("model")[0]
    filename = "policy.onnx"
    self.export_policy_to_onnx(policy_path, filename)
    run_name: str = (
      wandb.run.name if self.logger.logger_type == "wandb" and wandb.run else "local"
    )  # type: ignore[assignment]
    onnx_path = os.path.join(policy_path, filename)
    metadata = get_base_metadata(self.env.unwrapped, run_name)
    attach_metadata_to_onnx(onnx_path, metadata)
    if self.logger.logger_type in ["wandb"]:
      wandb.save(policy_path + filename, base_path=os.path.dirname(policy_path))

  def load(self, path: str, load_cfg=None, strict=True, map_location=None,
           reset_curriculum=False):
    info = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
    curriculum = getattr(self.env.unwrapped, "multiterrain_curriculum", None)
    state = info.get("multiterrain_curriculum") if info else None
    # Actor-only loads are play/evaluation, possibly on a held-out terrain bank.
    # Restore sampling state only when resuming training with the same bank.
    actor_only = load_cfg is not None and set(load_cfg) == {"actor"} and load_cfg["actor"]
    if curriculum is not None and state is not None and not actor_only and not reset_curriculum:
      curriculum.load_state_dict(state)
    velocity_curriculum = getattr(
      self.env.unwrapped, "velocity_command_curriculum", None
    )
    state = info.get("velocity_command_curriculum") if info else None
    if velocity_curriculum is not None and state is not None and not actor_only and not reset_curriculum:
      velocity_curriculum.load_state_dict(state)
    return info
