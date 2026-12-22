"""Registered Unitree G1 23-DoF multi-terrain velocity tasks."""

from mjlab.tasks.registry import register_mjlab_task

from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  unitree_g1_23dof_multiterrain_env_cfg,
  unitree_g1_23dof_multiterrain_unseen_env_cfg,
)
from .rl_cfg import (
  unitree_g1_23dof_multiterrain_ppo_runner_cfg,
  unitree_g1_23dof_multiterrain_unseen_ppo_runner_cfg,
)

register_mjlab_task(
  task_id="Unitree-G1-23Dof-MultiTerrain",
  env_cfg=unitree_g1_23dof_multiterrain_env_cfg(),
  play_env_cfg=unitree_g1_23dof_multiterrain_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_multiterrain_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-23Dof-MultiTerrain-Play",
  env_cfg=unitree_g1_23dof_multiterrain_env_cfg(play=True),
  play_env_cfg=unitree_g1_23dof_multiterrain_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_multiterrain_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-G1-23Dof-MultiTerrain-Unseen",
  env_cfg=unitree_g1_23dof_multiterrain_unseen_env_cfg(),
  play_env_cfg=unitree_g1_23dof_multiterrain_unseen_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_multiterrain_unseen_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
