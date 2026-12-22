"""Teacher PPO configuration using the official RSL-RL PPO implementation."""

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)

from .policy_cfg import set_terrain_encoder


def _teacher_ppo_cfg(experiment_name: str) -> RslRlOnPolicyRunnerCfg:
  cfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      num_learning_epochs=5,
      num_mini_batches=6,
      learning_rate=3.0e-4,
      gamma=0.99,
      lam=0.95,
      clip_param=0.2,
      entropy_coef=0.001,
      max_grad_norm=1.0,
      schedule="adaptive",
      desired_kl=0.01,
    ),
    num_steps_per_env=24,
    obs_groups={
      "actor": ("actor", "terrain_scan"),
      "critic": ("critic", "terrain_scan"),
    },
    max_iterations=30000,
    save_interval=500,
    experiment_name=experiment_name,
    logger="wandb",
    wandb_project="rl_mjlab",
  )
  set_terrain_encoder(cfg, "cnn", history_length=5)
  return cfg


def unitree_g1_23dof_multiterrain_teacher_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Independent teacher hyperparameters with the official PPO algorithm."""
  return _teacher_ppo_cfg("g1_23dof_multiterrain_teacher")


def unitree_g1_23dof_multiterrain_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Compatibility entry point for registered MultiTerrain tasks."""
  return unitree_g1_23dof_multiterrain_teacher_ppo_runner_cfg()


def unitree_g1_23dof_multiterrain_unseen_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Use the teacher PPO shape with a separate unseen-terrain log directory."""
  return _teacher_ppo_cfg("g1_23dof_multiterrain_teacher_unseen")
