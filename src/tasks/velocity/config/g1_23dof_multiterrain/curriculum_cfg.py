"""Velocity-command curriculum used by the MultiTerrain task."""

from mjlab.managers.curriculum_manager import CurriculumTermCfg

from src.tasks.velocity.mdp.curriculums import AdaptiveVelocityCurriculum


def multiterrain_training_curriculum_cfg() -> CurriculumTermCfg:
  """Adapt velocity commands using the established G1-23DoF success metric."""
  return CurriculumTermCfg(
    func=AdaptiveVelocityCurriculum,
    params={
      "command_name": "twist",
      "min_level": 0,
      "max_level": 5,
      "window_size": 128,
      "min_episodes": 32,
      "update_interval": 32,
    },
  )


def multiterrain_evaluation_curriculum_cfg() -> dict[str, CurriculumTermCfg]:
  """Disable velocity-command updates for repeatable evaluation."""
  return {}
