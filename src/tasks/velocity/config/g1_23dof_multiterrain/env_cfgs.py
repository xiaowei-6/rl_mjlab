"""G1 23-DoF train, play, and unseen multi-terrain environment configs."""

import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import (
  ObservationGroupCfg,
  ObservationTermCfg,
)
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RayCastSensorCfg

from src.tasks.velocity.config.g1_23dof.env_cfgs import (
  unitree_g1_23dof_rough_env_cfg,
)

from . import course
from . import rewards as multiterrain_rewards
from .curriculum import CurriculumMode, MultiTerrainCurriculum
from .curriculum_cfg import (
  multiterrain_training_curriculum_cfg,
)
from .metrics import EpisodeMetric
from .observations import terrain_level
from .terrain_cfg import multiterrain_train_cfg, multiterrain_unseen_cfg
from .terrain_scan import (
  FootClearancePatternCfg,
  ForwardGridPatternCfg,
  terrain_height_scan,
)


def configure_terrain_materials(spec):
  """Make terrain the single source of foot/ground contact parameters.

  Priority 3 identifies low-friction patches, 2 denotes ordinary ground; robot
  geoms have priority 1. Explicit condim=3 keeps tangential friction enabled.
  Only this task's scene changes; Flat/Rough robot defaults are unaffected.
  """
  for geom in spec.body("terrain").geoms:
    geom.group = 0
    geom.condim = 3
    if geom.priority != 3:
      geom.priority = 2
      geom.friction = [1.0, 0.005, 0.0001]


def _apply_multiterrain_overrides(
  cfg: ManagerBasedRlEnvCfg,
  *,
  play: bool,
  unseen: bool,
  curriculum_settings: dict[str, object],
) -> ManagerBasedRlEnvCfg:
  """Apply terrain, observation, reward, and curriculum overrides."""
  terrain = cfg.scene.terrain
  assert terrain is not None
  cfg.scene.spec_fn = configure_terrain_materials
  cfg.events.pop("foot_friction", None)
  # MultiTerrain adds obstacle contacts, but an oversized contact buffer scales
  # with num_envs and makes Warp allocate many gigabytes during graph creation.
  # Keep enough headroom for the G1 feet/body contacts without exhausting a
  # 24-GB card at the standard 2048-env training size.
  cfg.sim.mujoco.ccd_iterations = 200
  cfg.sim.nconmax = 176
  # Rough play installs a second terrain sampler as a reset event. It runs
  # AFTER the curriculum and would silently overwrite our selected patch.
  cfg.events.pop("randomize_terrain", None)
  # Keep the same reset distribution as the official G1-23DoF rough play
  # configuration. Terrain origins provide the inter-environment separation;
  # this event only randomizes the robot pose within its selected tile.
  cfg.events["reset_base"].params["pose_range"].update(
    x=(-0.15, 0.15), y=(-0.08, 0.08), yaw=(-0.05, 0.05)
  )
  cfg.episode_length_s = 20.0
  cfg.commands["twist"] = course.CourseCfg(**vars(cfg.commands["twist"]))
  curriculum_settings["evaluation"] = play
  cfg.commands["twist"].debug_vis = True
  if play:
    # Evaluate against the full command curriculum range used at the end of
    # teacher training.
    twist_cmd = cfg.commands["twist"]
    twist_cmd.ranges.lin_vel_x = (-1.0, 2.0)
    twist_cmd.ranges.lin_vel_y = (-1.0, 1.0)
    twist_cmd.ranges.ang_vel_z = (-1.0, 1.0)

  terrain.terrain_generator = (
    multiterrain_unseen_cfg(play=play)
    if unseen
    else multiterrain_train_cfg(seed=2026 if play else None, play=play)
  )
  if unseen:
    terrain.max_init_terrain_level = terrain.terrain_generator.num_rows - 1

  # Keep a yaw-aligned pelvis scan extending one stride ahead of the robot.
  terrain_scan = next(
    sensor for sensor in cfg.scene.sensors or () if sensor.name == "terrain_scan"
  )
  assert isinstance(terrain_scan, RayCastSensorCfg)
  terrain_scan.frame = ObjRef(type="body", name="pelvis", entity="robot")
  terrain_scan.ray_alignment = "yaw"
  terrain_scan.max_distance = 4.0
  # Oracle geometry excludes the robot's visual (2) and collision (3) meshes.
  terrain_scan.include_geom_groups = (0,)
  terrain_scan.pattern = ForwardGridPatternCfg(size=(2.3, 1.6), resolution=0.1)
  for group_name in ("actor", "critic"):
    terms = cfg.observations[group_name].terms
    terms["velocity_command"] = terms.pop("command")
    terms["previous_action"] = terms.pop("actions")
    height_scan = terms["height_scan"]
    height_scan.func = terrain_height_scan
    height_scan.params = {"sensor_name": "terrain_scan", "clip_min_m": -1.0}
    height_scan.noise = None
    height_scan.clip = (-0.25, 1.0)
    height_scan.scale = 1.0

  critic_terms = cfg.observations["critic"].terms
  critic_terms["contact_force"] = critic_terms.pop("foot_contact_forces")
  critic_terms["terrain_level"] = ObservationTermCfg(func=terrain_level)
  # Keep the scan as a real 2D image for the policy encoder.
  terrain_scan_term = cfg.observations["actor"].terms.pop("height_scan")
  cfg.observations["critic"].terms.pop("height_scan")
  cfg.observations["terrain_scan"] = ObservationGroupCfg(
    terms={"height_scan": terrain_scan_term},
    concatenate_terms=True,
    enable_corruption=False,
    history_length=None,
  )
  # History is selected per term so commands, phase, privileged state, and scan
  # remain single-frame inputs.
  for group_name in ("actor", "critic"):
    cfg.observations[group_name].history_length = None
    for name in (
      "projected_gravity",
      "base_ang_vel",
      "joint_pos",
      "joint_vel",
      "previous_action",
    ):
      if name in cfg.observations[group_name].terms:
        cfg.observations[group_name].terms[name].history_length = 5
        cfg.observations[group_name].terms[name].flatten_history_dim = True
  cfg.proprio_history_length = 5

  foot_sites = ("left_foot", "right_foot")
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    RayCastSensorCfg(
      name="left_foot_clearance_scan",
      frame=ObjRef(type="site", name="left_foot", entity="robot"),
      pattern=FootClearancePatternCfg(size=(0.12, 0.12), resolution=0.06),
      ray_alignment="yaw",
      max_distance=2.0,
      include_geom_groups=(0,),
    ),
    RayCastSensorCfg(
      name="right_foot_clearance_scan",
      frame=ObjRef(type="site", name="right_foot", entity="robot"),
      pattern=FootClearancePatternCfg(size=(0.12, 0.12), resolution=0.06),
      ray_alignment="yaw",
      max_distance=2.0,
      include_geom_groups=(0,),
    ),
    ContactSensorCfg(
      name="non_foot_terrain_contact",
      primary=ContactMatch(
        mode="geom",
        pattern=".*_collision",
        entity="robot",
        exclude=(r"^(left|right)_foot[1-7]_collision$",),
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found",),
      reduce="none",
      num_slots=1,
    ),
  )

  # Preserve official velocity tracking terms and emphasize command tracking.
  for old_name, new_name in (
    ("track_linear_velocity", "base_velocity_tracking"),
    ("track_angular_velocity", "yaw_velocity_tracking"),
    ("body_orientation_l2", "base_orientation_stability"),
    ("action_rate_l2", "action_rate_penalty"),
    ("joint_acc_l2", "joint_acceleration_penalty"),
    ("foot_slip", "foot_slip_penalty"),
    ("foot_clearance", "foot_clearance_reward"),
  ):
    cfg.rewards[new_name] = cfg.rewards.pop(old_name)
  cfg.rewards["base_velocity_tracking"].func = course.planar_tracking
  cfg.rewards["base_velocity_tracking"].weight = 3.5
  cfg.rewards["pose"].weight = 0.5
  cfg.rewards["foot_gait"].weight = 0.2
  cfg.rewards["progress"] = RewardTermCfg(func=course.progress, weight=0.6)
  cfg.rewards["trench_event"] = RewardTermCfg(func=course.trench_event, weight=2.5)
  cfg.rewards["trench_landing"] = RewardTermCfg(func=course.trench_landing, weight=2.0)
  cfg.rewards["trench_miss"] = RewardTermCfg(func=course.trench_miss, weight=-1.5)
  # Disabled by default for historical reproducibility. Fine-tuning can enable
  # dense swing guidance while keeping the clean-crossing acceptance unchanged.
  cfg.rewards["trench_clearance"] = RewardTermCfg(func=course.trench_clearance, weight=0.0)
  cfg.rewards["lateral_drift"] = RewardTermCfg(func=course.lateral_cost, weight=-1.5)
  cfg.rewards["corridor_heading"] = RewardTermCfg(func=course.corridor_heading, weight=0.0)
  cfg.rewards["yaw_velocity_tracking"].weight = 1.0
  cfg.rewards["base_orientation_stability"].weight = -1.0
  cfg.rewards["action_rate_penalty"].weight = -0.05
  cfg.rewards["joint_acceleration_penalty"].weight = -2.5e-7
  cfg.rewards["foot_slip_penalty"].weight = -0.5
  cfg.rewards["foot_clearance_reward"].weight = -0.25
  cfg.rewards[
    "foot_clearance_reward"
  ].func = multiterrain_rewards.terrain_relative_foot_clearance
  cfg.rewards["foot_clearance_reward"].params = {
    "sensor_names": ("left_foot_clearance_scan", "right_foot_clearance_scan"),
    "contact_sensor_name": "feet_ground_contact",
    "asset_cfg": SceneEntityCfg("robot", site_names=foot_sites),
    "target_height": 0.10,
    "command_name": "twist",
  }
  cfg.rewards["soft_landing"].weight = -1.5e-3
  cfg.rewards["energy_penalty"] = RewardTermCfg(
    func=envs_mdp.electrical_power_cost,
    weight=-1.0e-4,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
  )
  cfg.rewards["non_foot_collision_penalty"] = RewardTermCfg(
    func=multiterrain_rewards.non_foot_collision_penalty,
    weight=-2.0,
    params={"sensor_name": "non_foot_terrain_contact"},
  )
  cfg.rewards["torso_height_stability"] = RewardTermCfg(
    func=multiterrain_rewards.torso_height_penalty,
    weight=-2.0,
    params={
      "foot_sensor_name": "feet_ground_contact",
      "asset_cfg": SceneEntityCfg(
        "robot", body_names=("torso_link",), site_names=foot_sites
      ),
      "target_height": 0.72,
    },
  )
  cfg.rewards["undesired_contact_penalty"] = cfg.rewards.pop("self_collisions")
  cfg.terminations["fall"] = cfg.terminations.pop("fell_over")

  cfg.terminations["passed"] = TerminationTermCfg(func=course.course_end, time_out=True)
  cfg.terminations["off_path"] = TerminationTermCfg(func=course.off_path)
  metric_names = (
    "terrain_type",
    "terrain_level",
    "episode_success",
    "episode_fall",
    "episode_timeout",
    "command_tracking_error",
    "xy_error_mps",
    "yaw_error_radps",
    "foot_slip_rate",
    "body_collision_count",
    "energy_consumption",
    "base_roll_error",
    "base_pitch_error",
  )
  cfg.metrics = {}
  for name in metric_names:
    if name == "foot_slip_rate":
      metric_asset_cfg = SceneEntityCfg("robot", site_names=foot_sites)
    elif name == "energy_consumption":
      metric_asset_cfg = SceneEntityCfg("robot", joint_names=".*")
    else:
      metric_asset_cfg = SceneEntityCfg("robot")
    cfg.metrics[name] = MetricsTermCfg(
      func=EpisodeMetric,
      params={
        "metric": name,
        "sensor_name": (
          "non_foot_terrain_contact"
          if name == "body_collision_count"
          else "feet_ground_contact"
        ),
        "asset_cfg": metric_asset_cfg,
      },
    )

  cfg.curriculum.pop("terrain_levels", None)
  if play:
    cfg.curriculum = {}
    # Select origins before reset_base applies them to root poses. Like Rough
    # play, evaluation uses a reset event and has no training curriculum.
    cfg.events = {
      "randomize_terrain": EventTermCfg(
        func=randomize_play_terrain,
        mode="reset",
        params={"terrain_type": None, "terrain_level": None},
      ),
      **cfg.events,
    }
  else:
    cfg.curriculum["terrain_sampling"] = CurriculumTermCfg(
      func=MultiTerrainCurriculum,
      params=curriculum_settings,
    )
    cfg.curriculum["command_vel"] = multiterrain_training_curriculum_cfg()
  cfg.events["terrain_friction"] = EventTermCfg(
    func=_randomize_terrain_friction,
    mode="reset",
    params={
      "asset_cfg": SceneEntityCfg("terrain"),
      "curriculum_mode": curriculum_settings["mode"],
    },
  )
  return cfg


def randomize_play_terrain(env, env_ids, terrain_type=None, terrain_level=None):
  """Use Rough's origin randomization, optionally restricting the selected tile."""
  envs_mdp.randomize_terrain(env, env_ids)
  terrain = env.scene.terrain
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  if terrain_type is not None:
    names = tuple(terrain.cfg.terrain_generator.sub_terrains)
    if terrain_type not in names:
      raise ValueError(f"Unknown terrain type {terrain_type!r}; choose {names}")
    # A play grid containing only the chosen type repeats it across columns.
    # Preserve the columns randomized by the official origin sampler.
    if len(names) > 1:
      terrain.terrain_types[env_ids] = names.index(terrain_type)
  if terrain_level is not None:
    if not 0 <= terrain_level < terrain.terrain_origins.shape[0]:
      raise ValueError("terrain_level is outside the generated terrain rows")
    terrain.terrain_levels[env_ids] = terrain_level
  terrain.env_origins[env_ids] = terrain.terrain_origins[
    terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids]
  ]


@requires_model_fields("geom_friction")
def _randomize_terrain_friction(
  env,
  env_ids,
  asset_cfg: SceneEntityCfg,
  curriculum_mode: CurriculumMode,
) -> None:
  """Sample physical terrain friction per episode in random/adaptive modes."""
  if curriculum_mode == "fixed":
    return
  # Keep low-friction rough a distinct material instead of making every type
  # slippery. Priority 3 marks only its geoms, set by the local generator.
  ids = (
    torch.arange(env.num_envs, device=env.device)
    if env_ids is None
    else torch.arange(env.num_envs, device=env.device)[env_ids]
  )
  geoms = env.scene[asset_cfg.name].indexing.geom_ids
  low = torch.as_tensor(env.sim.mj_model.geom_priority, device=env.device)[geoms] == 3
  sample = torch.rand((len(ids), 1), device=env.device)
  friction = torch.where(
    low[None, :],
    0.65
    - 0.3
    * terrain_level(env).reshape(-1, 1)[ids]
    / max(1, env.scene.terrain.terrain_origins.shape[0] - 1)
    + 0.10 * sample,
    0.8 + 0.4 * sample,
  )
  env.sim.model.geom_friction[ids[:, None], geoms[None, :], 0] = friction


def unitree_g1_23dof_multiterrain_env_cfg(
  play: bool = False,
  curriculum_mode: CurriculumMode = "adaptive",
  adaptive_curriculum_enabled: bool = True,
  teacher_actor_privileged: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create the training mix or its play/evaluation variant."""
  cfg = unitree_g1_23dof_rough_env_cfg(play=play, include_actor_height_scan=True)
  curriculum_settings = _curriculum_settings(
    curriculum_mode, adaptive_curriculum_enabled, teacher_actor_privileged
  )
  return _apply_multiterrain_overrides(
    cfg, play=play, unseen=False, curriculum_settings=curriculum_settings
  )


def unitree_g1_23dof_multiterrain_unseen_env_cfg(
  play: bool = False,
  curriculum_mode: CurriculumMode = "adaptive",
  adaptive_curriculum_enabled: bool = True,
  teacher_actor_privileged: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create a held-out terrain config for zero-shot policy evaluation."""
  cfg = unitree_g1_23dof_rough_env_cfg(play=play, include_actor_height_scan=True)
  curriculum_settings = _curriculum_settings(
    curriculum_mode, adaptive_curriculum_enabled, teacher_actor_privileged
  )
  return _apply_multiterrain_overrides(
    cfg, play=play, unseen=True, curriculum_settings=curriculum_settings
  )


def _curriculum_settings(
  mode: CurriculumMode,
  adaptive_enabled: bool,
  teacher_actor_privileged: bool,
  fixed_level: int = 0,
) -> dict[str, object]:
  """Build task-local curriculum parameters stored in the manager config."""
  if mode not in ("fixed", "random", "adaptive"):
    raise ValueError(f"Invalid curriculum_mode: {mode}")
  if teacher_actor_privileged:
    raise ValueError(
      "MultiTerrain deployment actor accepts only proprio, command, and terrain scan; "
      "privileged observations are critic-only."
    )
  if not 0 <= fixed_level <= 5:
    raise ValueError("curriculum_fixed_level must be in [0, 5]")
  return {
    "mode": mode,
    "fixed_level": fixed_level,
    "adaptive_enabled": adaptive_enabled,
    "target_failure_rate": 0.25,
    "beta": 0.03,
    "p_min": 0.05,
    "p_max": 0.18,
    "window_size": 128,
    "min_episodes": 32,
    "update_interval": 32,
  }
