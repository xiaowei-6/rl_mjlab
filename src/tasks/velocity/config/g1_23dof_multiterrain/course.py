"""Episode goals in metres from each generated terrain origin, along world +X."""

from dataclasses import dataclass

import torch
from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand,
  UniformVelocityCommandCfg,
)

GOALS = dict(
  slope_up=3.25,
  slope_down=3.25,
  lateral_slope=2.6,
  stairs_up=4.2,
  stairs_down=4.2,
  trench=2.0,
  curb=2.0,
  mixed_sequence=5.65,
)


@dataclass(kw_only=True)
class CourseCfg(UniformVelocityCommandCfg):
  test_speed: float | None = None
  forward_fraction: float = 0.0
  heading_gain: float = 0.0
  cruise_fraction: float = 0.0
  wide_speed: bool = False
  balanced_speed: bool = False
  stair_tracking: bool = False
  speed_scale: float = 1.0

  def build(self, env):
    return CourseCommand(self, env)


class CourseCommand(UniformVelocityCommand):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    bank = env.scene.terrain.cfg.terrain_generator.sub_terrains
    names = tuple(bank)
    self.trench_col = names.index("trench") if "trench" in names else -1
    free_goal = 2.8 if cfg.test_speed is not None and cfg.test_speed > 0 else 0.0
    self.goals = torch.tensor(
      [
        getattr(bank[n], "goal_distance", GOALS.get(n, free_goal))
        for n in names
      ],
      device=self.device,
    )
    self.feet = self.robot.find_sites(("left_foot", "right_foot"))[0]
    self.stairs = None
    if cfg.stair_tracking and set(bank).intersection(("stairs_up", "stairs_down")):
      from .foothold import StairTracker
      self.stairs = StairTracker(self,env,bank)
    self.goal = torch.zeros(self.num_envs, device=self.device)
    self.forward_course = torch.zeros_like(self.goal, dtype=torch.bool)
    self.relative_yaw = torch.zeros_like(self.goal)
    self.stable = torch.zeros_like(self.goal)
    self.error = torch.zeros_like(self.goal)
    self.turn_error = torch.zeros_like(self.goal)
    self.distance = torch.zeros_like(self.goal)
    self.vx_sum = torch.zeros_like(self.goal)
    self.request = torch.zeros_like(self.goal)
    self.progress = torch.zeros_like(self.goal)
    self.passed = torch.zeros_like(self.goal, dtype=torch.bool)
    self.success = self.passed.clone()
    self.outside = self.passed.clone()
    self.dipped = self.passed.clone()
    self.trench_contact = self.passed.clone()
    self.trench_event = self.goal.clone()
    self.lateral_cost = self.goal.clone()
    self.trench_miss = self.goal.clone()
    self.landed = self.passed.clone()
    self.landing = self.goal.clone()
    self.trench_far = None
    if self.trench_col >= 0:
      terrain = env.scene.terrain
      gen = terrain.cfg.terrain_generator
      spec = gen.sub_terrains["trench"]
      rows = torch.arange(gen.num_rows, device=self.device)
      centers = (rows - gen.num_rows / 2) * gen.size[0] + spec.center_x
      near = terrain.terrain_origins[:, self.trench_col, 0] + spec.approach
      self.trench_far = 2 * centers - near
    self.terrain_ok = self.passed.clone()
    self.tracking_ok = self.passed.clone()
    self.collision_frames = self.goal.clone()

  def results(self, i):
    xy, yaw, vx, contacts, success, passed, outside, dipped = self.stats[i].tolist()
    extra = {}
    if getattr(self, "stairs", None) is not None:
      extra = dict(zip(("sole_sum","sole_n","tilt_sq","sway_sq","stair_n"),self.stairs.snapshot[i].tolist()))
    return dict(**extra,
      xy_error=xy, yaw_error=yaw, vx=vx, body_contact_frames=contacts,
      success=bool(success), passed=bool(passed), off_path=bool(outside),
      below_ground_support=bool(dipped),
    )

  def reset(self, env_ids):
    if getattr(self,"stairs",None) is not None:
      self.stairs.reset(env_ids)
    if self.cfg.forward_fraction:
      self.forward_course[env_ids] = (
        torch.rand_like(self.goal[env_ids]) < self.cfg.forward_fraction
      )
    for buf in (
      self.relative_yaw,
      self.error,
      self.turn_error,
      self.distance,
      self.request,
      self.stable,
      self.vx_sum,
      self.passed,
      self.success,
      self.outside,
      self.dipped,
      self.trench_contact,
      self.collision_frames,
      self.trench_event,
      self.lateral_cost,
      self.trench_miss,
      self.landed,
      self.landing,
      self.terrain_ok,
      self.tracking_ok,
    ):
      buf[env_ids] = 0
    return super().reset(env_ids)

  def _resample_command(self, env_ids):
    super()._resample_command(env_ids)
    cols = self._env.scene.terrain.terrain_types[env_ids]
    self.goal[env_ids] = (
      self.goals[cols % len(self.goals)] if self.cfg.test_speed != 0 else 0.0
    )
    if self.cfg.test_speed is None:
      if self.cfg.forward_fraction:
        # Mix straight corridors into free terrain training at episode start.
        free = self.goals[cols] == 0
        straight = free & self.forward_course[env_ids]
        self.goal[env_ids[straight]] = 2.8
      ids = env_ids[self.goal[env_ids] > 0]
      speed = torch.empty(len(ids), device=self.device).uniform_(
        0.35, min(0.8, self.cfg.ranges.lin_vel_x[1] * 0.6)
      )
      if self.cfg.wide_speed:
        names = tuple(self._env.scene.terrain.cfg.terrain_generator.sub_terrains)
        # Sample the speed tails explicitly, with a lower ceiling for high steps.
        if not hasattr(self, "_caps"):
          caps = {"stairs_up": 1.15, "stairs_down": 1.35, "trench": 1.15}
          self._caps = torch.tensor([caps.get(n, 1.65) for n in names], device=self.device)
        terrain = self._env.scene.terrain
        cap = self._caps[terrain.terrain_types[ids]]
        cap = cap - .1 * (terrain.terrain_levels[ids] >= 4) * (cap < 1.5)
        cap = cap * self.cfg.speed_scale
        u = torch.rand_like(speed)
        # The original piecewise mapping skipped the interval (0.15, 0.25).
        if self.cfg.balanced_speed:
          speed = .4 + (cap - .4) * u
        else:
          speed = .4 + (cap - .4) * torch.where(u < .25, u * .6, u)
      if self.cfg.cruise_fraction:
        cruise = torch.rand_like(speed) < self.cfg.cruise_fraction
        speed[cruise] = torch.empty_like(speed[cruise]).uniform_(.55, .65)
    else:
      ids = env_ids
      speed = self.cfg.test_speed
    self.is_heading_env[ids] = False
    self.is_standing_env[ids] = False
    self.vel_command_b[ids] = 0
    self.vel_command_b[ids, 0] = speed


def steering_command(env, command_name):
  """Heading hold relative to launch using the pelvis IMU only.

  Modify the local policy input, never the task reference or evaluation errors.
  """
  c = env.command_manager.get_term(command_name)
  command = c.command.clone()
  correction = (-c.cfg.heading_gain * c.relative_yaw).clamp(-.45, .45)
  hold = (c.goal > 0) & (command[:, 2].abs() < 1e-5) & (command[:, 1].abs() < 1e-5)
  command[:, 2] = torch.where(hold, correction, command[:, 2])
  return command


def below_ground_support(foot_z, contact, origin_z):
  # Proxy for stepping into a trench. Ignore small sole compression at the lip.
  return ((foot_z < origin_z[:, None] - 0.035) & (contact > 0)).any(dim=1)


def course_end(env):
  # Compute once, before reward, metrics, curriculum and auto-reset.
  c = env.command_manager.get_term("twist")
  robot = c.robot.data
  if getattr(c, "relative_yaw", None) is not None and c.cfg.heading_gain:
    # Body rates -> yaw rate for ZYX orientation using projected gravity.
    gravity = robot.projected_gravity_b
    gyro = env.scene["robot/imu_ang_vel"].data
    yaw_rate = -(gyro[:, 1:] * gravity[:, 1:]).sum(1) / gravity[:, 1:].square().sum(1).clamp_min(.25)
    c.relative_yaw.add_(yaw_rate * env.step_dt)
  delta = robot.root_link_pos_w - env.scene.terrain.env_origins
  directed = c.goal > 0
  c.outside = directed & ((delta[:, 1].abs() > 0.7) | (delta[:, 0] < -1.2))
  both_feet = (
    robot.site_pos_w[:, c.feet, 0].amin(1) - env.scene.terrain.env_origins[:, 0]
  )
  across = directed & (both_feet > c.goal) & (delta[:, 0] > c.goal) & ~c.outside
  c.stable = torch.where(across, c.stable + env.step_dt, 0.0)
  newly_passed = (
    (c.stable >= 0.20)
    & ~c.passed
    & ~env.termination_manager.get_term("fall")
  )
  c.passed |= newly_passed
  trench = directed & (env.scene.terrain.terrain_types == c.trench_col)
  contact = env.scene["feet_ground_contact"].data.found
  if getattr(c,"stairs",None) is not None:
    c.stairs.update(env,c,contact)
  low = trench & below_ground_support(
    robot.site_pos_w[:, c.feet, 2], contact, env.scene.terrain.env_origins[:, 2]
  )
  # Charge one impulse on the first low support, even if the robot recovers.
  c.trench_miss = (low & ~c.dipped).float() / env.step_dt
  c.dipped |= low
  if c.trench_far is not None:
    far = c.trench_far[env.scene.terrain.terrain_levels]
    supported = (robot.site_pos_w[:, c.feet, 0] > far[:, None] + 0.04) & (contact > 0)
    clean = trench & ~c.dipped & ~c.outside & ~env.termination_manager.get_term("fall")
    first = clean & supported.any(1) & ~c.landed
    c.landing = first.float() / env.step_dt
    c.landed |= first
  # Snapshot terminal outcomes before the command reset clears accumulators.
  c.trench_contact.copy_(c.dipped)
  c.collision_frames += (env.scene["non_foot_terrain_contact"].data.found > 0).any(1)
  # One impulse per episode. Allow recovery instead of resetting at the first contact.
  c.trench_event = (trench & newly_passed & ~c.dipped).float() / env.step_dt
  # Penalize drift in the world-aligned corridor only on directed courses.
  c.lateral_cost = torch.where(
    directed, (delta[:, 1].abs() - 0.12).clamp_min(0).square()
    + 0.15 * robot.root_link_lin_vel_w[:, 1].square(), 0.0
  )
  cmd = c.command
  vel = robot.root_link_lin_vel_b
  c.vx_sum += vel[:, 0]
  c.error += torch.linalg.vector_norm(cmd[:, :2] - vel[:, :2], dim=1)
  c.turn_error += (cmd[:, 2] - robot.root_link_ang_vel_b[:, 2]).abs()
  speed = cmd[:, :2].norm(dim=1)
  c.request += speed
  c.distance += (cmd[:, :2] * vel[:, :2]).sum(1) / speed.clamp_min(0.01)
  c.progress = torch.where(directed, robot.root_link_lin_vel_w[:, 0].clamp(-1, 1), 0.0)
  steps = env.episode_length_buf.clamp_min(1)
  tracking = (
    (c.error < 0.35 * steps)
    & (c.turn_error < 0.45 * steps)
    & (c.distance >= 0.7 * c.request)
  )
  # Terrain and command promotion use separate criteria. Retain the strict
  # joint success definition below for evaluation and training comparisons.
  safe = ~env.termination_manager.get_term("fall") & ~c.outside
  c.terrain_ok = safe & ~c.dipped & torch.where(
    directed, c.passed, env.termination_manager.get_term("time_out")
    & (c.distance >= 0.7 * c.request)
  )
  c.tracking_ok = safe & tracking
  c.success = (
    tracking
    & ~c.dipped
    & torch.where(directed, c.passed, env.termination_manager.get_term("time_out"))
    & ~env.termination_manager.get_term("fall")
  )
  # env.step auto-resets finished environments before evaluate() can read them.
  # Keep one independent snapshot until the next simulation step.
  c.stats = torch.stack(
    (c.error / steps, c.turn_error / steps, c.vx_sum / steps, c.collision_frames,
     c.success, c.passed, c.outside, c.trench_contact), dim=1
  )
  return c.passed


def off_path(env):
  return env.command_manager.get_term("twist").outside


def progress(env):
  return env.command_manager.get_term("twist").progress


def trench_event(env):
  return env.command_manager.get_term("twist").trench_event


def lateral_cost(env):
  return env.command_manager.get_term("twist").lateral_cost


def corridor_heading(env):
  """Restore world +X heading on directed courses without restricting free commands."""
  c = env.command_manager.get_term("twist")
  w, x, y, z = c.robot.data.root_link_quat_w.unbind(-1)
  forward_x = 1 - 2 * (y.square() + z.square())
  forward_y = 2 * (x * y + w * z)
  cosine = forward_x / torch.sqrt(forward_x.square() + forward_y.square()).clamp_min(1e-6)
  return torch.where(c.goal > 0, 1 - cosine, 0.0)


def planar_tracking(env, std, command_name):
  vel = env.scene["robot"].data.root_link_lin_vel_b[:, :2]
  return torch.exp(
    -((env.command_manager.get_command(command_name)[:, :2] - vel) ** 2).sum(1) / std**2
  )


def trench_miss(env):
  return env.command_manager.get_term("twist").trench_miss


def trench_landing(env):
  return env.command_manager.get_term("twist").landing


def trench_clearance(env):
  """Dense swing clearance cost over the gap, inactive on other terrains."""
  c = env.command_manager.get_term("twist")
  if c.trench_far is None:
    return torch.zeros(env.num_envs, device=env.device)
  terrain = env.scene.terrain
  feet = c.robot.data.site_pos_w[:, c.feet]
  near = terrain.env_origins[:, 0] + terrain.cfg.terrain_generator.sub_terrains["trench"].approach
  far = c.trench_far[terrain.terrain_levels]
  above_gap = (feet[:, :, 0] > near[:, None] - 0.03) & (feet[:, :, 0] < far[:, None] + 0.03)
  deficit = ((terrain.env_origins[:, None, 2] + 0.07 - feet[:, :, 2]) / 0.07).clamp(0, 2)
  cost = (above_gap * deficit.square()).sum(1)
  return torch.where(terrain.terrain_types == c.trench_col, cost, 0.0)
