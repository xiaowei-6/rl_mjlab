"""Contact-gated sole support and balance signals for MJLab pyramid stairs."""
import torch


def pyramid_tread_height(points, rise, inner_radius, step_width, rings, direction):
  """Return exact MJLab box-pyramid top height and an in-course mask.

  Points are terrain-origin-relative. MJLab's five rings begin at the 1.2 m
  central platform edge and extend outward in 0.32 m bands.
  """
  if isinstance(direction, (int, float)) and direction not in (-1.0, 0.0, 1.0):
    raise ValueError("direction must be +1, -1 or 0 for non-stair terrain")
  radius = points[..., :2].abs().amax(-1)
  index = ((radius - inner_radius) / step_width).floor().long() + 1
  index = torch.where(radius <= inner_radius, 0, index).clamp(0, rings)
  valid = radius <= inner_radius + rings * step_width + 1e-5
  while isinstance(direction, torch.Tensor) and direction.ndim < index.ndim:
    direction = direction.unsqueeze(-1)
  height = direction * index.to(points.dtype) * rise[:, None, None]
  return height, valid


def support(points, rise, inner_radius, step_width, rings, direction, tolerance=.014):
  height, valid = pyramid_tread_height(points, rise, inner_radius, step_width, rings, direction)
  on_tread = valid & ((points[..., 2] - height).abs() <= tolerance)
  denominator = valid.sum(-1).clamp_min(1)
  return on_tread.sum(-1).to(points.dtype) / denominator


class StairTracker:
  def __init__(self, command, env, bank):
    self.direction = torch.tensor(
      [{"stairs_up": 1., "stairs_down": -1.}.get(name, 0.) for name in bank],
      device=env.device,
    )
    spec = next(bank[name] for name in ("stairs_up", "stairs_down") if name in bank)
    generator = env.scene.terrain.cfg.terrain_generator
    terrain_size = generator.size[0] - 2 * spec.border_width
    self.width = spec.step_width
    self.rings = int((terrain_size - spec.platform_width) / (2 * spec.step_width))
    self.inner_radius = (terrain_size - 2 * self.rings * self.width) / 2
    self.low, self.high = spec.step_height_range
    self.site_ids = command.robot.data.indexing.site_ids[command.feet]
    self.grid = torch.tensor(
      [(x, y, .002) for x in torch.linspace(-.09, .09, 10).tolist()
       for y in (-.025, -.0125, 0., .0125, .025)],
      device=env.device,
    )
    self.total = torch.zeros(env.num_envs, 5, device=env.device)
    self.snapshot = self.total.clone()
    self.age = torch.zeros(env.num_envs, 2, device=env.device)
    self.cost = torch.zeros(env.num_envs, device=env.device)
    self.balance = torch.zeros(env.num_envs, device=env.device)

  def reset(self, ids):
    self.total[ids] = 0
    self.age[ids] = 0

  def update(self, env, command, contacts):
    terrain = env.scene.terrain
    direction = self.direction[terrain.terrain_types]
    row_fraction = terrain.terrain_levels.to(torch.float32) / max(1, terrain.terrain_origins.shape[0] - 1)
    rise = self.low + (self.high - self.low) * row_fraction
    data = command.robot.data.data
    xyz = data.site_xpos[:, self.site_ids] - terrain.env_origins[:, None]
    matrices = data.site_xmat[:, self.site_ids].reshape(-1, 2, 3, 3)
    points = xyz[:, :, None] + torch.einsum("gi,nbij->nbgj", self.grid, matrices)
    ratio = support(points, rise, self.inner_radius, self.width, self.rings, direction)
    contact = contacts[:, :2] > 0
    self.age = (self.age + 1) * contact
    radius = xyz[..., :2].abs().amax(-1)
    valid_foot = radius <= self.inner_radius + self.rings * self.width
    loaded = (self.age >= 2) & (self.age <= 8) & valid_foot & (direction[:, None] != 0)
    active = loaded.any(1)
    gravity = command.robot.data.projected_gravity_b
    tilt_sq = gravity[:, :2].square().sum(1)
    gyro = env.scene["robot/imu_ang_vel"].data
    sway_sq = gyro[:, :2].square().sum(1)
    self.cost = (((1 - ratio).square() * loaded).sum(1) /
                 loaded.sum(1).clamp_min(1)) * active
    self.balance = (tilt_sq + .025 * sway_sq) * active
    self.total += torch.stack(
      ((ratio * loaded).sum(1), loaded.sum(1).float(), tilt_sq * active,
       sway_sq * active, active.float()), dim=1,
    )
    self.snapshot.copy_(self.total)


def placement(env):
  return env.command_manager.get_term("twist").stairs.cost


def balance(env):
  return env.command_manager.get_term("twist").stairs.balance
