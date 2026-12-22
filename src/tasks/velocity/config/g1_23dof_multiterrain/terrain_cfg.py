"""Local terrain presets built with MJLab's SubTerrain/TerrainGenerator API.

Each tile owns its supporting surface. No global plane is added: that would
fill trenches and the pits of held-out stepping-stone terrain.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import mujoco
import numpy as np
from mjlab.terrains import (
  BoxFlatTerrainCfg,
  BoxInvertedPyramidStairsTerrainCfg,
  BoxPyramidStairsTerrainCfg,
  BoxRandomGridTerrainCfg,
  HfPyramidSlopedTerrainCfg,
  HfRandomUniformTerrainCfg,
  SubTerrainCfg,
  TerrainGeneratorCfg,
)
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput


def _lerp(bounds, difficulty):
  return bounds[0] + float(np.clip(difficulty, 0, 1)) * (bounds[1] - bounds[0])


class _PyramidCourse:
  # MJLab draws a random difficulty within each row. Pin the six physical
  # levels so the end rows really exercise 3 cm and 18 cm risers.
  goal_distance = 3.25

  def function(self, difficulty, spec, rng):
    row = min(5, max(0, int(difficulty * 6)))
    return super().function(row / 5, spec, rng)


class UpStairs(_PyramidCourse, BoxInvertedPyramidStairsTerrainCfg):
  """Spawn in the central depression and climb outward."""


class DownStairs(_PyramidCourse, BoxPyramidStairsTerrainCfg):
  """Spawn on the central summit and descend outward."""


class PyramidSlope(_PyramidCourse, HfPyramidSlopedTerrainCfg):
  """Use MJLab's signed heightfield and central spawn."""


def _box(body, *, center, half_size):
  geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=center, size=half_size)
  geom.rgba = (0.45, 0.52, 0.58, 1)
  return geom


def _slab(spec, size, x0=0.0, x1=None, top=0.0, bottom=-0.4):
  x1 = size[0] if x1 is None else x1
  return TerrainGeometry(
    geom=_box(
      spec.body("terrain"),
      center=((x0 + x1) / 2, size[1] / 2, (top + bottom) / 2),
      half_size=((x1 - x0) / 2, size[1] / 2, (top - bottom) / 2),
    )
  )


def _ramp(spec, size, x0, x1, z0, z1, *, lateral=False):
  """An exact bounded wedge, unlike rotating an entire box outside its tile."""
  bottom = min(z0, z1) - 0.4
  width = size[0] if lateral else size[1]
  vertices = np.array(
    [
      [x0, 0, bottom],
      [x1, 0, bottom],
      [x1, width, bottom],
      [x0, width, bottom],
      [x0, 0, z0],
      [x1, 0, z1],
      [x1, width, z1],
      [x0, width, z0],
    ]
  )
  if lateral:
    vertices = vertices[:, [1, 0, 2]]
  mesh = spec.add_mesh(
    name=f"mt_ramp_{len(list(spec.meshes))}", uservert=vertices.ravel().tolist()
  )
  geom = spec.body("terrain").add_geom(
    type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name
  )
  geom.rgba = (0.38, 0.55, 0.65, 1)
  return TerrainGeometry(geom=geom)


@dataclass(kw_only=True)
class DirectionalSlopeTerrainCfg(SubTerrainCfg):
  angle_range_deg: tuple[float, float]
  direction: Literal["slope_up", "slope_down", "lateral_slope"]

  def function(self, difficulty, spec, rng):
    del rng
    lateral = self.direction == "lateral_slope"
    length = self.size[1] if lateral else self.size[0]
    # Flat launch, prescribed-angle ramp, landing, matching return ramp.
    # All tile edges return to z=0 without an artificial vertical cliff.
    a, b, c, d = np.array([0.35, 0.60, 0.70, 0.95]) * length
    rise = (b - a) * np.tan(np.deg2rad(_lerp(self.angle_range_deg, difficulty)))
    if self.direction == "slope_down":
      rise = -rise
    segments = [
      (0, a, 0, 0),
      (a, b, 0, rise),
      (b, c, rise, rise),
      (c, d, rise, 0),
      (d, length, 0, 0),
    ]
    geoms = [_ramp(spec, self.size, *segment, lateral=lateral) for segment in segments]
    # Cross-slope walking follows x on the inclined y strip; spawning on the
    # flat y border would let the policy avoid the lateral slope altogether.
    origin = (
      [self.size[0] / 2, (a + b) / 2, rise / 2]
      if lateral
      else [a - 0.9, self.size[1] / 2, 0]
    )
    return TerrainOutput(origin=np.array(origin), geometries=geoms)


@dataclass(kw_only=True)
class DirectionalStairsTerrainCfg(SubTerrainCfg):
  step_height_range: tuple[float, float]
  step_depth_range: tuple[float, float] = (0.25, 0.40)
  step_count_range: tuple[int, int] = (3, 10)
  direction: Literal["stairs_up", "stairs_down"] = "stairs_up"

  def function(self, difficulty, spec, rng):
    height = _lerp(self.step_height_range, difficulty)
    # Higher difficulty: taller, shallower and more steps.
    depth = np.clip(
      _lerp(self.step_depth_range[::-1], difficulty) + rng.uniform(-0.02, 0.02),
      *self.step_depth_range,
    )
    count = round(_lerp(self.step_count_range, difficulty))
    start = 2.8
    if start + count * depth > self.size[0] - 0.8:
      raise ValueError("Stair flight does not fit with launch/landing platforms")
    ascending = self.direction == "stairs_up"
    initial = 0.0 if ascending else count * height
    bottom = -0.4
    geoms = [_slab(spec, self.size, 0, start, initial, bottom)]
    for i in range(count):
      top = (i + 1) * height if ascending else (count - i - 1) * height
      geoms.append(
        _slab(spec, self.size, start + i * depth, start + (i + 1) * depth, top, bottom)
      )
    final = count * height if ascending else 0.0
    geoms.append(
      _slab(spec, self.size, start + count * depth, self.size[0], final, bottom)
    )
    return TerrainOutput(
      origin=np.array([start - 0.9, self.size[1] / 2, initial]), geometries=geoms
    )


@dataclass(kw_only=True)
class ScaledRoughNoiseTerrainCfg(SubTerrainCfg):
  height_range: tuple[float, float] = (0.01, 0.08)
  spatial_scale_range: tuple[float, float] = (0.10, 0.40)
  # 0.10 m cells keep large torso/leg collision geoms below Warp's
  # 50-triangle hfield collision-pair limit. The policy scan remains 0.10 m.
  horizontal_scale: float = 0.10
  vertical_scale: float = 0.005
  border_width: float = 0.4
  platform_width: float = 1.6
  flush_edges: bool = False

  def function(self, difficulty, spec, rng):
    amplitude = _lerp(self.height_range, difficulty)
    # Small spatial scales and greater amplitude are harder.
    scale = max(
      self.horizontal_scale,
      round(_lerp(self.spatial_scale_range[::-1], difficulty), 6),
    )
    cfg = HfRandomUniformTerrainCfg(
      size=self.size,
      noise_range=(0, amplitude),
      noise_step=self.vertical_scale,
      downsampled_scale=scale,
      horizontal_scale=self.horizontal_scale,
      vertical_scale=self.vertical_scale,
      border_width=self.border_width,
    )
    output = cfg.function(difficulty, spec, rng)
    field = output.geometries[0].hfield
    # Official TerrainGeometry carries the field, including its normalized data.
    if field is None:
      field = spec.hfield(output.geometries[0].geom.hfieldname)
    data = np.asarray(field.userdata).reshape(field.nrow, field.ncol).copy()
    field.size = [self.size[0] / 2, self.size[1] / 2, amplitude, max(amplitude, 0.1)]
    x = np.linspace(0, self.size[0], field.ncol)
    y = np.linspace(0, self.size[1], field.nrow)
    xx, yy = np.meshgrid(x, y)
    radius = np.maximum(abs(xx - self.size[0] / 2), abs(yy - self.size[1] / 2))
    blend = np.clip((radius - self.platform_width / 2) / 0.3, 0, 1)
    data = 0.5 * (1 - blend) + np.clip(data, 0, 1) * blend
    if self.flush_edges:
      # Spline undershoot can raise the normalized border above z=0.
      data *= np.clip((min(self.size) / 2 - self.border_width - radius) / 0.3, 0, 1)
      # MuJoCo normalizes each heightfield by its peak during compilation.
      data[radius <= self.platform_width / 2] = .5 * data.max()
      data /= max(data.max(), 1e-8)
    field.userdata = data.ravel().tolist()
    output.origin = np.array([self.size[0] / 2, self.size[1] / 2, amplitude / 2])
    return output


@dataclass(kw_only=True)
class LowFrictionRoughTerrainCfg(ScaledRoughNoiseTerrainCfg):
  friction_range: tuple[float, float] = (0.35, 0.75)

  def function(self, difficulty, spec, rng):
    output = super().function(difficulty, spec, rng)
    # Lower friction at higher difficulty, not the other way around.
    friction = _lerp(self.friction_range[::-1], difficulty)
    for entry in output.geometries:
      entry.geom.friction = [friction, 0.005, 0.0001]
      entry.geom.priority = 3  # Above robot priority 1; also marks this material.
      entry.geom.condim = 3
      entry.geom.solref = [0.025, 1.0]
    return output


@dataclass(kw_only=True)
class GrassTerrainCfg(LowFrictionRoughTerrainCfg):
  """Rigid short-grass approximation with mild unevenness and lower friction.

  Does not model blades, soil deformation or compliant contact.
  """
  height_range: tuple[float, float] = (0.005, 0.02)
  spatial_scale_range: tuple[float, float] = (0.20, 0.40)
  friction_range: tuple[float, float] = (0.55, 0.85)

  def function(self, difficulty, spec, rng):
    output = super().function(difficulty, spec, rng)
    for entry in output.geometries:
      entry.geom.rgba = (0.24, 0.43, 0.18, 1.)
    return output


@dataclass(kw_only=True)
class TrenchTerrainCfg(SubTerrainCfg):
  end_margin: float = 0.0
  center_x: float = 3.4
  approach: float = 1.0
  width_range: tuple[float, float] = (0.15, 0.45)
  depth_range: tuple[float, float] = (0.05, 0.30)

  def function(self, difficulty, spec, rng):
    del rng
    width, depth = (
      _lerp(self.width_range, difficulty),
      _lerp(self.depth_range, difficulty),
    )
    center = self.center_x
    # No slab across the top of the trench: floor is deliberately below ground.
    geoms = [
      _slab(spec, self.size, 0, center - width / 2),
      _slab(
        spec, self.size, center - width / 2, center + width / 2, -depth, -depth - 0.4
      ),
      _slab(spec, self.size, center + width / 2),
    ]
    if self.end_margin:
      for y in (self.end_margin / 2, self.size[1] - self.end_margin / 2):
        geoms.append(TerrainGeometry(geom=_box(
          spec.body("terrain"), center=(center, y, -depth / 2),
          half_size=(width / 2, self.end_margin / 2, depth / 2),
        )))
    return TerrainOutput(
      origin=np.array([center - width / 2 - self.approach, self.size[1] / 2, 0]), geometries=geoms
    )


@dataclass(kw_only=True)
class SmallBoxTerrainCfg(SubTerrainCfg):
  height_range: tuple[float, float] = (0.03, 0.12)
  width_range: tuple[float, float] = (0.10, 0.30)
  spacing_range: tuple[float, float] = (0.30, 1.00)
  border_width: float = 0.4
  platform_width: float = 1.6

  def function(self, difficulty, spec, rng):
    geoms = [_slab(spec, self.size)]
    # spacing is clear edge-to-edge distance, not center-to-center distance.
    spacing = _lerp(self.spacing_range[::-1], difficulty)
    width = _lerp(self.width_range, difficulty)
    height = _lerp(self.height_range, difficulty)
    pitch = width + spacing
    for x in np.arange(
      self.border_width + width / 2, self.size[0] - self.border_width, pitch
    ):
      for y in np.arange(
        self.border_width + width / 2, self.size[1] - self.border_width, pitch
      ):
        if (
          max(abs(x - self.size[0] / 2), abs(y - self.size[1] / 2))
          < self.platform_width / 2 + width / 2
        ):
          continue
        h = rng.uniform(self.height_range[0], height)
        geoms.append(
          TerrainGeometry(
            geom=_box(
              spec.body("terrain"),
              center=(x, y, h / 2),
              half_size=(width / 2, width / 2, h / 2),
            )
          )
        )
    return TerrainOutput(
      origin=np.array([self.size[0] / 2, self.size[1] / 2, 0]), geometries=geoms
    )


@dataclass(kw_only=True)
class CurbTerrainCfg(SubTerrainCfg):
  height_range: tuple[float, float] = (0.03, 0.12)
  width_range: tuple[float, float] = (0.10, 0.30)

  def function(self, difficulty, spec, rng):
    del rng
    height, width = (
      _lerp(self.height_range, difficulty),
      _lerp(self.width_range, difficulty),
    )
    center = 3.4
    geoms = [
      _slab(spec, self.size),
      TerrainGeometry(
        geom=_box(
          spec.body("terrain"),
          center=(center, self.size[1] / 2, height / 2),
          half_size=(width / 2, self.size[1] / 2, height / 2),
        )
      ),
    ]
    return TerrainOutput(
      origin=np.array([center - width / 2 - 1.0, self.size[1] / 2, 0]), geometries=geoms
    )


@dataclass(kw_only=True)
class MixedSequenceTerrainCfg(SubTerrainCfg):
  """A continuous flat -> slope -> landing -> stairs down -> rough course."""

  test: bool = False

  def function(self, difficulty, spec, rng):
    slope = _lerp((12, 15) if self.test else (5, 10), difficulty)
    step = _lerp((0.13, 0.18) if self.test else (0.05, 0.12), difficulty)
    # Choose ramp length to exactly meet a three-step descent.
    top = 3 * step
    start = 2.8
    end = start + top / np.tan(np.deg2rad(slope))
    depth = _lerp((0.40, 0.25), difficulty)
    landing = end + 0.4
    rough_start = landing + 3 * depth
    if rough_start > self.size[0] - 0.8:
      raise ValueError("Mixed course exceeds tile length")
    geoms = [
      _slab(spec, self.size, 0, start),
      _ramp(spec, self.size, start, end, 0, top),
      _slab(spec, self.size, end, landing, top),
    ]
    for i in range(3):
      geoms.append(
        _slab(
          spec,
          self.size,
          landing + i * depth,
          landing + (i + 1) * depth,
          (2 - i) * step,
        )
      )
    geoms.append(_slab(spec, self.size, rough_start))
    # Positive-height irregular blocks rest on the floor after the descent.
    for x in np.arange(rough_start + 0.15, self.size[0] - 0.15, 0.25):
      for y in np.arange(0.3, self.size[1] - 0.2, 0.3):
        h = rng.uniform(0.01, _lerp((0.02, 0.06), difficulty))
        geoms.append(
          TerrainGeometry(
            geom=_box(
              spec.body("terrain"), center=(x, y, h / 2), half_size=(0.10, 0.12, h / 2)
            )
          )
        )
    return TerrainOutput(
      origin=np.array([start - 0.9, self.size[1] / 2, 0]), geometries=geoms
    )


def multiterrain_train_cfg(*, seed=None, play=False, test=False, legacy=False, pyramid=True):
  """Play preserves training geometry; only explicit test uses harder ranges."""
  del play
  slope_range = (12.0, 15.0) if test else (5.0, 10.0)
  step_range = (0.13, 0.18) if test else (0.05, 0.12)
  sub_terrains = {
    "plane": BoxFlatTerrainCfg(),
    **{
      name: DirectionalSlopeTerrainCfg(direction=name, angle_range_deg=slope_range)
      for name in ("slope_up", "slope_down", "lateral_slope")
    },
    **{
      name: DirectionalStairsTerrainCfg(direction=name, step_height_range=step_range)
      for name in ("stairs_up", "stairs_down")
    },
    "rough_noise": ScaledRoughNoiseTerrainCfg(),
    "cobblestone": BoxRandomGridTerrainCfg(
      grid_width=0.3,
      grid_height_range=(0.01, 0.08),
      platform_width=1.6,
      border_width=0.4,
    ),
    "low_friction_rough": LowFrictionRoughTerrainCfg(height_range=(0.01, 0.04)),
    "trench": TrenchTerrainCfg(),
    "small_box": SmallBoxTerrainCfg(),
    "curb": CurbTerrainCfg(),
    "mixed_sequence": MixedSequenceTerrainCfg(test=test),
  }
  if not legacy:
    # Compact bank shared by teacher and depth student. Historical banks remain
    # available only for reproducing archived configurations.
    sub_terrains = {
      "plane": BoxFlatTerrainCfg(),
      **{name: DirectionalSlopeTerrainCfg(
        direction=name, angle_range_deg=(10., 15.) if test else (3., 10.)
      ) for name in ("slope_up", "slope_down")},
      **{name: DirectionalStairsTerrainCfg(
        direction=name,
        step_height_range=(0.03, 0.18),
        step_depth_range=(0.28, 0.40), step_count_range=(3, 6),
      ) for name in ("stairs_up", "stairs_down")},
      "trench": TrenchTerrainCfg(
        width_range=(0.20, 0.30) if test else (0.10, 0.24),
        depth_range=(0.10, 0.20) if test else (0.05, 0.15),
      ),
      "grass": GrassTerrainCfg(),
      "rough_noise": ScaledRoughNoiseTerrainCfg(
        height_range=(0.02, 0.06) if test else (0.01, 0.04),
        spatial_scale_range=(0.20, 0.40),
      ),
      "small_box": SmallBoxTerrainCfg(
        height_range=(0.04, 0.08) if test else (0.02, 0.06),
        width_range=(0.15, 0.25), spacing_range=(0.55, 1.0),
      ),
    }
    if pyramid:
      # Six risers: five 32 cm rings plus MJLab's central platform.
      # The last riser is 2.80 m from spawn, leaving 1.20 m of flat ground.
      for name, cls in (("stairs_up", UpStairs), ("stairs_down", DownStairs)):
        sub_terrains[name] = cls(
          step_height_range=(0.03, 0.18), step_width=0.32,
          platform_width=2.2, border_width=1.2,
        )
      gradients = tuple(np.tan(np.deg2rad((12, 16) if test else (3, 12))))
      for name in ("slope_up", "slope_down"):
        sub_terrains[name] = PyramidSlope(
          slope_range=gradients, inverted=name == "slope_up",
          platform_width=1.0, border_width=1.2, horizontal_scale=0.1,
        )
      sub_terrains["trench"].end_margin = 0.6
      for name in ("rough_noise", "grass"):
        sub_terrains[name].flush_edges = True
  return TerrainGeneratorCfg(
    seed=seed,
    curriculum=True,
    size=(8.0, 8.0),
    border_width=10.0,
    num_rows=6,
    num_cols=len(sub_terrains),
    sub_terrains=sub_terrains,
    difficulty_range=(0.0, 1.0),
    add_lights=True,
  )


def multiterrain_unseen_cfg(
  *, seed: int | None = 3026, play: bool = False
) -> TerrainGeneratorCfg:
  """Return held-out terrain types for zero-shot evaluation."""
  from mjlab.terrains import (
    BoxNarrowBeamsTerrainCfg,
    BoxSteppingStonesTerrainCfg,
    BoxTiltedGridTerrainCfg,
    HfPerlinNoiseTerrainCfg,
    HfWaveTerrainCfg,
  )

  return TerrainGeneratorCfg(
    seed=seed,
    curriculum=True,
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=4 if play else 8,
    num_cols=6,
    sub_terrains={
      "perlin_noise": HfPerlinNoiseTerrainCfg(
        proportion=1.0,
        height_range=(0.02, 0.10),
        octaves=4,
        persistence=0.3,
        lacunarity=2.0,
        scale=8.0,
        horizontal_scale=0.1,
        # Match the collision mesh resolution used by training hfields.
        resolution=0.10,
        border_width=0.5,
      ),
      "stepping_stones": BoxSteppingStonesTerrainCfg(
        proportion=1.0,
        stone_size_range=(0.45, 0.75),
        stone_distance_range=(0.15, 0.30),
        stone_height=0.10,
        stone_height_variation=0.04,
        stone_size_variation=0.10,
        floor_depth=0.30,
        displacement_range=0.05,
        platform_width=1.5,
        border_width=0.5,
      ),
      "narrow_beams": BoxNarrowBeamsTerrainCfg(
        proportion=1.0,
        num_beams=10,
        beam_width_range=(0.30, 0.55),
        beam_height=0.12,
        spacing=0.65,
        platform_width=1.5,
        border_width=0.5,
        floor_depth=0.30,
      ),
      "tilted_grid": BoxTiltedGridTerrainCfg(
        proportion=1.0,
        grid_width=0.8,
        tilt_range_deg=12.0,
        height_range=0.08,
        platform_width=1.5,
        border_width=0.5,
        floor_depth=0.30,
      ),
      "pyramid_slope": HfPyramidSlopedTerrainCfg(
        proportion=1.0,
        slope_range=(float(np.tan(np.deg2rad(12))), float(np.tan(np.deg2rad(15)))),
        platform_width=2.0,
        border_width=0.5,
      ),
      "wave": HfWaveTerrainCfg(
        proportion=1.0,
        amplitude_range=(0.02, 0.08),
        num_waves=3,
        border_width=0.5,
      ),
    },
    difficulty_range=(0.0, 1.0),
    add_lights=True,
  )
