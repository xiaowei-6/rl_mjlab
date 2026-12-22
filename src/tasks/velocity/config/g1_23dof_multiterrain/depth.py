"""Optional head-depth observations for paired teacher/student data collection.

The MJCF mount follows unitree_ros g1_23dof_rev_1_0, subject to hardware calibration.
Teacher PPO does not enable rendering; call add_depth_student_observations when
collecting paired data. Students use only actor + depth.
"""

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.sensor import CameraSensorCfg


@dataclass(frozen=True)
class HeadDepthCfg:
  # Fixed head mesh is part of torso_link in the 23-DoF MJCF.
  camera_name: str = "robot/d435"
  fovy: float = 58.0
  width: int = 64
  height: int = 48
  near: float = 0.15
  far: float = 4.0
  history_length: int = 4
  max_delay_steps: int = 2
  d435: bool = False


def head_camera_quaternion(downward_pitch_deg: float):
  """MuJoCo camera looks along -Z; image right is robot -Y."""
  angle = math.radians(downward_pitch_deg)
  right = np.array([0.0, -1.0, 0.0])
  forward = np.array([math.cos(angle), 0.0, -math.sin(angle)])
  up = np.cross(right, forward)
  rotation = np.column_stack((right, up, -forward))
  quat = np.zeros(4)
  mujoco.mju_mat2Quat(quat, rotation.ravel())
  return tuple(float(v) for v in quat)


def normalized_depth(env, sensor_name: str, near: float, far: float):
  """Metric ray range to finite [B,1,H,W], invalid pixels use far code 1.

  Rendered depth is retained as a camera image, never substituted with oracle
  height-map values. This function does not mutate the shared render buffer.
  Installed mujoco_warp renders distance along normalized rays (radial range),
  not optical-axis Z depth. Convert real Z depth to range before this pipeline,
  or explicitly convert simulation range to Z using calibrated camera rays.
  """
  depth = env.scene[sensor_name].data.depth
  if depth is None:
    raise RuntimeError("Head camera must render depth")
  valid = torch.isfinite(depth) & (depth >= near) & (depth <= far)
  depth = torch.where(valid, depth, far)
  return ((depth.clamp(near, far) - near) / (far - near)).permute(0, 3, 1, 2)


def d435_depth(env, sensor_name, near, far):
  """Approximate D435 optical Z, stereo uncertainty, holes and 30 Hz sample hold."""
  raw = env.scene[sensor_name].data.depth[..., 0]
  if not hasattr(env, "_d435_rays"):
    h, w = raw.shape[-2:]
    x = (torch.arange(w, device=raw.device) + .5 - w / 2) / (h / 2)
    y = (torch.arange(h, device=raw.device) + .5 - h / 2) / (h / 2)
    t = math.tan(math.radians(29))
    env._d435_rays = (1 + t*t*(x.square() + y[:, None].square())).rsqrt()
    env._d435_frame = torch.ones_like(raw)
  z = raw * env._d435_rays
  valid = torch.isfinite(z) & (z >= near) & (z <= far)
  z = torch.where(valid, z, far)
  edge = torch.nn.functional.max_pool2d(z[:, None], 3, 1, 1)[:, 0] - z > .12
  # Heuristic noise in metres, to be fitted on the target camera.
  z = z + torch.randn_like(z) * (.001 + .002 * z.square())
  valid &= torch.rand_like(z) > (.005 + .12 * edge.float())
  z = torch.where(valid, (z * 1000).round() / 1000, far)
  image = (z.clamp(near, far) - near) / (far - near)
  k = env.episode_length_buf
  rate = 30 * env.step_dt
  update = (k == 0) | ((k * rate).floor() > ((k - 1) * rate).floor())
  env._d435_frame = torch.where(update[:, None, None], image, env._d435_frame)
  return env._d435_frame[:, None]


def add_depth_student_observations(env_cfg, camera: HeadDepthCfg | None = None):
  """Add paired observations without giving the student oracle information.

  depth: [B,T,1,H,W], oldest to newest, with independent observation latency.
  The observation manager clears history/delay buffers on each episode reset.
  Rendering currently happens at the simulator sensing rate; delay is not a
  lower render frequency. Profile memory before increasing environment count.
  """
  camera = camera or HeadDepthCfg()
  if not 0 < camera.near < camera.far or camera.history_length < 1:
    raise ValueError("Require 0 < near < far and positive history_length")
  if any(s.name == "head_depth" for s in env_cfg.scene.sensors):
    raise ValueError("head_depth is already configured")
  env_cfg.scene.sensors += (
    CameraSensorCfg(
      name="head_depth",
      camera_name=camera.camera_name,
      fovy=camera.fovy,
      width=camera.width,
      height=camera.height,
      data_types=("depth",),
      use_textures=False,
      enabled_geom_groups=(0, 2),  # Realistic robot self-occlusion is visible.
    ),
  )
  env_cfg.observations["depth"] = ObservationGroupCfg(
    terms={
      "image": ObservationTermCfg(
        func=d435_depth if camera.d435 else normalized_depth,
        params={"sensor_name": "head_depth", "near": camera.near, "far": camera.far},
        history_length=camera.history_length,
        flatten_history_dim=False,
        delay_min_lag=0,
        delay_max_lag=camera.max_delay_steps,
      )
    },
    concatenate_terms=True,
    history_length=None,
    enable_corruption=False,
  )
