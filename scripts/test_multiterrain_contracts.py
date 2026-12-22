"""CPU regressions for reward frames, material mixing and observation contracts.

Run: python -m unittest discover -s scripts -p test_multiterrain_contracts.py
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import mujoco
import numpy as np
import torch
from tensordict import TensorDict

from src.tasks.velocity.config.g1_23dof_multiterrain.course import (
  CourseCommand,
  corridor_heading,
  course_end,
  trench_clearance,
)
from src.tasks.velocity.config.g1_23dof_multiterrain.depth import (
  head_camera_quaternion,
  normalized_depth,
)
from src.tasks.velocity.config.g1_23dof_multiterrain.env_cfgs import (
  configure_terrain_materials,
)
from src.tasks.velocity.config.g1_23dof_multiterrain.models import TerrainEncoderModel
from src.tasks.velocity.config.g1_23dof_multiterrain.rewards import (
  terrain_relative_foot_clearance,
  torso_height_penalty,
)


class Contracts(unittest.TestCase):
  def test_monitor_requires_all_seeds_and_zero_budget_keeps_training(self):
    import json

    from scripts import g1_refine
    def result(path, seed):
      accepted = path.name == "model_1.pt"
      return dict(seed=seed, success=1.0, fall=0.0,
                  weakest=1.0 if accepted else .7,
                  cells={"trench/0": 1.0 if accepted else .7}, passed=accepted)
    with tempfile.TemporaryDirectory() as temporary:
      root = Path(temporary)
      (root / "start.toml").write_text("[train]\nlanding_weight = 4.0\n")
      with patch.object(g1_refine, "ROOT", root), \
           patch.object(g1_refine, "validate", side_effect=result) as validate, \
           patch.object(g1_refine, "train", return_value=Path("model_1.pt")) as train:
        g1_refine.monitor(Path("model_0.pt"), budget=0, rounds=1, num_envs=2)
      self.assertEqual(validate.call_count, 6)
      train.assert_called_once()
      status = json.loads((root / "status.json").read_text())
      self.assertTrue(status["accepted"])
      self.assertEqual(status["state"], "accepted")
      self.assertIsNone(status["remaining"])

  def test_compact_bank_and_legacy_configurations(self):
    import tomllib
    from pathlib import Path

    import g1
    cfg = tomllib.loads(Path("g1.toml").read_text())
    expected = {"plane", "slope_up", "slope_down", "stairs_up", "stairs_down",
                "trench", "grass", "rough_noise", "small_box"}
    for student in (False, True):
      for training in (False, True):
        ec, _ = g1.configure(cfg, training, student, 2)
        bank = ec.scene.terrain.terrain_generator
        self.assertEqual(set(bank.sub_terrains), expected)
        self.assertEqual((bank.num_rows, bank.num_cols), (6, 9))
    del cfg["terrain_set"]
    ec, _ = g1.configure(cfg, False, False, 2)
    self.assertEqual(len(ec.scene.terrain.terrain_generator.sub_terrains), 13)

  def test_compact_stairs_height_range(self):
    from src.tasks.velocity.config.g1_23dof_multiterrain.terrain_cfg import (
      multiterrain_train_cfg,
    )
    for hard in (False, True):
      bank = multiterrain_train_cfg(test=hard)
      for name in ("stairs_up", "stairs_down"):
        self.assertEqual(bank.sub_terrains[name].step_height_range, (0.03, 0.18))

  def test_compact_geometry_compiles_at_all_difficulties(self):
    from src.tasks.velocity.config.g1_23dof_multiterrain.terrain_cfg import (
      multiterrain_train_cfg,
    )
    for hard in (False, True):
      bank = multiterrain_train_cfg(test=hard)
      for name, terrain in bank.sub_terrains.items():
        terrain.size = bank.size
        for difficulty in np.linspace(0., 1., 6):
          with self.subTest(hard=hard, terrain=name, difficulty=difficulty):
            spec = mujoco.MjSpec()
            spec.worldbody.add_body(name="terrain")
            output = terrain.function(difficulty, spec, np.random.default_rng(42))
            self.assertTrue(np.isfinite(output.origin).all())
            self.assertGreater(spec.compile().ngeom, 0)
            if name == "grass":
              geom = output.geometries[0].geom
              self.assertGreaterEqual(geom.friction[0], .55)
              self.assertLessEqual(geom.friction[0], .85)
              self.assertEqual(geom.priority, 3)

  def test_pyramid_seams_and_routes(self):
    from src.tasks.velocity.config.g1_23dof_multiterrain.terrain_cfg import (
      multiterrain_train_cfg,
    )
    for hard in (False, True):
      bank = multiterrain_train_cfg(test=hard)
      for name, terrain in bank.sub_terrains.items():
        terrain.size = bank.size
        for row in range(6):
          spec = mujoco.MjSpec()
          spec.worldbody.add_body(name="terrain")
          tile = terrain.function((row + .5) / 6, spec, np.random.default_rng(42))
          model = spec.compile()
          data = mujoco.MjData(model)
          mujoco.mj_forward(model, data)

          def height(x, y):
            ray = mujoco.mj_ray(model, data, np.array([x, y, 3.]),
                                np.array([0., 0., -1.]), None, 1, -1,
                                np.zeros(1, dtype=np.int32))
            self.assertGreaterEqual(ray, 0, (name, row, x, y))
            return 3 - ray

          with self.subTest(hard=hard, terrain=name, row=row):
            for edge in (.01, 7.99):
              for t in (*np.linspace(.02, 7.98, 21), 3.4):
                self.assertAlmostEqual(height(edge, t), 0., places=5)
                self.assertAlmostEqual(height(t, edge), 0., places=5)
            x, y, z = tile.origin
            self.assertAlmostEqual(height(x, y), z, places=5)
            if name.startswith(("stairs_", "slope_")):
              path = [height(x + dx, y) for dx in np.linspace(0, terrain.goal_distance, 131)]
              self.assertAlmostEqual(path[-1], 0., places=5)
              sign = 1 if name.endswith("_up") else -1
              delta = sign * np.diff(path)
              self.assertGreaterEqual(delta.min(), -1e-5)
              if name.startswith("stairs_"):
                np.testing.assert_allclose(delta[delta > .001], [.03 * (row + 1)] * 6, atol=1e-5)
              else:
                self.assertGreater(abs(z), .05)

  def test_acceptance_checks_every_focus_level(self):
    from scripts.g1_validate import score
    names = ["trench", "stairs_up", "stairs_down", "plane"]
    rows = [dict(terrain=name, level=level, success=True, fall=False)
            for name in names for level in range(6) for _ in range(10)]
    for i in range(2):
      rows[i]["success"] = False
    self.assertTrue(score(rows, names, 10)["passed"])
    rows[2]["success"] = False
    rows[3]["success"] = False
    self.assertFalse(score(rows, names, 10)["passed"])
    with self.assertRaises(ValueError):
      score(rows[:-1], names, 10)

  def course_env(self, *, foot_z=0.0, contact=0):
    device = "cpu"
    class Scene(NS):
      def __getitem__(self, key):
        return getattr(self, key)

    zeros = lambda: torch.zeros(1, device=device)
    bools = lambda: torch.zeros(1, dtype=torch.bool, device=device)
    robot_data = NS(
      root_link_pos_w=torch.tensor([[1.1, 0.0, 0.8]]),
      site_pos_w=torch.tensor([[[1.1, 0.0, foot_z], [1.1, 0.0, foot_z]]]),
      root_link_lin_vel_b=torch.tensor([[0.6, 0.0, 0.0]]),
      root_link_lin_vel_w=torch.tensor([[0.6, 0.0, 0.0]]),
      root_link_ang_vel_b=torch.zeros(1, 3),
    )
    command = NS(
      robot=NS(data=robot_data),
      goal=torch.tensor([1.0]),
      stable=torch.tensor([0.18]),
      outside=bools(),
      feet=torch.tensor([0, 1]),
      passed=bools(),
      dipped=bools(),
      trench_contact=bools(),
      trench_event=zeros(),
      lateral_cost=zeros(),
      collision_frames=zeros(),
      stats=torch.zeros(1, 4),
      command=torch.tensor([[0.6, 0.0, 0.0]]),
      error=zeros(),
      turn_error=zeros(),
      distance=zeros(),
      request=zeros(),
      vx_sum=zeros(),
      progress=zeros(),
      success=bools(),
      trench_col=0,
      trench_far=None,
    )
    terms = {"fall": bools(), "time_out": bools()}
    env = NS(
      command_manager=NS(get_term=lambda name: command),
      scene=Scene(
        terrain=NS(env_origins=torch.zeros(1, 3), terrain_types=torch.tensor([0])),
        feet_ground_contact=NS(data=NS(found=torch.full((1, 2), contact))),
        non_foot_terrain_contact=NS(data=NS(found=torch.zeros(1, 2))),
      ),
      termination_manager=NS(get_term=lambda name: terms[name]),
      step_dt=0.02,
      episode_length_buf=torch.tensor([10]),
    )
    return env, command

  def test_eval_snapshot_survives_auto_reset(self):
    env, command = self.course_env()
    course_end(env)
    command.success.zero_()
    command.passed.zero_()
    result = CourseCommand.results(command, 0)
    self.assertTrue(result["success"])
    self.assertTrue(result["passed"])
    self.assertFalse(result["below_ground_support"])
    env, command = self.course_env(foot_z=-0.1, contact=1)
    course_end(env)
    command.trench_contact.zero_()
    result = CourseCommand.results(command, 0)
    self.assertFalse(result["success"])
    self.assertTrue(result["below_ground_support"])

  def test_trench_landing_requires_clean_support_once(self):
    for z, expected in [(0.0, 50.0), (-0.1, 0.0)]:
      env, cmd = self.course_env(foot_z=z, contact=1)
      cmd.trench_far = torch.tensor([1.0])
      cmd.landed = torch.tensor([False])
      env.scene.terrain.terrain_levels = torch.tensor([0])
      course_end(env)
      self.assertEqual(cmd.landing.item(), expected)
      course_end(env)
      self.assertEqual(cmd.landing.item(), 0.0)

  def test_trench_clearance_is_local_to_gap_and_terrain(self):
    env, cmd = self.course_env(foot_z=0.0)
    terrain = env.scene.terrain
    terrain.cfg = NS(terrain_generator=NS(sub_terrains={"trench": NS(approach=1.0)}))
    terrain.terrain_levels = torch.tensor([0])
    cmd.trench_far = torch.tensor([1.3])
    self.assertGreater(trench_clearance(env).item(), 0.0)
    cmd.robot.data.site_pos_w[:, :, 2] = .08
    self.assertEqual(trench_clearance(env).item(), 0.0)
    cmd.robot.data.site_pos_w[:, :, 2] = 0
    cmd.robot.data.site_pos_w[:, :, 0] = .8
    self.assertEqual(trench_clearance(env).item(), 0.0)
    cmd.robot.data.site_pos_w[:, :, 0] = 1.1
    terrain.terrain_types[:] = 1
    self.assertEqual(trench_clearance(env).item(), 0.0)

  def test_corridor_heading_only_guides_directed_commands(self):
    env, cmd = self.course_env()
    cmd.robot.data.root_link_quat_w = torch.tensor([[1., 0., 0., 0.]])
    self.assertEqual(corridor_heading(env).item(), 0.)
    cmd.robot.data.root_link_quat_w = torch.tensor([[.70710678, 0., 0., .70710678]])
    self.assertAlmostEqual(corridor_heading(env).item(), 1., places=5)
    cmd.goal.zero_()
    self.assertEqual(corridor_heading(env).item(), 0.)

  def test_trench_pass_reward_is_one_impulse(self):
    env, command = self.course_env()
    course_end(env)
    self.assertEqual(command.trench_event.item(), 50.0)
    course_end(env)
    self.assertEqual(command.trench_event.item(), 0.0)

  def test_trench_bottom_contact_suppresses_pass_reward(self):
    env, command = self.course_env(foot_z=-0.1, contact=1)
    course_end(env)
    self.assertTrue(command.dipped.item())
    self.assertFalse(command.terrain_ok.item())
    self.assertTrue(command.tracking_ok.item())
    self.assertEqual(command.trench_miss.item(), 50.0)
    course_end(env)
    self.assertEqual(command.trench_miss.item(), 0.0)
    self.assertEqual(command.trench_event.item(), 0.0)

  def reward_env(self, shift=0., contact=False, miss=False):
    feet = torch.tensor([[[0., 0., .05 + shift], [0., 0., .05 + shift]]])
    return NS(scene={
      "robot": NS(data=NS(site_pos_w=feet, site_lin_vel_w=torch.ones(1, 2, 3),
                         body_link_pos_w=torch.tensor([[[0., 0., .8 + shift]]]))),
      "scan": NS(data=NS(hit_pos_w=torch.tensor([[[0., 0., shift], [0., 0., shift]]]),
                        distances=torch.full((1, 2), -1. if miss else .5))),
      "contact": NS(data=NS(found=torch.full((1, 2), int(contact)))),
    }, command_manager=NS(get_command=lambda name: torch.tensor([[1., 0., 0.]])))

  def clearance(self, **kwargs):
    return terrain_relative_foot_clearance(
      self.reward_env(**kwargs), ("scan", "scan"), "contact", NS(name="robot", site_ids=[0, 1])
    )

  def test_clearance_is_translation_invariant(self):
    self.assertGreater(self.clearance().item(), 0.)
    for shift in (-2., 1.5):
      torch.testing.assert_close(self.clearance(), self.clearance(shift=shift))
    self.assertEqual(self.clearance(contact=True).item(), 0.)
    self.assertEqual(self.clearance(miss=True).item(), 0.)

  def test_flight_has_no_world_zero_height_target(self):
    for shift in (-2., 1.5):
      result = torso_height_penalty(self.reward_env(shift), "contact",
                                    NS(name="robot", site_ids=[0, 1], body_ids=[0]))
      self.assertEqual(result.item(), 0.)

  def test_real_contact_uses_ground_friction(self):
    for priority, friction in ((0, 1.), (3, .4)):
      spec = mujoco.MjSpec.from_string(f'''<mujoco><worldbody>
      <body name="terrain"><geom type="plane" size="1 1 .1"
        priority="{priority}" friction="{friction} .005 .0001"/></body>
      <body pos="0 0 .09"><freejoint/><geom type="sphere" size=".1"
        priority="1" friction="1.6 .005 .0001"/></body>
      </worldbody></mujoco>''')
      configure_terrain_materials(spec)
      model = spec.compile()
      data = mujoco.MjData(model)
      mujoco.mj_forward(model, data)
      self.assertGreater(data.ncon, 0)
      self.assertEqual(data.contact[0].dim, 3)
      np.testing.assert_allclose(data.contact[0].friction[:2], friction)

  def test_depth_orientation_and_invalid_pixels(self):
    matrix = np.zeros(9)
    mujoco.mju_quat2Mat(matrix, np.array(head_camera_quaternion(25)))
    forward = -matrix.reshape(3, 3)[:, 2]
    self.assertGreater(forward[0], .8)
    self.assertLess(forward[2], 0.)
    raw = torch.tensor([[[[float('nan')], [0.]], [[1.], [float('inf')]]]])
    env = NS(scene={"camera": NS(data=NS(depth=raw))})
    result = normalized_depth(env, "camera", .15, 4.)
    self.assertEqual(tuple(result.shape), (1, 1, 2, 2))
    self.assertTrue(torch.isfinite(result).all())
    self.assertEqual(result[0, 0, 0, 0].item(), 1.)
    self.assertTrue(torch.isnan(raw[0, 0, 0, 0]))  # Render buffer not mutated.

  def test_spatial_and_legacy_encoder_export_agree(self):
    obs = TensorDict({"actor": torch.randn(2, 80),
                      "terrain_scan": torch.randn(2, 1, 17, 24)}, batch_size=[2])
    for encoder in ("cnn", "cnn_spatial"):
      model = TerrainEncoderModel(obs, {"actor": ["actor", "terrain_scan"]},
                                  "actor", 23, cnn_cfg={"encoder_type": encoder})
      model.eval()
      with torch.no_grad():
        expected = model(obs)
        actual = model.as_onnx()(obs["actor"], obs["terrain_scan"])
      self.assertEqual(tuple(actual.shape), (2, 23))
      torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
  unittest.main()
