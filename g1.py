"""G1 23DoF teacher and depth student. Experiment settings live in g1.toml."""

import argparse
import json
import tomllib
from dataclasses import asdict
from datetime import datetime
from pathlib import Path


class IterationLogger:
  """Mirror one RSL-RL log call to one W&B history row."""

  # TensorBoard keeps all diagnostics, including reward terms and timing.
  visible = {
    "Train/mean_reward", "Train/mean_episode_length",
    "Episode_Metrics/episode_success", "Episode_Metrics/episode_fall",
    "Episode_Metrics/xy_error_mps", "Episode_Metrics/yaw_error_radps",
    "Loss/value", "Policy/mean_std",
  }

  def __init__(self, logger, run, env):
    self.env = env
    self.logger = logger
    self.run = run

  def __getattr__(self, name):
    return getattr(self.logger, name)

  def log(self, it, *args, **kwargs):
    writer = self.logger.writer
    if writer is None:
      return
    self.metrics = {}
    self.writer = writer
    self.logger.writer = self
    try:
      self.logger.log(it, *args, **kwargs)
    finally:
      self.logger.writer = writer
    # Snapshot integer stages after the rollout. RSL-RL averages reset logs,
    # which can produce fractional levels on promotion/demotion iterations.
    terrain = self.env.multiterrain_curriculum
    if terrain.mode == "adaptive" or terrain.selected_level is not None:
      for name, level in zip(terrain.type_names, terrain.levels.tolist(), strict=True):
        self.metrics[f"TerrainLevel/{name}"] = (
          level if terrain.selected_level is None else terrain.selected_level
        )
    self.metrics["Curriculum/command_vel/level"] = self.env.velocity_command_curriculum.level
    self.metrics["Perf/run_env_steps"] = self.logger.tot_timesteps
    self.run.log({**self.metrics, "iteration": it}, step=it, commit=True)

  def add_scalar(self, tag, scalar_value, global_step, *args, **kwargs):
    self.writer.add_scalar(tag, scalar_value, global_step, *args, **kwargs)
    if tag in self.visible:
      self.metrics[tag] = float(scalar_value)


def checkpoint(root, settings, role):
  name = settings["checkpoints"][role]
  path = (
    Path(name)
    if name != "latest"
    else max(
      (root / role).glob("*/model_*.pt"),
      key=lambda p: p.stat().st_mtime_ns,
      default=None,
    )
  )
  if not path or not path.is_file():
    raise FileNotFoundError(
      f"No {role} checkpoint. Set [checkpoints].{role} in g1.toml or train {role} first."
    )
  print(f"{role}: {path}")
  return path


def configure(cfg, training, student, n):
  from src.tasks.velocity.config.g1_23dof_multiterrain import (
    depth,
    env_cfgs,
    rl_cfg,
    terrain_cfg,
  )
  from src.tasks.velocity.config.g1_23dof_multiterrain.policy_cfg import (
    set_terrain_encoder,
  )

  train = cfg["train"]
  opt = train if training else cfg["test"]
  profile = "train" if training else opt["profile"]
  if profile not in ("train", "hard", "unseen") or train["sampling"] not in (
    "adaptive",
    "random",
  ):
    raise ValueError("Invalid profile or sampling in g1.toml")
  factory = (
    env_cfgs.unitree_g1_23dof_multiterrain_unseen_env_cfg
    if profile == "unseen"
    else env_cfgs.unitree_g1_23dof_multiterrain_env_cfg
  )
  env = factory(play=not training, curriculum_mode=train["sampling"])
  env.seed = cfg["seed"] if training else opt["seed"]
  env.scene.num_envs = n
  terrain_set = cfg.get("terrain_set", "legacy")
  if terrain_set not in ("pyramid", "compact", "legacy"):
    raise ValueError("terrain_set must be pyramid, compact or legacy")
  if profile != "unseen":
    env.scene.terrain.terrain_generator = terrain_cfg.multiterrain_train_cfg(
      test=profile == "hard", legacy=terrain_set == "legacy", pyramid=terrain_set == "pyramid"
    )
  if terrain_set == "pyramid":
    from src.tasks.velocity.config.g1_23dof_multiterrain.course import steering_command
    env.commands["twist"].heading_gain = cfg.get("heading_gain", 1.5)
    env.observations["actor"].terms["velocity_command"].func = steering_command
  stairs = cfg.get('stairs', {})
  if terrain_set == 'pyramid' and profile != 'unseen' and stairs:
    from mjlab.managers.reward_manager import RewardTermCfg

    from src.tasks.velocity.config.g1_23dof_multiterrain import foothold
    env.commands['twist'].stair_tracking = True
    if training:
      env.commands['twist'].speed_scale = stairs['speed_scale']
      env.curriculum['terrain_sampling'].params['stair_share'] = stairs['share']
      env.curriculum['terrain_sampling'].params['hard_stair_fraction'] = stairs.get('hard_share', .40)
      env.curriculum['terrain_sampling'].params['max_stair_level_fraction'] = stairs.get('max_level_share', .20)
      env.curriculum['terrain_sampling'].params['up_stair_fraction'] = stairs.get('up_share', .50)
      env.rewards['stair_placement'] = RewardTermCfg(func=foothold.placement,weight=-stairs['placement'])
      env.rewards['stair_balance'] = RewardTermCfg(func=foothold.balance,weight=-stairs['balance'])
  gen = env.scene.terrain.terrain_generator
  gen.seed = env.seed
  names = opt["terrains"] or list(gen.sub_terrains)
  if len(set(names)) != len(names) or not set(names) <= set(gen.sub_terrains):
    raise ValueError(f"Choose distinct terrain names from {list(gen.sub_terrains)}")
  gen.sub_terrains = {name: gen.sub_terrains[name] for name in names}
  gen.num_cols = len(names)
  level = opt["level"]
  if not -1 <= level < gen.num_rows or not isinstance(level, int):
    raise ValueError(f"level must be -1..{gen.num_rows - 1}")
  row = None if level < 0 else level
  if training:
    env.commands["twist"].wide_speed = train.get("wide_speed", False)
    env.commands["twist"].balanced_speed = train.get("balanced_speed", False)
    env.commands["twist"].cruise_fraction = train.get("cruise_fraction", 0.)
    if "forward_fraction" in train:
      fraction = float(train["forward_fraction"])
      if not 0 <= fraction <= 1:
        raise ValueError("forward_fraction must be between 0 and 1")
      env.commands["twist"].forward_fraction = fraction
    for param, term in (("progress_weight", "progress"),
                        ("tracking_weight", "base_velocity_tracking"),
                        ("yaw_tracking_weight", "yaw_velocity_tracking")):
      if param in train:
        env.rewards[term].weight = float(train[param])
    if "landing_weight" in train:
      env.rewards["trench_landing"].weight = float(train["landing_weight"])
    if "trench_miss_weight" in train:
      env.rewards["trench_miss"].weight = float(train["trench_miss_weight"])
    if "trench_clearance_weight" in train:
      env.rewards["trench_clearance"].weight = float(train["trench_clearance_weight"])
    if "trench_probability" in train:
      env.curriculum["terrain_sampling"].params["trench_probability"] = float(train["trench_probability"])
    if "hard_trench_fraction" in train:
      env.curriculum["terrain_sampling"].params["hard_trench_fraction"] = float(train["hard_trench_fraction"])
    if "corridor_heading_weight" in train:
      env.rewards["corridor_heading"].weight = float(train["corridor_heading_weight"])
    if "lateral_weight" in train:
      env.rewards["lateral_drift"].weight = float(train["lateral_weight"])
    if student:
      env.curriculum["terrain_sampling"].params["mode"] = "random"
      if terrain_set == "pyramid" and "trench" in names and len(names) == 9:
        env.curriculum["terrain_sampling"].params.update(
          trench_probability=cfg["student"].get("trench_share", .28),
          hard_trench_fraction=cfg["student"].get("hard_share", .30),
        )
        env.commands["twist"].cruise_fraction = cfg["student"].get("cruise_fraction", 0.)
    for term in env.curriculum.values():
      term.params.update(
        window_size=train["window"], min_episodes=train["min_episodes"]
      )
    env.curriculum["terrain_sampling"].params.update(terrain_level=row)
    env.curriculum["command_vel"].params.update(update_interval=train["min_episodes"])
  else:
    env.events["randomize_terrain"].params["terrain_level"] = row
    if opt["speed"] >= 0:
      env.commands["twist"].test_speed = opt["speed"]
  if student:
    camera = cfg["student"]
    depth.add_depth_student_observations(
      env,
      depth.HeadDepthCfg(
        d435=camera.get("d435", False),
        width=camera["width"],
        height=camera["height"],
        fovy=camera["fovy"],
        history_length=camera["frames"],
        max_delay_steps=camera["max_delay"],
      ),
    )
  agent = rl_cfg.unitree_g1_23dof_multiterrain_teacher_ppo_runner_cfg()
  # Keep local events without enabling the runner's file uploads.
  agent.logger = "tensorboard"
  agent.save_interval = train["save_interval"]
  if "learning_rate" in train:
    agent.algorithm.learning_rate = float(train["learning_rate"])
    agent.algorithm.schedule = "fixed"
  if "entropy_coef" in train:
    agent.algorithm.entropy_coef = float(train["entropy_coef"])
  set_terrain_encoder(agent, train["encoder"])
  return env, agent


def evaluate(env, policy, count, folder):
  import torch

  raw = env.unwrapped
  terrain = raw.scene.terrain
  names = tuple(terrain.cfg.terrain_generator.sub_terrains)
  cmd = raw.command_manager.get_term("twist")
  if count < 1:
    raise ValueError("test.episodes must be positive")
  # Preallocate quotas. Early falls cannot crowd slower successful runs out.
  quotas = torch.arange(env.num_envs, device=raw.device)
  remaining = (count + env.num_envs - 1 - quotas) // env.num_envs
  records = []
  obs = env.get_observations()
  with torch.inference_mode():
    while len(records) < count:
      types = terrain.terrain_types.clone()
      levels = terrain.terrain_levels.clone()
      obs, _, done, _ = env.step(policy(obs))
      complete = done.bool() & (remaining > 0)
      remaining -= complete.long()
      for i in complete.nonzero().flatten().tolist():
        name = names[int(types[i])]
        result = cmd.results(i)
        if cmd.cfg.test_speed == 0 or cmd.goals[int(types[i])] <= 0:
          result["passed"] = None
        if name != "trench":
          result["below_ground_support"] = None
        records.append(dict(
          terrain=name, level=int(levels[i]),
          fall=bool(raw.termination_manager.get_term("fall")[i]), **result,
        ))
  (folder / "episodes.json").write_text(json.dumps(records, indent=2))
  for name in names:
    rows = [r for r in records if r["terrain"] == name]
    if rows:
      print(
        name,
        len(rows),
        {
          k: round(sum(r[k] for r in rows) / len(rows), 4)
          for k in ("success", "passed", "fall", "xy_error", "yaw_error", "vx")
          if rows[0][k] is not None
        },
      )


def depth_policy(vec, path, role):
  import torch

  from src.tasks.velocity.config.g1_23dof_multiterrain.student import DepthStudent

  state = torch.load(path, map_location=vec.device, weights_only=True)
  if state.get("stage") != role:
    raise ValueError(f"{path} is not a {role} checkpoint")
  weights = state["student"] if role == "student" else {
    k.removeprefix("student."): v for k, v in state["actor_state_dict"].items()
    if k.startswith("student.")
  }
  net = DepthStudent(vec.get_observations()["actor"].shape[-1], vec.num_actions).to(vec.device)
  net.load_state_dict(weights)
  net.eval()

  class DepthPolicy:
    """Student policy that also exposes the latest camera input to the viewer."""

    last_depth = None

    def __call__(self, obs):
      self.last_depth = obs["depth"][:, -1, 0].detach().clone()
      return net(obs["actor"], obs["depth"])[0]

    def reset(self):
      self.last_depth = None

  return DepthPolicy()


def student_viewer_class():
  """Create the Viser student viewer with a separate policy-input depth tab."""
  import numpy as np
  from mjlab.viewer import ViserPlayViewer

  class StudentViserViewer(ViserPlayViewer):
    def setup(self):
      super().setup()
      self._last_frame = None
      with self._server.gui.add_folder("Student Depth", order=-1):
        self._student_depth_image = self._server.gui.add_image(
          image=np.zeros((192, 256, 3), dtype=np.uint8),
          label="D435 | 0.15 m black · 4 m / invalid white",
          format="png",
        )

    def tick(self):
      rendered = super().tick()
      depth = getattr(self.policy, "last_depth", None)
      idx = self._scene.env_idx
      if rendered and (depth is not self._last_frame or idx != getattr(self, "_depth_idx", None)):
        self._last_frame, self._depth_idx = depth, idx
        if depth is None:
          self._student_depth_image.image = np.zeros((192, 256, 3), dtype=np.uint8)
          return rendered
        frame = depth[idx].float().cpu().numpy()
        gray = (np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8)
        gray = np.repeat(np.repeat(gray, 4, axis=0), 4, axis=1)
        self._student_depth_image.image = np.repeat(gray[:, :, None], 3, axis=-1)
      return rendered

  return StudentViserViewer


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("mode", choices=["train", "play", "eval"])
  parser.add_argument("role", choices=["teacher", "student", "finetune"])
  parser.add_argument("-n", "--num-envs", type=int)
  parser.add_argument("--view", choices=["none", "native", "viser", "video"])
  parser.add_argument("--config", type=Path, default=Path("g1.toml"))
  parser.add_argument("--checkpoint", type=Path,
                      help="Load this checkpoint directly instead of the config's checkpoint entry")
  parser.add_argument("--random-commands", action="store_true",
                      help="In play mode, periodically sample vx/vy/yaw-rate across the training bounds")
  parser.add_argument("--command-interval", type=float, default=5.0,
                      help="Seconds between randomized command samples (default: 5)")
  args = parser.parse_args()
  training = args.mode == "train"
  student = args.role != "teacher"
  tuning = args.role == "finetune"
  if args.random_commands and args.mode != "play":
    parser.error("--random-commands is available only in play mode")
  if args.command_interval <= 0:
    parser.error("--command-interval must be positive")
  view = args.view or (
    ("viser" if student else "native") if args.mode == "play" else "none"
  )
  if (view in ("native", "viser")) != (args.mode == "play"):
    parser.error("play uses native/viser, train and eval use none/video")
  n = (
    args.num_envs
    if args.num_envs is not None
    else ((32 if student else 512) if training else 1)
  )
  if n < 1:
    parser.error("num-envs must be positive")
  cfg = tomllib.loads(args.config.read_text())
  if args.random_commands:
    # A negative test speed leaves CourseCommand.test_speed unset. The wrapper
    # below then replaces its course-specific forward command with full-range
    # body-frame velocity samples, including reverse and lateral motion.
    cfg["test"]["speed"] = -1
  root = Path(cfg["output"])
  train = cfg["train"]
  needs_teacher = (training and student) or (not training and not student)
  direct_checkpoint = args.checkpoint.resolve(strict=True) if args.checkpoint else None
  teacher_file = (
    direct_checkpoint if direct_checkpoint and not student
    else checkpoint(root, cfg, "teacher") if needs_teacher else None
  )
  student_file = None
  if student and not training and direct_checkpoint:
    student_file = direct_checkpoint
  elif student and not training:
    student_file = checkpoint(root, cfg, args.role)
  elif training and tuning and not train["resume"]:
    student_file = checkpoint(root, cfg, "student")
  if training and train["resume"]:
    if student:
      student_file = Path(train["resume"])
    else:
      teacher_file = Path(train["resume"])
  import torch
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper

  from src.tasks.velocity.config.g1_23dof_multiterrain.student import (
    DepthStudent,
    distill,
  )
  from src.tasks.velocity.rl.runner import VelocityOnPolicyRunner

  device = cfg["device"]
  if device == "auto":
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
  ec, agent = configure(cfg, training, student, n)
  if args.random_commands:
    # The fixed interval makes command changes easy to see in the viewer.
    ec.commands["twist"].resampling_time_range = (
      args.command_interval, args.command_interval
    )
  stairs = cfg.get('stairs', {})
  if training and stairs:
    ec.curriculum['terrain_sampling'].params['stair_share'] = float(stairs['share'])
    ec.curriculum['terrain_sampling'].params['hard_stair_fraction'] = float(stairs.get('hard_share', .40))
    ec.curriculum['terrain_sampling'].params['max_stair_level_fraction'] = float(stairs.get('max_level_share', .20))
    ec.curriculum['terrain_sampling'].params['up_stair_fraction'] = float(stairs.get('up_share', .50))
  folder = (
    root
    / (args.role if training else args.mode)
    / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
  )
  folder.mkdir(parents=True)
  (folder / "g1.toml").write_bytes(args.config.read_bytes())
  (folder / "run.json").write_text(
    json.dumps(
      dict(
        mode=args.mode,
        role=args.role,
        envs=n,
        device=device,
        teacher=teacher_file,
        student=student_file,
      ),
      default=str,
    )
  )
  print(folder, device, n, flush=True)
  env = ManagerBasedRlEnv(
    cfg=ec, device=device, render_mode="rgb_array" if view == "video" else None
  )
  run = None
  try:
    if args.random_commands:
      import types

      command_term = env.command_manager.get_term("twist")
      original_resample = command_term._resample_command

      def resample_full_range(term, env_ids):
        original_resample(env_ids)
        count = len(env_ids)
        term.vel_command_b[env_ids, 0] = torch.empty(count, device=term.device).uniform_(-1.0, 2.0)
        term.vel_command_b[env_ids, 1] = torch.empty(count, device=term.device).uniform_(-1.0, 1.0)
        term.vel_command_b[env_ids, 2] = torch.empty(count, device=term.device).uniform_(-1.0, 1.0)

      command_term._resample_command = types.MethodType(resample_full_range, command_term)
    if training and cfg.get("wandb", {}).get("enabled", False):
      import wandb

      run = wandb.init(
        project=cfg["wandb"]["project"],
        name=f"{args.role}-{folder.name}",
        dir=str((folder.parent / ".wandb").resolve()),
        job_type=args.role,
        save_code=False,
        config={"envs": n, "seed": ec.seed, "train": train, "student": cfg["student"],
                "terrain_set": cfg.get("terrain_set", "legacy")},
        sync_tensorboard=False,
      )
      run.define_metric("iteration")
      run.define_metric("*", step_metric="iteration")
    if view == "video":
      from mjlab.utils.wrappers import VideoRecorder

      env = VideoRecorder(
        env,
        video_folder=folder / "videos",
        step_trigger=lambda t: t % 5000 == 0,
        video_length=250,
        disable_logger=True,
      )
    if training and stairs and hasattr(env, 'multiterrain_curriculum'):
      env.multiterrain_curriculum.stair_share = float(stairs['share'])
      env.multiterrain_curriculum.hard_stair_fraction = float(stairs.get('hard_share', .40))
      env.multiterrain_curriculum.max_stair_level_fraction = float(stairs.get('max_level_share', .20))
      env.multiterrain_curriculum.up_stair_fraction = float(stairs.get('up_share', .50))
    vec = RslRlVecEnvWrapper(env)
    if tuning and training:
      from src.tasks.velocity.config.g1_23dof_multiterrain.finetune import finetune
      finetune(vec, agent, cfg, folder, teacher_file, student_file, run)
      return
    if not student or training:
      runner = VelocityOnPolicyRunner(
        vec, asdict(agent), str(folder) if training and not student else None, device
      )
      if teacher_file:
        runner.load(
          str(teacher_file),
          load_cfg=None if training and not student else {"actor": True},
          map_location=device,
          reset_curriculum=training and train.get("reset_curriculum", False),
        )
      if training and not student:
        if run is not None:
          runner.logger = IterationLogger(runner.logger, run, vec.unwrapped)
        if teacher_file:
          runner.current_learning_iteration += 1
          runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
          if "learning_rate" in train:
            runner.alg.learning_rate = float(train["learning_rate"])
            for group in runner.alg.optimizer.param_groups:
              group["lr"] = runner.alg.learning_rate
          # Apply restored curriculum before the first rollout.
          vec.reset()
        if train.get("terrain_only", False):
          if not teacher_file:
            raise ValueError("terrain_only requires a trained teacher")
          actor = runner.alg.actor
          actor.requires_grad_(False)
          actor.terrain_encoder.requires_grad_(True)
          print("Training terrain encoder and critic, fixed action head", flush=True)
        runner.learn(
          num_learning_iterations=train["teacher_iterations"],
          init_at_random_ep_len=False,
        )
        return
      policy = runner.get_inference_policy(device=device)
    if student and training:
      net = DepthStudent(vec.get_observations()["actor"].shape[-1], vec.num_actions).to(
        device
      )
      state = None
      if student_file:
        state = torch.load(student_file, map_location=device, weights_only=True)
        net.load_state_dict(state.get("online", state["student"]))
      distill(vec, policy, net, cfg, folder, state, run=run)
      return
    if student:
      policy = depth_policy(vec, student_file, args.role)

    if args.mode == "eval":
      evaluate(vec, policy, cfg["test"]["episodes"], folder)
    else:
      from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

      viewer = NativeMujocoViewer if view == "native" else ViserPlayViewer
      if student and view == "viser":
        viewer = student_viewer_class()
      viewer(vec, policy).run()
  finally:
    if training and not student and "runner" in locals():
      writer = getattr(runner.logger, "writer", None)
      if writer is not None:
        writer.close()
    if run is not None:
      import sys

      run.finish(exit_code=int(sys.exc_info()[0] is not None))
    env.close()


if __name__ == "__main__":
  main()
