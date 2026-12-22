"""Short-window recurrent depth policy. No hidden state crosses episode resets."""

import torch
from torch import nn
from torch.nn import functional as F


class DepthStudent(nn.Module):
  def __init__(self, proprio, actions):
    super().__init__()
    self.vision = nn.Sequential(
      nn.Conv2d(1, 16, 5, 2, 2),
      nn.ELU(),
      nn.Conv2d(16, 32, 3, 2, 1),
      nn.ELU(),
      nn.Conv2d(32, 32, 3, 2, 1),
      nn.ELU(),
      nn.AdaptiveAvgPool2d((3, 4)),
      nn.Flatten(),
    )
    self.gru = nn.GRU(32 * 3 * 4, 96, batch_first=True)
    self.project = nn.Linear(96, 64)
    # Transfer the teacher's proprioceptive controller. Only the terrain
    # representation is missing at deployment. No scan enters this network.
    self.register_buffer("mean", torch.zeros(proprio))
    self.register_buffer("scale", torch.ones(proprio))
    self.head = nn.Sequential(
      nn.Linear(proprio + 64, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
      nn.Linear(256, 128), nn.ELU(), nn.Linear(128, actions),
    )
    self.context = nn.Sequential(nn.Linear(proprio, 128), nn.ELU(), nn.Linear(128, 64))

  @torch.no_grad()
  def initialize(self, teacher):
    self.mean.copy_(teacher.obs_normalizer.mean)
    self.scale.copy_(teacher.obs_normalizer.std + teacher.obs_normalizer.eps)
    self.head.load_state_dict(teacher.mlp.state_dict())

  def forward(self, proprio, depth):
    # Retain recent images and span the approach without running the CNN on every frame.
    if depth.shape[1] > 8:
      depth = torch.cat((depth[:, :-4:8], depth[:, -4:]), dim=1)
    n, t = depth.shape[:2]
    encoded = self.vision(depth.reshape(n * t, 1, *depth.shape[-2:]))
    _, hidden = self.gru(encoded.reshape(n, t, -1))
    proprio = (proprio - self.mean) / self.scale
    z = F.elu(self.project(hidden[-1]) + self.context(proprio))
    return self.head(torch.cat((proprio, z), dim=-1)), z


def restore_distillation_state(student, averaged, optimizer, resume, learning_rate):
  """Restore online/EMA networks and optimizer before continuing a distillation run."""
  online = resume.get("online", resume.get("student"))
  averaged_state = resume.get("student", online)
  if online is None:
    raise ValueError("Student checkpoint contains no network weights")
  student.load_state_dict(online, strict=True)
  averaged.module.load_state_dict(averaged_state, strict=True)
  if "optimizer" not in resume or "step" not in resume:
    raise ValueError("Student checkpoint is missing optimizer or step")
  optimizer.load_state_dict(resume["optimizer"])
  optimizer.param_groups[0]["lr"] = learning_rate
  averaged.n_averaged.fill_(int(resume["step"]))
  return int(resume["step"])


def distill(env, teacher, student, settings, folder, resume, *, run=None):
  from torch.utils.tensorboard import SummaryWriter

  cfg = settings["student"]
  train = settings["train"]
  if not resume:
    student.initialize(teacher)
  student.head.requires_grad_(False)
  optimizer = torch.optim.Adam([p for p in student.parameters() if p.requires_grad],
                               lr=cfg["learning_rate"])
  # Average late updates to avoid choosing a noisy final minibatch.
  averaged = torch.optim.swa_utils.AveragedModel(
    student, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.993)
  )
  start = restore_distillation_state(student, averaged, optimizer, resume,
                                     cfg["learning_rate"]) if resume else 0
  curriculum = getattr(env.unwrapped, "multiterrain_curriculum", None)
  if resume and curriculum is not None and resume.get("curriculum") is not None:
    curriculum.load_state_dict(resume["curriculum"])
    env.reset()
  obs = env.get_observations()
  teacher.eval().requires_grad_(False)
  course = env.unwrapped.command_manager.get_term("twist")
  terrain = env.unwrapped.scene.terrain
  with SummaryWriter(str(folder)) as writer:
    for step in range(start + 1, train["student_steps"] + 1):
      with torch.no_grad():
        features = teacher.get_latent(obs)
        latent = features[:, -64:]
        # A slightly faster expert approach encourages longer steps over
        # wide gaps. Only the label uses the training-only gap location.
        boost = cfg.get("approach_boost", 0.)
        near = course.robot.data.root_link_pos_w[:, 0] - terrain.env_origins[:, 0]
        crossing = (terrain.terrain_types == course.trench_col) & (near > .20) & (near < 1.55)
        if boost:
          expert = obs.clone(False)
          expert["actor"] = obs["actor"].clone()
          # velocity_command immediately precedes five previous actions.
          vx = -(5 * env.num_actions + 3)
          window = ((1.45 - near) / .35).clamp(0, 1) * ((near - .2) / .3).clamp(0, 1)
          expert["actor"][:, vx] += boost * window * crossing * (terrain.terrain_levels >= 3)
          features = teacher.get_latent(expert)
        target = teacher.mlp(features)
      pred, z = student(obs["actor"], obs["depth"])
      action_loss = F.mse_loss(pred, target)
      feature_loss = F.smooth_l1_loss(z, latent)
      # Extra supervision only, no simulator labels are inputs to the student.
      weight = 1. + crossing.float() * (1. + 3. * (terrain.terrain_levels >= 4).float())
      if train.get("wide_speed"):
        stairs = tuple(terrain.cfg.terrain_generator.sub_terrains).index("stairs_up")
        hard = (terrain.terrain_types == stairs) & (terrain.terrain_levels >= 4)
        weight += 2. * hard.float() * ((near > .4) & (near < 3.2))
      per_action = (pred - target).square().mean(1)
      per_feature = F.smooth_l1_loss(z, latent, reduction="none").mean(1)
      loss = ((per_action + cfg["feature_weight"] * per_feature) * weight).sum() / weight.sum()
      if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite student loss at {step}")
      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
      optimizer.step()
      averaged.update_parameters(student)
      beta = max(0.0, 1 - (step - 1) / max(1, cfg["mix_steps"]))
      with torch.no_grad():
        mask = torch.rand(len(pred), 1, device=pred.device) < beta
        obs, _, _, _ = env.step(torch.where(mask, target, pred))
      if step == 1 or step % 100 == 0:
        metrics = {
          "student/action_mse": action_loss.item(),
          "student/feature_loss": feature_loss.item(),
          "student/teacher_fraction": beta,
        }
        for key, value in metrics.items():
          writer.add_scalar(key, value, step)
        if run is not None:
          metrics["Perf/run_env_steps"] = (step - start) * len(pred)
          run.log({**metrics, "iteration": step}, step=step, commit=True)
        print(
          f"step={step} mse={action_loss.item():.5f} teacher={beta:.3f}", flush=True
        )
      if step % train["save_interval"] == 0 or step == train["student_steps"]:
        torch.save(
          dict(
            stage="student", student=averaged.module.state_dict(),
            online=student.state_dict(),
            optimizer=optimizer.state_dict(),
            step=step,
            curriculum=(curriculum.state_dict() if curriculum is not None else None),
            config=settings,
          ),
          folder / f"model_{step}.pt",
        )
