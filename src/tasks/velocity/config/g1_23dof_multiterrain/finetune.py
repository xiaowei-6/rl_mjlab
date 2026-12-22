"""Depth-only PPO actor with a privileged critic during training."""
import torch
from mjlab.rl.runner import MjlabOnPolicyRunner
from rsl_rl.models.mlp_model import MLPModel
from torch import nn

from .student import DepthStudent


class DepthActor(MLPModel):
  def __init__(self, obs, obs_groups, obs_set, output_dim, distribution_cfg, **kwargs):
    super().__init__(obs, {obs_set: ["actor"]}, obs_set, output_dim,
                     distribution_cfg=distribution_cfg, obs_normalization=False)
    self.mlp = nn.Identity()
    self.student = DepthStudent(self.obs_dim, output_dim)

  def get_latent(self, obs, masks=None, hidden_state=None):
    return self.student(obs["actor"], obs["depth"])[0]


class DepthRunner(MjlabOnPolicyRunner):
  def save(self, path, infos=None):
    state = self.alg.save()
    state.update(stage="finetune", iter=self.current_learning_iteration,
                 infos=infos or {})
    torch.save(state, path)

  def load(self, path, load_cfg=None, map_location=None, strict=True):
    state = torch.load(path, map_location=map_location, weights_only=False)
    if state.get("stage") == "student" and "student" in state:
      self.alg.actor.student.load_state_dict(state["student"], strict=strict)
      return 0
    return super().load(path, load_cfg=load_cfg, map_location=map_location, strict=strict)


def finetune(vec, agent, cfg, folder, teacher_file, student_file, run):
  from dataclasses import asdict

  from g1 import IterationLogger

  opt = cfg["finetune"]
  agent.actor.class_name = f"{__name__}:DepthActor"
  agent.actor.cnn_cfg = None
  agent.actor.distribution_cfg["init_std"] = opt["std"]
  agent.obs_groups["actor"] = ("actor", "depth")
  agent.algorithm.learning_rate = opt["learning_rate"]
  agent.algorithm.schedule = "fixed"
  agent.algorithm.entropy_coef = 0.
  agent.algorithm.num_learning_epochs = 3
  agent.algorithm.num_mini_batches = 8
  agent.save_interval = opt["save_interval"]
  runner = DepthRunner(vec, asdict(agent), str(folder), str(vec.device))
  if cfg["train"]["resume"]:
    runner.load(str(student_file), map_location=vec.device)
    runner.current_learning_iteration += 1
    for group in runner.alg.optimizer.param_groups:
      group["lr"] = opt["learning_rate"]
  else:
    runner.load(str(teacher_file), load_cfg={"critic": True}, map_location=vec.device)
    state = torch.load(student_file, map_location=vec.device, weights_only=True)
    runner.alg.actor.student.load_state_dict(state["student"])
    runner.current_learning_iteration = 1
  if opt.get("freeze_encoder", False):
    for module in (runner.alg.actor.student.vision, runner.alg.actor.student.gru,
                   runner.alg.actor.student.project, runner.alg.actor.student.context):
      module.requires_grad_(False)
  if run is not None:
    runner.logger = IterationLogger(runner.logger, run, vec.unwrapped)
  runner.learn(opt["iterations"])
