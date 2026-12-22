"""Episode-boundary terrain sampling, with checkpointable adaptive statistics."""

from __future__ import annotations

from collections import deque
from typing import Literal

import torch
from mjlab.managers.curriculum_manager import CurriculumTermCfg

CurriculumMode = Literal["fixed", "random", "adaptive"]

# Semantic fixed stages, distinct from generator difficulty rows.
FIXED_STAGES = (
  ("plane",),
  ("rough_noise",),
  ("slope_up", "slope_down", "lateral_slope"),
  ("grass", "rough_noise", "cobblestone", "low_friction_rough"),
  ("stairs_up", "stairs_down", "small_box", "curb"),
  ("trench", "mixed_sequence"),
)


def bounded_probabilities(values, floors, ceiling):
  """Euclidean projection onto a simplex with individual lower bounds."""
  if float(floors.sum()) > 1.0 or ceiling * values.numel() < 1.0:
    raise ValueError("Infeasible terrain probability bounds")
  if bool((floors > ceiling).any()) or not bool(torch.isfinite(values).all()):
    raise ValueError("Invalid terrain probability bounds or values")
  lo, hi = float((values - ceiling).min()) - 1, float((values - floors).max()) + 1
  for _ in range(60):
    mid = (lo + hi) / 2
    projected = torch.maximum(floors, (values - mid).clamp(max=ceiling))
    if float(projected.sum()) > 1:
      lo = mid
    else:
      hi = mid
  return torch.maximum(floors, (values - (lo + hi) / 2).clamp(max=ceiling))


class MultiTerrainCurriculum:
  """Sample precompiled terrain patches without changing library or mesh APIs.

  Randomization selects a different generated patch (and thus its slope/obstacle
  realization). Geometry is a finite bank, not rebuilt on every reset.
  """

  def __init__(self, cfg: CurriculumTermCfg, env):
    settings = env.cfg
    params = cfg.params
    self.mode = params["mode"]
    if self.mode not in ("fixed", "random", "adaptive"):
      raise ValueError(f"Invalid curriculum_mode: {self.mode}")
    self.fixed_level = params["fixed_level"]
    if not 0 <= self.fixed_level <= 5:
      raise ValueError("curriculum_fixed_level must be in [0, 5]")
    self.adaptive_enabled = params["adaptive_enabled"]
    if self.mode == "adaptive" and not self.adaptive_enabled:
      self.mode = "random"
    self.beta = params["beta"]
    self.target_failure_rate = params["target_failure_rate"]
    self.p_max = max(
      params["p_max"], 1 / len(env.scene.terrain.cfg.terrain_generator.sub_terrains)
    )
    self.window_size = params["window_size"]
    self.min_episodes = params["min_episodes"]
    self.update_interval = params["update_interval"]
    if not (0 <= self.target_failure_rate <= 1 and self.beta > 0):
      raise ValueError("Invalid adaptive target or beta")
    if not (1 <= self.min_episodes <= self.window_size and self.update_interval >= 1):
      raise ValueError("Invalid sliding window or update interval")
    terrain = env.scene["terrain"]
    generator = terrain.cfg.terrain_generator
    self.type_names = tuple(generator.sub_terrains)
    self.num_levels = generator.num_rows
    self.trench_index = self.type_names.index("trench") if "trench" in self.type_names else -1
    self.hard_trench_fraction = params.get("hard_trench_fraction", 0.0)
    if not 0 <= self.hard_trench_fraction <= 1:
      raise ValueError("hard_trench_fraction must be in [0, 1]")
    self.evaluation = params.get("evaluation", False)
    self.evaluation_sampling = params.get("evaluation_sampling", "cycle")
    if self.evaluation_sampling not in ("cycle", "random"):
      raise ValueError("evaluation_sampling must be 'cycle' or 'random'")
    self.selected_type = params.get("terrain_type")
    self.selected_level = params.get("terrain_level")
    if self.selected_type is not None and self.selected_type not in self.type_names:
      raise ValueError(
        f"Unknown terrain_type {self.selected_type!r}; choose {self.type_names}"
      )
    if (
      self.selected_level is not None and not 0 <= self.selected_level < self.num_levels
    ):
      raise ValueError(f"terrain_level must be in [0, {self.num_levels - 1}]")
    if self.selected_level is not None and self.mode == "adaptive":
      self.mode = "random"
    self.visits = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    if generator.num_cols != len(self.type_names) or not generator.curriculum:
      raise ValueError("Sampler requires one generator column per terrain type")
    self.p_min = params["p_min"]
    if not (0.05 <= self.p_min <= self.p_max <= 1.0):
      raise ValueError("Require 0.05 <= curriculum_p_min <= curriculum_p_max <= 1")
    self.floors = torch.full((len(self.type_names),), self.p_min)
    if "plane" in self.type_names:
      self.floors[self.type_names.index("plane")] = max(0.10, self.p_min)
    self.stair_share = float(params.get("stair_share", 0.))
    self.hard_stair_fraction = float(params.get("hard_stair_fraction", 0.40))
    self.max_stair_level_fraction = float(params.get("max_stair_level_fraction", 0.20))
    self.stair_indices = tuple(self.type_names.index(n) for n in ("stairs_up", "stairs_down") if n in self.type_names)
    self.up_stair_fraction = float(params.get("up_stair_fraction", 0.50))
    if not 0.0 <= self.stair_share < 1.0:
      raise ValueError("stair_share must be in [0, 1)")
    if self.stair_share and len(self.stair_indices) != 2:
      raise ValueError("stair_share requires stairs_up and stairs_down")
    if not 0 <= self.hard_stair_fraction <= 1:
      raise ValueError("hard_stair_fraction must be in [0, 1]")
    if not 0 <= self.max_stair_level_fraction <= self.hard_stair_fraction:
      raise ValueError("max_stair_level_fraction must be in [0, hard_stair_fraction]")
    if not 0 <= self.up_stair_fraction <= 1:
      raise ValueError("up_stair_fraction must be in [0, 1]")
    focus = params.get("trench_probability")
    if focus is not None:
      if self.trench_index < 0 or not 0 <= focus <= 1:
        raise ValueError("trench_probability requires trench and a value in [0, 1]")
      self.floors[self.trench_index] = max(float(focus), self.p_min)
      self.p_max = max(self.p_max, float(focus))
    self.probabilities = bounded_probabilities(self.floors, self.floors, self.p_max)
    self.levels = torch.zeros(len(self.type_names), dtype=torch.long)
    if self.selected_level is not None:
      self.levels.fill_(self.selected_level)
    self.windows = [deque(maxlen=self.window_size) for _ in self.type_names]
    self.new_counts = torch.zeros(len(self.type_names), dtype=torch.long)
    self.trench_outcomes = deque(maxlen=self.window_size)
    self.last_update_step = 0
    self.update_count = 0
    self.rng = torch.Generator(device="cpu")
    self.rng.manual_seed(int(settings.seed or 0))
    self.last_recorded_step = torch.full((env.num_envs,), -1, device=env.device)
    env.multiterrain_curriculum = self

  @torch.no_grad()
  def __call__(self, env, env_ids, **kwargs):
    del kwargs
    ids = (
      torch.arange(env.num_envs, device=env.device)
      if env_ids is None
      else torch.arange(env.num_envs, device=env.device)[env_ids]
    )
    terrain = env.scene["terrain"]
    step = env.common_step_counter
    completed = (
      env.termination_manager.dones[ids]
      & (env.episode_length_buf[ids] > 0)
      & (self.last_recorded_step[ids] != step)
    )
    finished_ids = ids[completed]
    if "trench" in self.type_names and not self.evaluation:
      cmd = env.command_manager.get_term("twist")
      gap = finished_ids[terrain.terrain_types[finished_ids] == cmd.trench_col]
      if gap.numel():
        outcomes = torch.stack(
          (cmd.passed[gap], cmd.trench_contact[gap], cmd.success[gap]), dim=1
        )
        self.trench_outcomes.extend(outcomes.cpu().tolist())
    if self.mode == "adaptive" and not self.evaluation:
      current = self.levels.to(env.device)[terrain.terrain_types[finished_ids]]
      finished_ids = finished_ids[terrain.terrain_levels[finished_ids] == current]
      success = env.command_manager.get_term("twist").terrain_ok[finished_ids]
      previous_types = terrain.terrain_types[finished_ids].cpu().tolist()
      for terrain_type, outcome in zip(
        previous_types, success.cpu().tolist(), strict=True
      ):
        self.windows[terrain_type].append(bool(outcome))
        self.new_counts[terrain_type] += 1
      self.last_recorded_step[finished_ids] = step
      if finished_ids.numel() and step - self.last_update_step >= self.update_interval:
        self._update()
        self.last_update_step = step

    if self.evaluation and self.evaluation_sampling == "random":
      # Evaluation is uniform across the terrain bank, independent of adaptive
      # training probabilities, so per-type success rates remain comparable.
      columns_cpu = torch.randint(
        len(self.type_names), (ids.numel(),), generator=self.rng
      )
      rows_cpu = torch.randint(self.num_levels, (ids.numel(),), generator=self.rng)
      columns, rows = columns_cpu.to(env.device), rows_cpu.to(env.device)
      if self.selected_type is not None:
        columns[:] = self.type_names.index(self.selected_type)
      if self.selected_level is not None:
        rows[:] = self.selected_level
      self.visits[ids] += 1
    elif self.evaluation:
      # Deterministic sweep, independent of training sampling probabilities.
      # One env starts on mixed_sequence so a default preview shows a course.
      order = list(range(len(self.type_names)))
      if "mixed_sequence" in self.type_names:
        first = self.type_names.index("mixed_sequence")
        order = [first] + [i for i in order if i != first]
      columns = torch.tensor(order, device=env.device)[
        (ids + self.visits[ids]) % len(order)
      ]
      if self.selected_type is not None:
        columns[:] = self.type_names.index(self.selected_type)
      rows = ((self.visits[ids] // len(order)) + self.num_levels // 2) % self.num_levels
      if self.selected_level is not None:
        rows[:] = self.selected_level
      self.visits[ids] += 1
    elif self.mode == "fixed":
      eligible = [
        self.type_names.index(name)
        for name in FIXED_STAGES[self.fixed_level]
        if name in self.type_names
      ]
      # Unseen evaluation has its own terrain vocabulary.
      eligible = eligible or list(range(len(self.type_names)))
      columns = torch.tensor(eligible, device=env.device)[ids % len(eligible)]
      # Stages 1/2 use the gentlest row; stage 3/4 use middle difficulty.
      row = (
        0,
        0,
        0,
        (self.num_levels - 1) // 2,
        (self.num_levels - 1) // 2,
        self.num_levels - 1,
      )[self.fixed_level]
      rows = torch.full_like(columns, row)
    else:
      sample_probs = self.probabilities.clone()
      if self.stair_share:
        sample_probs[list(self.stair_indices)] = 0.0
        sample_probs /= sample_probs.sum()
      columns_cpu = torch.multinomial(
        sample_probs, ids.numel(), replacement=True, generator=self.rng
      )
      if self.mode == "adaptive":
        rows_cpu = self.levels[columns_cpu]
        u = torch.rand(ids.numel(), generator=self.rng)
        lower = (torch.rand(ids.numel(), generator=self.rng) * rows_cpu).long()
        rows_cpu = torch.where(u < 0.25, lower, rows_cpu + (u > 0.85).long()).clamp_max(
          self.num_levels - 1
        )
        # A stalled easy trench must not block all exposure to longer gaps.
        # Reserve 20% of trench draws for a uniform sweep, without advancing
        # the stage or counting harder examples toward easy-stage promotion.
        if self.trench_index >= 0:
          sweep = (columns_cpu == self.trench_index) & (u < 0.20)
          rows_cpu[sweep] = torch.randint(self.num_levels, (int(sweep.sum()),), generator=self.rng)
      else:
        rows_cpu = torch.randint(self.num_levels, (ids.numel(),), generator=self.rng)
        if self.hard_trench_fraction and self.trench_index >= 0:
          focus = (columns_cpu == self.trench_index) & (
            torch.rand(ids.numel(), generator=self.rng) < self.hard_trench_fraction
          )
          rows_cpu[focus] = torch.randint(
            max(0, self.num_levels - 2), self.num_levels, (int(focus.sum()),), generator=self.rng
          )
      if self.stair_share and not self.evaluation:
        count = round(self.stair_share * ids.numel())
        selected = torch.randperm(ids.numel(), generator=self.rng)[:count]
        stair_types = torch.tensor(self.stair_indices, dtype=torch.long)
        if len(self.stair_indices) == 2 and "stairs_up" in self.type_names:
          up = torch.rand(count, generator=self.rng) < self.up_stair_fraction
          choice = torch.where(up, torch.zeros(count, dtype=torch.long), torch.ones(count, dtype=torch.long))
        else:
          choice = torch.randint(len(self.stair_indices), (count,), generator=self.rng)
        columns_cpu[selected] = stair_types[choice]
        easy_max = max(1, self.num_levels - 2)
        rows_cpu[selected] = torch.randint(easy_max, (count,), generator=self.rng)
        hard_count = round(self.hard_stair_fraction * count)
        hard = torch.randperm(count, generator=self.rng)[:hard_count]
        rows_cpu[selected[hard]] = self.num_levels - 2
        max_level_count = round(self.max_stair_level_fraction * count)
        rows_cpu[selected[hard[:max_level_count]]] = self.num_levels - 1
      columns, rows = columns_cpu.to(env.device), rows_cpu.to(env.device)
    if self.selected_level is not None:
      rows.fill_(self.selected_level)
    terrain.terrain_types[ids] = columns
    terrain.terrain_levels[ids] = rows.clamp(0, self.num_levels - 1)
    terrain.env_origins[ids] = terrain.terrain_origins[rows, columns]
    logs = {
      "updates": float(self.update_count),
      "fixed_level": float(self.fixed_level),
      "adaptive_enabled": float(self.adaptive_enabled),
      "stair_share": float(self.stair_share),
      "hard_stair_fraction": float(self.hard_stair_fraction),
      "max_stair_level_fraction": float(self.max_stair_level_fraction),
      "up_stair_fraction": float(self.up_stair_fraction),
    }
    if self.trench_outcomes:
      for key, values in zip(
        ("passed", "below_ground_support", "clean_success"), zip(*self.trench_outcomes)
      ):
        logs["trench/" + key] = sum(values) / len(values)
    for i, name in enumerate(self.type_names):
      logs[f"probability/{name}"] = float(self.probabilities[i])
      logs[f"level/{name}"] = float(self.levels[i])
      if self.windows[i]:
        logs[f"success_rate/{name}"] = sum(self.windows[i]) / len(self.windows[i])
    return logs

  @torch.no_grad()
  def _update(self):
    proposal = self.probabilities.clone()
    changed = False
    for i, window in enumerate(self.windows):
      if len(window) < self.min_episodes or self.new_counts[i] < self.min_episodes:
        continue
      success_rate = sum(window) / len(window)
      proposal[i] += self.beta * (1 - success_rate - self.target_failure_rate)
      before = int(self.levels[i])
      if success_rate > 0.85:
        self.levels[i] += 1
      elif success_rate < 0.45:
        self.levels[i] -= 1
      self.levels[i].clamp_(0, self.num_levels - 1)
      if int(self.levels[i]) != before:
        window.clear()
      self.new_counts[i] = 0
      changed = True
    if changed:
      self.probabilities = bounded_probabilities(proposal, self.floors, self.p_max)
      self.update_count += 1

  def state_dict(self):
    return {
      "version": 6,
      "stair_share": self.stair_share,
      "hard_stair_fraction": self.hard_stair_fraction,
      "max_stair_level_fraction": self.max_stair_level_fraction,
      "up_stair_fraction": self.up_stair_fraction,
      "hard_trench_fraction": self.hard_trench_fraction,
      "trench_outcomes": list(self.trench_outcomes),
      "type_names": self.type_names,
      "num_levels": self.num_levels,
      "probabilities": self.probabilities.clone(),
      "levels": self.levels.clone(),
      "windows": [list(window) for window in self.windows],
      "new_counts": self.new_counts.clone(),
      "rng_state": self.rng.get_state(),
      "last_update_step": self.last_update_step,
      "update_count": self.update_count,
    }

  def load_state_dict(self, state):
    if (
      tuple(state["type_names"]) != self.type_names
      or state["num_levels"] != self.num_levels
    ):
      raise ValueError("Checkpoint terrain layout differs from the current curriculum")
    self.probabilities = bounded_probabilities(
      state["probabilities"].cpu(), self.floors, self.p_max
    )
    self.levels.copy_(state["levels"].cpu().clamp(0, self.num_levels - 1))
    self.new_counts.copy_(state["new_counts"].cpu())
    for target, values in zip(self.windows, state["windows"], strict=True):
      target.clear()
      target.extend(bool(value) for value in values)
    self.trench_outcomes.clear()
    self.trench_outcomes.extend(state.get("trench_outcomes", ()))
    if (
      state.get("version", 1) == 1
      and "trench" in self.type_names
      and self.mode == "adaptive"
    ):
      # Old successes included walking along the bottom. Relearn only this course.
      idx = self.type_names.index("trench")
      self.levels[idx] = 0
      self.windows[idx].clear()
      self.new_counts[idx] = 0
    if state.get("version", 1) < 3:
      # Preserve learned stages, discard windows using the previous criterion.
      for window in self.windows:
        window.clear()
      self.new_counts.zero_()
      self.trench_outcomes.clear()
    self.stair_share = float(state.get("stair_share", self.stair_share))
    self.hard_stair_fraction = float(state.get("hard_stair_fraction", self.hard_stair_fraction))
    self.max_stair_level_fraction = float(state.get("max_stair_level_fraction", self.max_stair_level_fraction))
    self.up_stair_fraction = float(state.get("up_stair_fraction", self.up_stair_fraction))
    self.hard_trench_fraction = float(state.get("hard_trench_fraction", self.hard_trench_fraction))
    if not 0 <= self.stair_share < 1 or (self.stair_share and len(self.stair_indices) != 2):
      raise ValueError("Checkpoint stair quota is invalid for this terrain bank")
    if not 0 <= self.hard_stair_fraction <= 1:
      raise ValueError("Checkpoint hard stair quota is invalid")
    if not 0 <= self.max_stair_level_fraction <= self.hard_stair_fraction:
      raise ValueError("Checkpoint max stair-level quota is invalid")
    if not 0 <= self.up_stair_fraction <= 1:
      raise ValueError("Checkpoint up-stair quota is invalid")
    if not 0 <= self.hard_trench_fraction <= 1:
      raise ValueError("Checkpoint hard trench quota is invalid")
    self.rng.set_state(state["rng_state"].cpu())
    self.last_update_step = int(state["last_update_step"])
    self.update_count = int(state["update_count"])
