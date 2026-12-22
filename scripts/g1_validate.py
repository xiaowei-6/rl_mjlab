"""Balanced three-stage acceptance test. Run python -m scripts.g1_validate CHECKPOINT."""
import argparse
import hashlib
import json
import tomllib
from dataclasses import asdict
from pathlib import Path

import g1

SEEDS = (3026, 3027, 3028)
FOCUS = ("stairs_up", "stairs_down", "trench")


def fingerprint(config):
  """Identify local task code and exact evaluation configuration."""
  digest = hashlib.sha256(config)
  paths = [Path("g1.py"), Path(__file__).resolve()]
  paths += sorted(Path("src/tasks/velocity").rglob("*.py"))
  paths += sorted(Path("src/assets/robots/unitree_g1").rglob("*.xml"))
  for path in paths:
    digest.update(str(path).encode())
    digest.update(path.read_bytes())
  return digest.hexdigest()[:16]


def assign_grid(env, env_ids, **kwargs):
  terrain = env.scene.terrain
  rows, cols = terrain.terrain_origins.shape[:2]
  col, row = env_ids % cols, (env_ids // cols) % rows
  terrain.terrain_types[env_ids] = col
  terrain.terrain_levels[env_ids] = row
  terrain.env_origins[env_ids] = terrain.terrain_origins[row, col]


def score(records, names, repeats):
  cells = {}
  for name in names:
    for level in range(6):
      rows = [r for r in records if r["terrain"] == name and r["level"] == level]
      if len(rows) != repeats:
        raise ValueError(f"Incomplete grid: {name} {level}")
      cells[f"{name}/{level}"] = sum(r["success"] for r in rows) / repeats
  overall = sum(r["success"] for r in records) / len(records)
  fall = sum(r["fall"] for r in records) / len(records)
  weakest = min(cells[f"{name}/{level}"] for name in FOCUS for level in range(6))
  return dict(success=overall, fall=fall, weakest=weakest, cells=cells,
              passed=overall >= .95 and fall <= .02 and weakest >= .80)


def test_seed(path, cfg, seed, folder, role="teacher", speed=0.6, repeats=10):
  import torch
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper

  from src.tasks.velocity.rl.runner import VelocityOnPolicyRunner
  if speed <= 0 or repeats <= 0 or repeats % 5:
    raise ValueError("Use positive speed and a positive multiple of five repeats")
  cfg["test"].update(seed=seed, profile="train", terrains=[], level=-1, speed=speed)
  ec, agent = g1.configure(cfg, False, role != "teacher", 1)
  names = list(ec.scene.terrain.terrain_generator.sub_terrains)
  if not set(FOCUS) <= set(names) or ec.scene.terrain.terrain_generator.num_rows != 6:
    raise ValueError("Acceptance requires stairs_down, trench and all 6 levels")
  # Five environments per cell, two episodes each. Archived 13-type banks
  # retain their original 390 environments and 780 episodes.
  ec.scene.num_envs = len(names) * 6 * 5
  ec.events["randomize_terrain"].func = assign_grid
  device = cfg.get("device", "auto")
  if device == "auto":
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
  raw = ManagerBasedRlEnv(cfg=ec, device=device)
  try:
    vec = RslRlVecEnvWrapper(raw)
    if role == "teacher":
      runner = VelocityOnPolicyRunner(vec, asdict(agent), None, device)
      runner.load(str(path), load_cfg={"actor": True}, map_location=device)
      policy = runner.get_inference_policy(device=device)
    else:
      policy = g1.depth_policy(vec, path, role)
    vec.seed(seed)
    vec.reset()
    command = raw.command_manager.get_term("twist").command[:, 0]
    if not torch.allclose(command, torch.full_like(command, speed)):
      raise RuntimeError("Validation speed mismatch")
    folder.mkdir(parents=True, exist_ok=True)
    g1.evaluate(vec, policy,
                len(names) * 6 * repeats, folder)
    records = json.loads((folder / "episodes.json").read_text())
    result = score(records, names, repeats)
    by_terrain = {}
    for name in names:
      terrain_rows = [row for row in records if row["terrain"] == name]
      levels = {}
      for level in range(6):
        group = [row for row in terrain_rows if row["level"] == level]
        levels[str(level)] = dict(
          n=len(group), successes=sum(bool(row["success"]) for row in group),
          success_rate=sum(bool(row["success"]) for row in group) / max(1, len(group)),
          falls=sum(bool(row["fall"]) for row in group),
          off_path=sum(bool(row["off_path"]) for row in group),
        )
      by_terrain[name] = dict(
        n=len(terrain_rows), success_rate=sum(bool(row["success"]) for row in terrain_rows) / max(1,len(terrain_rows)),
        fall_rate=sum(bool(row["fall"]) for row in terrain_rows) / max(1,len(terrain_rows)),
        levels=levels,
        mean_speed=sum(row["vx"] for row in terrain_rows) / max(1,len(terrain_rows)),
      )
    stair_rows = [row for row in records if row["terrain"] in ("stairs_up", "stairs_down")]
    contact_n = sum(row.get("sole_n",0.) for row in stair_rows)
    contact_total = sum(row.get("sole_sum",0.) for row in stair_rows)
    stair_samples = sum(row.get("stair_n",0.) for row in stair_rows)
    diagnostics = dict(
      supported_sole_grid_fraction=contact_total/max(1.,contact_n),
      contact_stance_samples=contact_n,
      torso_tilt_rms_proxy=(sum(row.get("tilt_sq",0.) for row in stair_rows)/max(1.,stair_samples))**.5,
      imu_sway_rms_proxy=(sum(row.get("sway_sq",0.) for row in stair_rows)/max(1.,stair_samples))**.5,
      episodes_with_stair_contact=len(stair_rows),
    )
    result.update(off_path=sum(r["off_path"] for r in records) / len(records),
                  role=role, seed=seed, checkpoint=str(path), speed=speed, repeats=repeats,
                  device=device, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  xy_error=sum(r["xy_error"] for r in records) / len(records),
                  yaw_error=sum(r["yaw_error"] for r in records) / len(records),
                  achieved_speed_quantiles={str(q):float(torch.quantile(torch.tensor([r["vx"] for r in records]),q)) for q in (.05,.5,.95)},
                  requested_speed=speed, terrain_details=by_terrain,
                  stair_contact_diagnostics=diagnostics,
                  terrain_set=cfg.get("terrain_set", "legacy"), terrains=names,
                  fingerprint=fingerprint(json.dumps(cfg, sort_keys=True).encode()))
    result["passed_success_and_fall"] = bool(result["passed"])
    result["passed_stair_support_proxy"] = (
      diagnostics["episodes_with_stair_contact"] > 0
      and diagnostics["supported_sole_grid_fraction"] >= .75
    )
    result["passed_balance_proxies"] = (
      diagnostics["torso_tilt_rms_proxy"] <= .12
      and diagnostics["imu_sway_rms_proxy"] <= .75
    )
    result["passed"] = bool(result["passed"] and result["passed_stair_support_proxy"]
                             and result["passed_balance_proxies"])
    tmp = folder / "summary.tmp"
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(folder / "summary.json")
    print(seed, "success", result["success"], "fall", result["fall"],
          "weakest", result["weakest"], "passed", result["passed"], flush=True)
    return result
  finally:
    raw.close()


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--role", choices=("teacher", "student", "finetune"), default="teacher")
  parser.add_argument("--seed", type=int, choices=SEEDS)
  parser.add_argument("--config", type=Path, help="Evaluate on an explicit saved terrain configuration")
  parser.add_argument("--output", type=Path, help="Separate reports for controlled comparisons")
  parser.add_argument("--speed", type=float, default=.6)
  parser.add_argument("--repeats", type=int, default=10)
  args = parser.parse_args()
  path = args.checkpoint.resolve(strict=True)
  if args.config and not args.output:
    parser.error("--config requires --output to keep historical reports intact")
  cfg = tomllib.loads((args.config or path.parent / "g1.toml").read_text())
  folder = args.output or path.parent / "validation" / path.stem
  for seed in ([args.seed] if args.seed else SEEDS):
    test_seed(path, cfg, seed, folder / f"{args.speed}_{seed}_{args.repeats}",
              args.role, args.speed, args.repeats)
