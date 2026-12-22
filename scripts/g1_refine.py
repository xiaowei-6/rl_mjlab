"""Alternate PPO stages and three-seed acceptance tests until success or an explicit limit."""
import argparse
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

from scripts.g1_validate import SEEDS, fingerprint

ROOT = Path("logs/g1/refine")


def run(args, log):
  with log.open("x") as file:
    subprocess.run([sys.executable, "-u", *args], stdout=file,
                   stderr=subprocess.STDOUT, check=True)


def validate(path, seed):
  cfg = tomllib.loads((path.parent / "g1.toml").read_text())
  cfg["test"].update(seed=seed, profile="train", terrains=[], level=-1, speed=0.6)
  revision = fingerprint(json.dumps(cfg, sort_keys=True).encode())
  output = path.parent / "validation" / path.stem / "revisions" / revision
  folder = output / str(seed)
  report = folder / "summary.json"
  if not report.exists():
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / f"eval_{len(list(folder.glob('eval_*.log')))}.log"
    run(["-m", "scripts.g1_validate", str(path), "--seed", str(seed),
         "--output", str(output)], log)
  result = json.loads(report.read_text())
  assert Path(result["checkpoint"]) == path.resolve() and result["seed"] == seed
  assert result["fingerprint"] == revision
  print(path, seed, {k: result[k] for k in ("success", "fall", "weakest", "passed")},
        flush=True)
  return result


def rank(result):
  gap = [s for k, s in result["cells"].items() if k.startswith("trench/")]
  # Prioritize clean crossing without accepting a collapse on other terrains.
  return result["success"] - result["fall"] + 0.2 * sum(gap) / len(gap) + 0.1 * result["weakest"]


def train(path, rounds, index, strength, num_envs):
  folder = ROOT / f"stage_{index:02d}"
  folder.mkdir()
  cfg = (ROOT / "start.toml").read_text()
  # A fresh training bank per stage avoids repeatedly fitting six fixed gaps.
  seed = tomllib.loads(cfg)["seed"] + index
  if seed in SEEDS:
    seed += len(SEEDS)
  cfg = re.sub(r"(?m)^seed = .*", f"seed = {seed}", cfg, count=1)
  cfg = re.sub(r'(?m)^resume = .*', f'resume = "{path}"', cfg)
  cfg = re.sub(r'(?m)^teacher_iterations = .*', f'teacher_iterations = {rounds}', cfg)
  cfg = re.sub(r"(?m)^landing_weight = .*\n", "", cfg)
  cfg = cfg.replace("[train]", f"[train]\nlanding_weight = {strength}")
  cfg = re.sub(r'(?m)^output = .*', f'output = "{folder}"', cfg)
  cfg = re.sub(r'(?m)^reset_curriculum = .*', 'reset_curriculum = false', cfg)
  config = folder / "train.toml"
  config.write_text(cfg)
  print("Training", path, "rounds", rounds, "landing_weight", strength, flush=True)
  run(["g1.py", "train", "teacher", "-n", str(num_envs), "--config", str(config)],
      folder / "train.log")
  end = int(path.stem.split("_")[-1]) + rounds
  checkpoint, = folder.glob(f"teacher/*/model_{end}.pt")
  return checkpoint


def monitor(path, budget=0, rounds=500, num_envs=1024):
  ROOT.mkdir(parents=True, exist_ok=True)
  template = tomllib.loads((ROOT / "start.toml").read_text())
  best, best_score = path, None
  strength = float(template["train"].get("landing_weight", 2.0))
  completed = 0
  while True:
    results = [validate(path, seed) for seed in SEEDS]
    passed = all(result["passed"] for result in results)
    value = min(rank(result) for result in results)
    improved = best_score is None or value > best_score
    if improved or passed:
      best, best_score = path, value
    unstable = any(r["fall"] > .02 or r["success"] < .90 for r in results)
    if unstable:
      strength = max(1.0, strength - 0.5)
    elif not improved and min(r["weakest"] for r in results) < .80:
      strength = min(8.0, strength + 0.5)
    reason = ("accepted" if passed else "paused" if (ROOT / "PAUSE").exists()
              else "budget_exhausted" if budget and completed >= budget else "training")
    status = dict(best=str(best), evaluated=results, accepted=passed, state=reason,
                  extra_iterations=completed,
                  remaining=None if not budget else max(0, budget-completed))
    temp = ROOT / "status.tmp"
    temp.write_text(json.dumps(status, indent=2))
    temp.replace(ROOT / "status.json")
    if reason != "training":
      return
    count = min(rounds, budget-completed) if budget else rounds
    index = max([int(p.name[6:]) for p in ROOT.glob("stage_[0-9]*")
                 if p.is_dir() and p.name[6:].isdigit()] + [0]) + 1
    # Every new stage starts from the strongest validated candidate.
    path = train(best, count, index, strength, num_envs)
    completed += count


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("checkpoint", type=Path)
  parser.add_argument("--budget", type=int, default=0, help="Additional iterations, 0 continues until acceptance")
  parser.add_argument("--root", type=Path, default=ROOT)
  parser.add_argument("--rounds", type=int, default=500)
  parser.add_argument("-n", "--num-envs", type=int, default=1024)
  args = parser.parse_args()
  if args.budget < 0 or args.rounds < 1 or args.num_envs < 1:
    parser.error("budget must be nonnegative, rounds and num-envs must be positive")
  ROOT = args.root
  monitor(args.checkpoint, args.budget, args.rounds, args.num_envs)
