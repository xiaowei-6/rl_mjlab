"""Resume a pyramid run, enforce the same acceptance gate at all three stages."""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from scripts.g1_validate import SEEDS, fingerprint

ROOT = Path("logs/g1/pyramid")
FINAL = ROOT / "accepted"


def digest(path):
  return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
  tmp = path.with_suffix(".tmp")
  tmp.write_text(json.dumps(data, indent=2))
  tmp.replace(path)


def execute(args, log):
  print(*args, flush=True)
  with log.open("a") as output:
    subprocess.run([sys.executable, "-u", *args], stdout=output,
                   stderr=subprocess.STDOUT, check=True)


def validate(path, role):
  config = path.parent / "g1.toml"
  cfg = tomllib.loads(config.read_text())
  if cfg["terrain_set"] != "pyramid":
    raise ValueError("Expected pyramid training checkpoint")
  folder = path.parent / "validation" / path.stem / digest(path)[:16]
  results = []
  for seed in SEEDS:
    cfg["test"].update(seed=seed, profile="train", terrains=[], level=-1, speed=.6)
    revision = fingerprint(json.dumps(cfg, sort_keys=True).encode())
    report = folder / revision / str(seed) / "summary.json"
    if not report.exists():
      report.parent.mkdir(parents=True, exist_ok=True)
      execute(["-m", "scripts.g1_validate", str(path), "--role", role,
               "--seed", str(seed), "--output", str(report.parent.parent)],
              report.parent / "eval.log")
    result = json.loads(report.read_text())
    if (result["role"] != role or result["seed"] != seed
        or result["fingerprint"] != revision or len(result["terrains"]) != 9
        or Path(result["checkpoint"]) != path.resolve()):
      raise ValueError(f"Mismatched report {report}")
    print(role, seed, result["success"], result["fall"], result["weakest"], flush=True)
    results.append(result)
  return results


def configure(template, section, **options):
  prefix, remaining = template.split(f"[{section}]", 1)
  body, sep, tail = remaining.partition("\n[")
  for key, value in options.items():
    body = re.sub(rf"(?m)^{key}\s*=.*$", "", body)
    body += f"\n{key} = {json.dumps(value)}"
  return prefix + f"[{section}]" + body + "\n" + sep + tail


def train(role, previous, index, settings, envs):
  folder = ROOT / "cycles" / role / f"{index:04d}"
  folder.mkdir(parents=True, exist_ok=True)
  config = folder / "train.toml"
  template = Path("g1.toml").read_text()
  template = re.sub(r'(?m)^output = .*', f'output = "{folder}"', template)
  template = re.sub(r'(?m)^seed = .*', f'seed = {70 + index % 2900}', template, count=1)
  template = configure(template, "checkpoints", teacher=str(FINAL / "teacher.pt"),
                       student=str(FINAL / "student.pt"))
  settings.update(resume=str(previous) if previous else "", sampling="random",
                  reset_curriculum=False, save_interval=2000)
  template = configure(template, "train", **settings)
  if role == "student":
    template = configure(template, "student", learning_rate=max(3e-5, .0004 * .85**index))
  if role == "finetune":
    template = configure(template, "finetune", learning_rate=max(2e-7, 2e-6 * .8**index))
  if role != "teacher":
    parent = FINAL / ("student.pt" if role == "finetune" else "teacher.pt")
    template = f"# Parent SHA256 {digest(parent)}\n" + template
  if config.exists() and config.read_text() != template:
    raise ValueError(f"Configuration changed for existing cycle {config}")
  config.write_text(template)
  done = folder / "finished.json"
  if done.exists():
    return Path(json.loads(done.read_text())["checkpoint"])
  execute(["g1.py", "train", role, "-n", str(envs), "--config", str(config)],
          folder / "train.log")
  path = max((folder / role).glob("*/model_*.pt"), key=lambda f: f.stat().st_mtime_ns)
  write(done, dict(checkpoint=str(path)))
  return path


def stage(role, initial=None):
  best, score = initial, float("-inf")
  index = 0
  while True:
    if (ROOT / "PAUSE").exists():
      raise SystemExit("Paused by operator")
    if index == 0 and initial:
      path = initial
    else:
      settings = dict(landing_weight=7., trench_miss_weight=-8.,
                      trench_clearance_weight=-4., corridor_heading_weight=-6.,
                      lateral_weight=-6., forward_fraction=.7,
                      trench_probability=.28, hard_trench_fraction=.3)
      if role == "teacher":
        settings.update(teacher_iterations=150, entropy_coef=0.,
                        learning_rate=max(1e-6, 4e-6 * .9**index))
        if weakest_trench < .80:
          settings.update(trench_probability=.34, hard_trench_fraction=.45)
        if off_path > .03:
          settings.update(corridor_heading_weight=-9., lateral_weight=-9.,
                          forward_fraction=.85)
      elif role == "student":
        start = int(best.stem.split("_")[-1]) if best else 0
        settings.update(student_steps=start + (3000 if best else 6000))
      path = train(role, best, index, settings, 768 if role == "teacher" else 128)
    results = validate(path, role)
    passed = all(r["passed"] for r in results)
    value = min(r["success"] - r["fall"] + .15 * min(.8, r["weakest"]) for r in results)
    weakest_trench = min(v for r in results for k, v in r["cells"].items() if k.startswith("trench/"))
    off_path = max(r["off_path"] for r in results)
    if value > score or passed:
      score, best = value, path
    status = dict(role=role, cycle=index, best=str(best), candidate=str(path),
                  passed=passed, results=results, sha256=digest(path))
    write(ROOT / "status.json", status)
    if passed:
      shutil.copy2(path, FINAL / f"{role}.pt")
      write(FINAL / f"{role}.json", status)
      return
    index += 1


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("teacher", type=Path)
  args = parser.parse_args()
  FINAL.mkdir(parents=True, exist_ok=True)
  stage("teacher", args.teacher.resolve(strict=True))
  stage("student")
  stage("finetune")
  config = configure(Path("g1.toml").read_text(), "checkpoints", **{
    key: str(FINAL / f"{key}.pt") for key in ("teacher", "student", "finetune")
  })
  (FINAL / "g1.toml").write_text(config)
  print("All three stages accepted", flush=True)
