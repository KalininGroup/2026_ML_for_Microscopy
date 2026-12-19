"""Score candidate skills on the validation seeds (501-512), each on its own fast twin.

Written on 12/18 while the factory was running: scripts/ and factory/ could not be edited then
(the tamper check would stop every run), so this small helper lives with its results.

    .venv/bin/python results/validation_1218/validate.py NAME SKILL_FILE TASK SLOT
Writes results/validation_1218/NAME/{skill.py, runs.jsonl, summary.json}.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from factory.twin import twin  # noqa: E402

SEEDS = list(range(501, 513))
SECONDS_PER_SEED = 150

name, skill, task, slot = sys.argv[1], Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
folder = Path(__file__).resolve().parent / name
folder.mkdir(parents=True, exist_ok=True)
shutil.copy2(skill, folder / "skill.py")
runs_file = folder / "runs.jsonl"
runs_file.unlink(missing_ok=True)

with twin(slot=slot) as port:
    try:
        subprocess.run([sys.executable, "-W", "ignore", "-m", "factory.bench", str(folder / "skill.py"), task,
                        str(port), ",".join(map(str, SEEDS)), str(runs_file)],
                       cwd=ROOT, capture_output=True, timeout=SECONDS_PER_SEED * len(SEEDS))
    except subprocess.TimeoutExpired:
        pass

runs = [json.loads(line) for line in runs_file.read_text(encoding="utf-8").splitlines()] if runs_file.exists() else []
done = {r["seed"] for r in runs}
rows = [(bool(r.get("ok")), float(r.get("seconds", SECONDS_PER_SEED))) for r in runs]
rows += [(False, float(SECONDS_PER_SEED)) for s in SEEDS if s not in done]
passed = sum(ok for ok, _ in rows)
mean_s = sum(s for _, s in rows) / len(rows)
score = passed / len(rows) / (1 + mean_s / 300)
summary = {"name": name, "task": task, "source": str(skill), "seeds": SEEDS, "passed": passed, "n": len(rows),
           "mean_seconds": round(mean_s, 1), "score": round(score, 4),
           "failed_seeds": sorted(s for s in SEEDS if s not in {r["seed"] for r in runs if r.get("ok")})}
(folder / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(f"{name:28s} {task:20s} passed {passed}/{len(rows)}  mean {mean_s:5.1f} s  score {score:.3f}")
