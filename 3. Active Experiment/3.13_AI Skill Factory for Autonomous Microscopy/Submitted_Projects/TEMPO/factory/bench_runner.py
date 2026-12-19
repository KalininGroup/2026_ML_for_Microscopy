"""Runs the UNMODIFIED official grader (mlm3.skills.evaluate) and counts camera acquisitions around it.

Adapted from the team's ``team_bench.py`` (Refined archive). Must run inside the pinned environment where
``mlm3`` and the AutoScript client are importable. Final-evaluation seeds are refused.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from factory.config import check_seeds  # noqa: E402  (pure stdlib)
from mlm3 import skills as s  # noqa: E402  (official grader)

p = argparse.ArgumentParser()
p.add_argument("folder", type=Path)
p.add_argument("--port", type=int, required=True)
p.add_argument("--seeds", type=int, default=3)
p.add_argument("--first-seed", type=int, default=1)
p.add_argument("--partition", default="dev", choices=["dev", "validation"])
p.add_argument("--tasks", nargs="+", choices=s.TASKS)
a = p.parse_args()
check_seeds(range(a.first_seed, a.first_seed + a.seeds), a.partition)
original, counts = s.prepare, {}


def prepare(m, task, seed):
    cls = type(m.acquisition)
    base = getattr(cls.acquire_camera_image, "original", cls.acquire_camera_image)
    cls.acquire_camera_image = base
    result = original(m, task, seed)
    counts.setdefault(task, []).append(0)

    def counted(self, *args, **kwargs):
        counts[task][-1] += 1
        return base(self, *args, **kwargs)
    counted.original = base
    cls.acquire_camera_image = counted
    return result


s.prepare = prepare
r = s.evaluate(str(a.folder), seeds=range(a.first_seed, a.first_seed + a.seeds), port=a.port, tasks=a.tasks)
r["acquisitions"] = counts
(a.folder / "result.json").write_text(json.dumps(r, indent=2, default=float))
print("Official score", r["score"])
