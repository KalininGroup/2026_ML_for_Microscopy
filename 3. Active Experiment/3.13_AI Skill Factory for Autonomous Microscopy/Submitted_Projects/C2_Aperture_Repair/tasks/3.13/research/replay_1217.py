"""Recompute saved practice outcomes at archived times using MLM3_Challenges 22869598.
This cannot simulate changed offsets, calibration, new specimens or execution time.
"""
import json
from pathlib import Path
import re
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "solutions" / "frane"
TASKS = json.loads((ROOT / "skills" / "result.json").read_text())["tasks"]
CHECKS = {
    "tem_autofocus": lambda r: abs(r["defocus_nm"]) < 50,
    "eucentric_height": lambda r: abs(r["end_um"]) < 0.5,
    "center_c2_aperture": lambda r: r["end"] < 0.01,
    "find_particles": lambda r: 2 * r["matched"] / (r["true"] + r["found"]) >= 0.6,
    "raster_count": lambda r: abs(r["count"] - r["true"]) <= 0.15 * max(1, r["true"]),
}


def replay(counts):
    assert set(TASKS) == set(CHECKS)
    scores, misses = [], []
    for name, check in CHECKS.items():
        rows = TASKS[name]["runs"]
        assert [r["seed"] for r in rows] == list(range(201, 211))
        assert all(not r["error"] and check(r) == r["ok"] for r in rows)
        if name == "raster_count":
            rows = [dict(r, count=n) for r, n in zip(rows, counts, strict=True)]
        misses.extend((name, r["seed"]) for r in rows if not check(r))
        scores.append(mean(check(r) for r in rows) / (1 + mean(r["seconds"] for r in rows) / 300))
    return {"passes": 50 - len(misses), "misses": misses, "score_at_logged_times": mean(scores)}


if __name__ == "__main__":
    log = (ROOT / "logs" / "heldout_201_210.txt").read_text()
    counts = [json.loads(row) for row in re.findall(r"n at score .*?typ (\[.*\])", log)]
    assert len(counts) == log.count("cover 1.000") == 10
    saved = [r["count"] for r in TASKS["raster_count"]["runs"]]
    assert saved == [r[2] for r in counts]
    print("Logged threshold 0.2", replay(saved))
    print("Retrospective threshold 0.3", replay([r[3] for r in counts]))
