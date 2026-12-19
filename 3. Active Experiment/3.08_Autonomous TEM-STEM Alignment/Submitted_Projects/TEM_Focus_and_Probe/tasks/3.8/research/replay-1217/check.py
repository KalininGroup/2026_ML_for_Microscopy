"""Recompute the equal-task local score from the frozen evaluator's saved episodes."""
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
FINAL = HERE.parents[1] / "solutions" / "final"
assert hashlib.sha256((FINAL / "submission.py").read_bytes()).hexdigest() == "62f1c163d92998a87e123ada811ac970d80d72c5135687c5e7dfd7ac504945ff"


def scores(path, task, seeds):
    rows = json.loads(path.read_text())["episodes"]
    chosen = [r for r in rows if r["task"] == task and r["seed"] in seeds]
    assert [r["seed"] for r in chosen] == list(seeds)
    shots, seconds = (60, 120) if task == "tem-focus-stig" else (150, 300)
    assert all(r["error"] is None and r["used"] <= shots and r["seconds"] <= seconds
               and 0 <= r["score"] <= 100 for r in chosen)
    return [r["score"] for r in chosen]


def check():
    tem, cor = "tem-focus-stig", "corrector-ronch"
    old = [scores(FINAL / "results_tem_v2.json", tem, range(300, 340)),
           scores(FINAL / "results_cor_v2.json", cor, range(400, 450))]
    assert [mean(values) for values in old] == [99.925, 100]
    print("Previously exposed", [len(values) for values in old], mean(map(mean, old)))
    for arm in ("baseline", "solution"):
        a = scores(HERE / f"{arm}-tem.json", tem, range(7001, 7031))
        b = scores(HERE / f"{arm}-cor.json", cor, range(7001, 7011))
        print(arm, "TEM", mean(a), "corrector", mean(b), "equal-task mean", mean([mean(a), mean(b)]))
        if arm == "solution":
            assert sum(a) == 2996 and sum(b) == 1000
        else:
            assert sum(a) == 2812 and sum(b) == 0


if __name__ == "__main__":
    check()
