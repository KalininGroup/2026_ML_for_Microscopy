"""Summarise the notebook reports (hybrid JAX MD): exact builds, accuracy, damage, exposure, actions per controller."""
import json, glob
from pathlib import Path
for d in sorted(glob.glob("runs/atomfab-study-*"), key=lambda p: Path(p).stat().st_mtime):
    r = json.load(open(f"{d}/report.json"))
    sub = next(Path(d).glob("tmp*/training.json"))
    t = json.load(open(sub))
    tgt = json.load(open(sub.parent / "target.json"))
    print(f"## {tgt.get('name', '?')} · {t['evaluation_episodes']} episodes · eval seed {t['evaluation_seed']} · {d}")
    for name, runs in r["runs"].items():
        ok = [x["metrics"] for x in runs if x["metrics"]["valid"]]
        m = lambda k: sum(float(x[k]) for x in ok) / len(ok)
        print("| %-10s | %d/%d | %.1f%% | %d | %.2f | %.2f |" % (name, sum(bool(x["exact_completion"]) for x in ok), len(runs),
              m("accuracy_pct"), sum(x["damage_events"] > 0 for x in ok), m("exposure"), m("actions")))
