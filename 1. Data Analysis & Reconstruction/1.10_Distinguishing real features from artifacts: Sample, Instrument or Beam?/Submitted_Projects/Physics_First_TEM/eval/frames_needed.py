"""Frames-needed curve: official metric (with bootstrap CIs) and per-class accuracy vs number of frames used.

    python eval/frames_needed.py            # needs results/raw/feat_{challenge,v1,v2}_n{2,3,4}.csv and the 5-frame files

For every n, the rules are recalibrated on synthetic series truncated to the same n (no dev labels), evaluated on dev,
and the synthetic-trained logistic classifier is retrained on the truncated synthetic features. On held-out synthetic
series (v2 rows with even index, calibration on the rest) we report the same metric, which has far smaller CIs.
Dose saved per decision = (5 - n) / 4 of the series dose (dose accumulated between frame 0 and frame 4).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))
from evaluate import load_sim  # noqa: E402
from score_dev import bootstrap, official  # noqa: E402
from sib import rules  # noqa: E402
from sib.models import MAIN, ORIGINS, SimModel, apply_facts  # noqa: E402


def files(n):
    suf = "" if n == 5 else f"_n{n}"
    return (ROOT / f"results/raw/feat_challenge{suf}.csv", [ROOT / f"results/raw/feat_v1{suf}.csv", ROOT / f"results/raw/feat_v2{suf}.csv"])


def per_class_acc(t, p):
    t, p = np.asarray(t), np.asarray(p)
    return {o: float((p[t == o] == o).mean()) if (t == o).any() else np.nan for o in ORIGINS}


def main():
    rows = []
    for n in (2, 3, 4, 5):
        chf, simf = files(n)
        ch = pd.read_csv(chf)
        dev = ch[ch.split == "dev"].reset_index(drop=True)
        sim = load_sim(simf)
        # held-out synthetic: v2 series with even number held out
        num = sim["case"].str[2:].astype(int)
        ho = (num % 2 == 0) & sim["src"].str.startswith("feat_v2")
        for model in ("rules", "rules_plain", "logreg"):
            for split, cal, ev in (("dev", sim, dev), ("synthetic held-out", sim[~ho], sim[ho])):
                if model.startswith("rules"):
                    thr = rules.calibrate(cal, 0.99)
                    pred, _ = rules.predict(ev, thr, physics_first=(model == "rules"))
                else:
                    m = SimModel(MAIN, "logreg").fit(cal)
                    pred = ORIGINS[apply_facts(m.proba(ev), ev).argmax(1)]
                t, sp = list(ev.label), list(ev.specimen)
                s = official(t, list(pred), sp)
                ci = bootstrap(t, list(pred), sp, n=1000 if split == "dev" else 300)
                acc = per_class_acc(t, pred)
                rows.append({"n_frames": n, "model": model, "split": split, **{k: s[k] for k in s},
                             **{f"{k}_lo": ci[k][0] for k in ci}, **{f"{k}_hi": ci[k][1] for k in ci},
                             **{f"acc_{o}": acc[o] for o in ORIGINS}, "dose_saved_frac": (5 - n) / 4, "n_cases": len(ev)})
                print(f"n={n} {model:6s} {split:18s} final {s['final']:.1f} [{ci['final'][0]:.1f},{ci['final'][1]:.1f}] "
                      + " ".join(f"{o} {acc[o]:.2f}" for o in ORIGINS))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "frames_needed.csv", index=False)


if __name__ == "__main__":
    main()
