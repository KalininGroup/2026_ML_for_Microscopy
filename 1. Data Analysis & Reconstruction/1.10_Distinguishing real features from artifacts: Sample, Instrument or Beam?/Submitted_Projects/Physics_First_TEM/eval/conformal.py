"""Split-conformal prediction sets: the honest "not sure".

    python eval/conformal.py

Classifier: synthetic-trained logistic regression on MAIN features (README material facts applied). Split: synthetic
series alternate into a training half and a calibration half. Nonconformity = 1 - p(true class). For alpha in
{0.05, 0.1, 0.2} the threshold is the finite-sample (1 - alpha) quantile on the calibration half. Coverage and set sizes
are reported on held-out synthetic data (where exchangeability holds) and on dev (where it may not: sim-to-dev shift).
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
from sib.models import MAIN, ORIGINS, SimModel, apply_facts  # noqa: E402


def sets_from(P, qhat):
    return P >= 1 - qhat


def main():
    sim = load_sim([ROOT / "results/raw/feat_v1.csv", ROOT / "results/raw/feat_v2.csv"])
    ch = pd.read_csv(ROOT / "results/raw/feat_challenge.csv")
    dev = ch[ch.split == "dev"].reset_index(drop=True)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(sim))
    tr, rest = sim.iloc[idx[: len(sim) // 2]], sim.iloc[idx[len(sim) // 2:]]
    cal, ho = rest.iloc[: len(rest) // 2], rest.iloc[len(rest) // 2:]
    m = SimModel(MAIN, "logreg").fit(tr)
    yi = lambda df: np.array([list(ORIGINS).index(o) for o in df.label])
    Pc = apply_facts(m.proba(cal), cal)
    sc = 1 - Pc[np.arange(len(cal)), yi(cal)]
    out = {}
    for alpha in (0.05, 0.1, 0.2):
        k = int(np.ceil((len(sc) + 1) * (1 - alpha)))
        qhat = float(np.sort(sc)[min(k, len(sc)) - 1])
        res = {"qhat": qhat}
        for name, df in (("synthetic_heldout", ho), ("dev", dev)):
            P = apply_facts(m.proba(df), df)
            S = sets_from(P, qhat)
            y = yi(df)
            cover = S[np.arange(len(df)), y]
            size = S.sum(1)
            single = size == 1
            acc_single = float((P.argmax(1)[single] == y[single]).mean()) if single.any() else float("nan")
            res[name] = {"coverage": float(cover.mean()), "mean_set_size": float(size.mean()),
                         "frac_not_sure (size>1)": float((size > 1).mean()), "frac_empty": float((size == 0).mean()),
                         "accuracy_when_sure": acc_single}
            if name == "dev":
                res["dev_sets"] = {c: [o for o, s in zip(ORIGINS, row) if s] for c, row in zip(df.case, S)}
        out[f"alpha_{alpha}"] = res
        print(f"alpha={alpha} qhat={qhat:.3f} | synth cov {res['synthetic_heldout']['coverage']:.3f} size {res['synthetic_heldout']['mean_set_size']:.2f} "
              f"| dev cov {res['dev']['coverage']:.3f} size {res['dev']['mean_set_size']:.2f} not-sure {res['dev']['frac_not_sure (size>1)']:.2f} "
              f"acc-when-sure {res['dev']['accuracy_when_sure']:.2f}")
    (ROOT / "results" / "conformal.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
