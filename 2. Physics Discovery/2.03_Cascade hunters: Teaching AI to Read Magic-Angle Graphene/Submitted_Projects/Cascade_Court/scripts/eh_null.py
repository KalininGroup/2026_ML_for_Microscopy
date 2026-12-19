"""Null distribution of the electron/hole test: how often do the two halves of a map agree when the theory is right?

Fresh synthetic maps from the official generator (particle-hole symmetric theory, asymmetric instrument effects
such as tip gating and gate offsets); each half fitted on its own exactly as for the real samples.

    python scripts/eh_null.py --n 20 --seed 303 --out results/eh_null.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cascade_hunters.forward import Grid
from court.library import Bank, EMAX
from court.match import Matcher, Hypotheses, PSEUDO
from court.synth import make_set


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="maps per level")
    ap.add_argument("--seed", type=int, default=303)
    ap.add_argument("--out", default="results/eh_null.json")
    a = ap.parse_args()
    grid = Grid.like("wong2020-low")
    V = np.round(grid.bias[np.abs(np.round(grid.bias, 1)) <= EMAX], 1)
    bank = Bank(V, PSEUDO["shifts"])
    hyp = Hypotheses()
    m = Matcher(bank, hyp)
    items = make_set(bank.names, a.n, a.seed, cascades=dict(zip(bank.names, bank.casc)))
    rows = []
    for it in items:
        nu_nom = it["gate"] / 9.5
        dec = {}
        for side, s in (("hole", nu_nom < -0.25), ("elec", nu_nom > 0.25)):
            r = m.fit(it["didv"][:, s], it["bias"], it["gate"][s], kept=False)
            dec[side] = bank.labels[int(np.nanargmax(r["L"]))]          # most probable grid cascade of that half
        h, e = dec["hole"], dec["elec"]
        agree = abs(h[0] - e[0]) <= 0.021 and abs(h[1] - e[1]) <= 1.0001 and abs(h[2] - e[2]) < 1e-6
        rows.append(dict(id=it["id"], level=it["level"], profile=it["profile"], cascade=it["cascade"], agree=bool(agree),
                         hole=h.tolist(), elec=e.tolist()))
        print(f"{it['id']} {it['level']:6s} {it['profile']:13s} agree={agree}", flush=True)
    rate = float(np.mean([r["agree"] for r in rows]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(n=len(rows), agree_rate=rate, rows=rows)))
    print(f"agreement rate {rate:.3f} over {len(rows)} maps -> {a.out}")


if __name__ == "__main__":
    main()
