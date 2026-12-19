"""Offline replay of algorithm B's setpoint-step rules on algorithm A's recorded tuning walks
(twin data, results/bench/c0*_c1.json): at each of A's steps down in r, would B have
stopped, and was A's next line over the cap? A's walk continues past B's stop, so this
checks the step rule only, not B's whole trajectory.

  py -3.14 scripts/c1x_replay.py
"""
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from afmac.c1x import algo_b  # noqa: E402

NN = 1e-9


class _L:
    def __init__(self, cap):
        self.cap = cap

    def margin(self):
        return 0.5 * self.cap


def main():
    cfg = algo_b.Config()
    caught = missed = blocked_ok = 0
    for f in sorted(glob.glob(str(ROOT / "results/bench/c0*_c1.json"))):
        a = json.load(open(f, encoding="utf8"))
        cap, tl = a["f_max"], a["tuning_lines"]
        budget = {"floor": max(tl[0]["fmax"], 0.0)}        # A has one line at the gentlest setting
        L = _L(cap)
        lim = algo_b.limit(L, budget, cfg)
        print(f"{Path(f).stem[:-3]}: cap {cap/NN:g} nN, pilot floor {budget['floor']/NN:.2f}, accept limit {lim/NN:.2f}")
        for p, s in zip(tl, tl[1:]):
            if not (s["A0"] == p["A0"] and s["gain"] == p["gain"] and s["r"] < p["r"] - 1e-6):
                continue
            grown = algo_b.impact_regime(p["fmax"], budget, cfg)
            stop = p["fmax"] > lim or (grown and cfg.jump * p["fmax"] > cap)
            over = s["fmax"] > cap
            caught += stop and over
            missed += (not stop) and over
            blocked_ok += stop and not over
            if stop or over:
                print(f"   A0 {s['A0']/1e-9:4.1f} r {p['r']:.2f}->{s['r']:.2f}: {p['fmax']/NN:5.2f} -> {s['fmax']/NN:5.2f} nN"
                      f"  B {'stops' if stop else 'steps'}{'  (A over the cap)' if over else ''}")
    print(f"\nA's setpoint steps that went over the cap: B stops before {caught}, misses {missed}; "
          f"B also stops before {blocked_ok} steps that stayed under the cap.")


if __name__ == "__main__":
    main()
