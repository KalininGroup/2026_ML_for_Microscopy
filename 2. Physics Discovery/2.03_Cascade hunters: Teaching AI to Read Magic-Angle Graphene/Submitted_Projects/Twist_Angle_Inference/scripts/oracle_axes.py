"""How much is A worth? Upper-bound the axis work by handing the matcher the TRUE axes.

The baseline matcher assumes nu = V_g / 9.5 internally. So we can inject any axis fit without
touching its code, by passing a *rescaled* gate axis:  gate' = 9.5 * fit.nu(gate)  — the matcher
then divides by 9.5 and recovers exactly the filling we intended. The bias-axis terms (dE0,
gamma_tip) are undone separately, by resampling each column along bias.

Three arms, same items, same matcher:
  null    what the baseline does today (nominal calibration)
  gate    true gate map only (V_cnp, dV_per_nu, c_nl)
  full    true gate map and true bias shift (adds dE0, gamma_tip)

'full' is the ceiling for A: the score if Samuel's estimator were perfect. The null→gate step is
what the gate terms are worth; gate→full is what the bias terms are worth. If that second step is
small, dE0 and gamma_tip can be deprioritised.

    python scripts/oracle_axes.py --n 80 --level hard --profile miscalibrated
"""
import argparse
import numpy as np
from cascade_hunters.baseline import Baseline, DV
from cascade_hunters.score import score

from ch_team import simulate
from ch_team.interfaces import AxisFit


def _debias_bias_axis(didv, bias, nu, axes):
    """Undo V -> V - dE0 - gamma_tip*nu by resampling each column onto the corrected energy."""
    out = np.empty_like(didv)
    for j, n in enumerate(nu):
        out[:, j] = np.interp(bias + axes.de0 + axes.gamma_tip * n, bias, didv[:, j])
    return out


def arms(item, B):
    pe, t = item.pe, item.axes
    nu_true = t.nu(pe["gate"])
    gate_oracle = DV * nu_true                       # makes the matcher's nu = V_g/9.5 exact
    return {
        "null": (pe["didv"], pe["gate"]),
        "gate": (pe["didv"], gate_oracle),
        "full": (_debias_bias_axis(pe["didv"], pe["bias"], nu_true, t), gate_oracle),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--level", default="hard")
    ap.add_argument("--profile", default="miscalibrated")
    ap.add_argument("--seed", type=int, default=7101)
    a = ap.parse_args()

    items = simulate.draw(a.n, a.level, a.profile, seed=a.seed)
    B = Baseline()
    answers = {f"it{i:04d}": dict(it.answer, level=a.level) for i, it in enumerate(items)}
    subs = {k: {} for k in ("null", "gate", "full")}
    for i, it in enumerate(items):
        for k, (didv, gate) in arms(it, B).items():
            p = B.predict(didv, gate)
            subs[k][f"it{i:04d}"] = dict(id=f"it{i:04d}", theta=p["theta"], eps=p["eps"], w0w1=p["w0w1"])

    print(f"{a.n} items · level {a.level} · profile {a.profile} · seed {a.seed}")
    print(f"{'arm':6s} {'near':>6s} {'exact':>6s}  {'|dtheta|':>9s} {'|deps|':>7s}")
    for k in ("null", "gate", "full"):
        r = score(subs[k], answers)[a.level]
        print(f"{k:6s} {r['near']:6.2f} {r['exact']:6.2f}  {r['mean_dtheta']:9.3f} {r['mean_deps']:7.2f}")
    print("\nnull->gate = value of the gate-map terms; gate->full = value of the bias terms.")


if __name__ == "__main__":
    main()
