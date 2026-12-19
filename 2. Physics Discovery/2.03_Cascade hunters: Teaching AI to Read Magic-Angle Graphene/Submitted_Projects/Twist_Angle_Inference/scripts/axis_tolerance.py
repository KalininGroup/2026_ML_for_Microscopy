"""How accurate must A's axis fit be? Sweep from truth to the baseline's assumption.

Sets the acceptance target for `nuisance.fit_axes`, and adjudicates plug-in-vs-marginalise:
if near-hit stays at 1.00 until nu_rms is large, a point fit is sufficient and marginalising the
nuisance is a robustness upgrade rather than a necessity. If it falls off immediately, the point
estimate cannot carry the weight and the likelihood must integrate over the nuisance.

Arm f interpolates each axis parameter from the truth (f=0) toward the baseline's assumption
(f=1), so f is a controlled fraction of the error the baseline makes today.

    python scripts/axis_tolerance.py --n 60 --profile mixed
"""
import argparse
import numpy as np
from cascade_hunters.baseline import Baseline, DV
from cascade_hunters.score import score

from ch_team import simulate
from ch_team.interfaces import AxisFit, NOMINAL_DV
from ch_team.nuisance import axis_error
from scripts_util import debias_bias_axis          # noqa: E402  (shared with oracle_axes)


def blend(t: AxisFit, f: float) -> AxisFit:
    """f=0 -> truth, f=1 -> the baseline's assumption."""
    null = dict(v_cnp=0.0, dv_per_nu=NOMINAL_DV, c_nl=0.0, de0=0.0, gamma_tip=0.0)
    return AxisFit(**{k: (1 - f) * getattr(t, k) + f * null[k] for k in null})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--level", default="hard")
    ap.add_argument("--profile", default="mixed")
    ap.add_argument("--seed", type=int, default=7301)
    a = ap.parse_args()

    items = simulate.draw(a.n, a.level, a.profile, seed=a.seed)
    B = Baseline()
    answers = {f"it{i:04d}": dict(it.answer, level=a.level) for i, it in enumerate(items)}

    print(f"{a.n} items · level {a.level} · profile {a.profile}")
    print(f"{'f':>5s} {'nu_rms':>7s} {'nu_max':>7s} {'near':>6s} {'exact':>6s} {'|deps|':>7s}")
    for f in (0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0):
        sub, rms, mx = {}, [], []
        for i, it in enumerate(items):
            ax = blend(it.axes, f)
            nu = ax.nu(it.pe["gate"])
            e = axis_error(ax, it); rms.append(e["nu_rms"]); mx.append(e["nu_max"])
            didv = debias_bias_axis(it.pe["didv"], it.pe["bias"], nu, ax)
            p = B.predict(didv, DV * nu)
            sub[f"it{i:04d}"] = dict(id=f"it{i:04d}", theta=p["theta"], eps=p["eps"], w0w1=p["w0w1"])
        r = score(sub, answers)[a.level]
        print(f"{f:5.2f} {np.median(rms):7.3f} {np.median(mx):7.3f} {r['near']:6.2f} {r['exact']:6.2f} {r['mean_deps']:7.2f}")


if __name__ == "__main__":
    main()
