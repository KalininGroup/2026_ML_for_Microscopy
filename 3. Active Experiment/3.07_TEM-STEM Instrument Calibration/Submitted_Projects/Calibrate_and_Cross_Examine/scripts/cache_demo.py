"""Why every change of magnification gets a fresh TEM-view process in this repository.

TEM-view keeps each projected potential in a cache whose key rounds the pixel size to 1e-4 Å (js/sim.js, maps()). In a
long-lived process, an image at a new magnification can therefore reuse the potential built for an earlier, slightly
different magnification, so the image you get depends on what you simulated before. This script shows it on a
synthetic instrument with a known answer (seed 11, the first instrument of our synthetic tests): the Poisson deviance
of the TEM focal series against magCal near the true value, computed (1) in one process, sweeping upwards, as a
local optimiser would use it, and (2) with a fresh process for every value.

    python scripts/cache_demo.py      # about two minutes; writes results/cache_demo.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from calib37 import estimate as E  # noqa: E402
from calib37 import pixels as PX  # noqa: E402
from calib37 import twin as T  # noqa: E402
from calib37.run import ALLOWED, RES  # noqa: E402


def tem_images(profile):
    """The focal series straight from the kit, without twin.py's fresh-process guard."""
    t = T.tem()
    t.set_profile({**profile, "corrector": False})
    t.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, dose=400)
    out = []
    for df in T.DEFOCI:
        t.set(defocus_nm=float(df))
        out.append(T._img(t.acquire()))
    return np.array(out)


def main():
    rng = np.random.default_rng(11)
    base = T.base_profile()
    truth = {k: float(rng.uniform(*ALLOWED[k])) for k in ALLOWED}
    pr = {**base, **truth}
    T.fresh()
    series = np.array([T.noisy(x, rng) for x in tem_images(pr)])
    offsets = np.arange(-30, 31, 2) * 1e-5
    dev = lambda sims: float(sum(PX.deviance(d, s) for d, s in zip(series, sims)))
    T.fresh()
    one = [dev(tem_images({**pr, "magCal": truth["magCal"] + o})) for o in offsets]
    fresh = []
    for o in offsets:
        T.fresh()
        fresh.append(dev(tem_images({**pr, "magCal": truth["magCal"] + o})))
    T.fresh()
    again = dev(tem_images({**pr, "magCal": truth["magCal"] + offsets[0]}))
    out = dict(true_magCal=truth["magCal"], offsets=offsets.tolist(), one_process=one, fresh_process=fresh,
               same_value_after_sweep=one[0], same_value_fresh=again,
               focal_spread_A=E.focal_spread(truth["Cc"], truth["dE"]),
               note="TEM deviance of the noisy focal series against simulations at magCal = true + offset")
    RES.mkdir(exist_ok=True)
    (RES / "cache_demo.json").write_text(json.dumps(out, indent=1) + "\n")
    steps = sum(abs(a - b) > 0.5 for a, b in zip(one[1:], one[:-1]))
    flat = sum(abs(a - b) <= 0.5 for a, b in zip(one[1:], one[:-1]))
    print(f"one process: {steps} jumps and {flat} flat steps over {len(offsets)} values; fresh: minimum at offset "
          f"{offsets[int(np.argmin(fresh))]:+.0e}, rising by {fresh[int(np.argmin(fresh)) + 1] - min(fresh):.1f} for 2e-5")


if __name__ == "__main__":
    main()
