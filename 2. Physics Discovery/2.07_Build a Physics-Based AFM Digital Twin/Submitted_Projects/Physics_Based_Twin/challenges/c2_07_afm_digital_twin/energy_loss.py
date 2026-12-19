"""How much energy the tip loses in each cycle, read from the measured distance curves with the energy balance of Cleveland et al. 1998 (drive in = air damping + loss in the sample). No force law enters.
Writes energy_loss.json.   python energy_loss.py"""
import json, pathlib
import numpy as np
from fit_curves import best, detuning, load

HERE = pathlib.Path(__file__).parent


def loss(c, lever, scale):
    """nN nm per cycle along a distance curve; scale: true nm per recorded nm of amplitude."""
    r = 1 + detuning(c["free"], lever) / lever.f0; a, A0 = c["A"] * scale, c["A0"] * scale; return np.pi * lever.k * a * (A0 * np.hypot(1 - r * r, r / lever.Q) * np.sin(np.radians(c["phase"])) - a * r / lever.Q)


if __name__ == "__main__":
    out = {}
    for which in ("grating", "alscn"):
        for shifted in (False, True):
            C, _, _, lever = load(which, shifted); s = best(which)["p"][3]; rows = []
            for c in C:
                e = loss(c, lever, s)
                for q in (.4, .5, .6, .7, .8): k = np.abs(c["A"] / c["A0"] - q).argsort()[:3]; rows.append([c["A0"], q, float(np.median(c["phase"][k])), float(np.median(e[k]))])
            v = np.array(rows); t = v[:, 2] < 80; a = v[:, 2] > 100; name = which + (", free phase set to 90" if shifted else "")
            o = out[name] = dict(rows=rows, touching=[float(x) for x in np.quantile(v[t, 3], (.25, .5, .75))], n_touching=int(t.sum()), attractive=[float(x) for x in np.quantile(v[a, 3], (.25, .5, .75))], n_attractive=int(a.sum()), spread_with_amplitude=float(np.corrcoef(v[t, 0], v[t, 3])[0, 1]))
            print(f"{name}: phase below 80 (touching) median {o['touching'][1]:.1f} nN nm per cycle, quartiles {o['touching'][0]:.1f}-{o['touching'][2]:.1f} ({o['n_touching']} points), correlation with the free amplitude {o['spread_with_amplitude']:.2f}; phase above 100 (attractive) {o['attractive'][1]:.2f}, {o['attractive'][0]:.2f}-{o['attractive'][2]:.2f} ({o['n_attractive']})")
    (HERE / "energy_loss.json").write_text(json.dumps(out))
