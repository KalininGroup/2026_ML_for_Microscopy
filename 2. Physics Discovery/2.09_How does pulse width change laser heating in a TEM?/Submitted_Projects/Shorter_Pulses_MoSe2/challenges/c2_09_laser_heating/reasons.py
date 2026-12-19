"""Why is heat missing: less power absorbed, or better cooling? What each reason does to the pulse ratio and to the speed of heating and cooling.
python reasons.py [DRAWS]   -> results/reasons.json, about a minute. Same material draws as run.py (9.2 mW, film on MoSe2, 1/e2 radii)."""
import json, sys
import numpy as np
import run as r

P, n = 9.2e-3, int(sys.argv[1]) if len(sys.argv) > 1 else 1000


def measures(v, kcw, theta, fitted=True):
    """theta 0: less absorbed, 1: better cooled, 0.5: half of each (as powers of the missing factor)."""
    m = r.build(v, "mose2"); sc = kcw / r.build(v, "mose2", False, True).centre(np.inf, P=1e-3)[0] if fitted else 1.
    L = r.case(m, sc, theta, P, 1e-2)[0]; after = np.geomspace(1e-6, .3, 400); fall = r.case(m, sc, theta, P, 1e-2, 1e-2 + after) / L
    return dict(ratio_300us=r.case(m, sc, theta, P, 3e-4)[0] / L, ratio_1ms=r.case(m, sc, theta, P, 1e-3)[0] / L,
                left_1ms_after=float(np.interp(1e-3, after, fall)), ms_to_fall_to_10_percent=float(after[np.argmax(fall < .1)] * 1e3))


R = {"one set of mid-range values": {k: {a: round(float(b), 3) for a, b in measures(r.nominal(), r.KCW, th, f).items()}
     for k, th, f in (("less absorbed", 0, True), ("no fit at all (literature values)", 0, False), ("half of each", .5, True), ("better cooled", 1, True))}}
rng, rows = np.random.default_rng(1), {0: [], 1: []}
for _ in range(n):
    v = r.draw(rng); k = max(rng.normal(r.KCW, r.KCW_SD), 5)
    for th in rows: rows[th].append(list(measures(v, k, th).values()))
names = list(measures(r.nominal(), r.KCW, 0))
R[f"{n} draws: 5 %, median, 95 %"] = {w: {k: np.percentile(np.array(rows[th])[:, i], [5, 50, 95]).round(3).tolist() for i, k in enumerate(names)} for th, w in ((0, "less absorbed"), (1, "better cooled"))}
# the one-temperature balance of run.py under both reasons: the same steady rise, another conductance
v = r.nominal(); w = v["w_um"] * 1e-6; bare = r.build(v, "mose2", False, True).centre(np.inf, P=1e-3)[0]
C = np.pi * w**2 * (1.87e6 * .65e-9 + v["c_sin"] * 3000 * 200e-9 * (1 - np.pi * r.HOLE**2 / r.PITCH**2)); light = (1 - np.exp(-2)) * 1e-3 * v["A_mose2"]
R["one-temperature balance"] = {k: dict(time_constant_us=round(C / G * 1e6, 1), ratio_300us=round(float((1 - np.exp(-3e-4 * G / C)) / (1 - np.exp(-1e-2 * G / C))), 3))
                                for k, G in (("less absorbed", light / bare), ("better cooled", light / r.KCW))}
(r.OUT / "reasons.json").write_text(json.dumps(R, indent=1) + "\n"); print(json.dumps(R, indent=1))
