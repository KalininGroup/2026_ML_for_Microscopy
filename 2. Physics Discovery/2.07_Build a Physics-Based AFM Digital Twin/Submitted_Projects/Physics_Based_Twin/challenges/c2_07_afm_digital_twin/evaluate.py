"""The AlScN film: the twin against measurements that were not used to calibrate it, next to simple methods. Writes results.json.   python evaluate.py"""
import json, pathlib
import numpy as np
from alscn_scans import ERR, FREE, NOM, PHASE, RATE, SP
from fit_curves import best, compare, half, load

HERE = pathlib.Path(__file__).parent; out = {}; rng = np.random.default_rng(0)


def ci(x, f=np.median):
    x = np.asarray(x, float); b = [f(x[rng.integers(0, len(x), len(x))]) for _ in range(2000)]; return [float(f(x)), *map(float, np.quantile(b, (.025, .975)))]


print("1. Distance curves left out of the fit")
for which in ("alscn", "grating"):
    for model in ("first", "detuned", "loss"):
        b = best(which, model); m = np.array(b["rows"]); C, _, _, _ = load(which, model == "first"); wall = []
        for i in m[:, 0].astype(int):                                                                        # no force model: a hard wall cuts the amplitude with the distance; phase of a lever that loses no energy
            z = np.linspace(-2, 130, 4000); a = np.clip(z / b["p"][3], .01 * C[i]["A0"], C[i]["A0"]); e, f, _ = compare(C[i], (z, a, np.degrees(np.arcsin(a / C[i]["A0"])))); wall.append([100 * e, f])
        wall = np.array(wall); o = out[f"{which}, {model}"] = dict(calibration_loss=b["loss"], n=len(m), twin_amplitude=ci(m[:, 2]), twin_phase=ci(m[:, 3]), copy_amplitude=ci(m[:, 4]), copy_phase=ci(m[:, 5]), wall_amplitude=ci(wall[:, 0]), wall_phase=ci(wall[:, 1]), twin_regime=int(((m[:, 6] > 90) == (m[:, 7] > 90)).sum()), copy_regime=int(((m[:, 6] > 90) == (m[:, 8] > 90)).sum()), wall_regime=int((m[:, 6] < 90).sum()), phase_twin_better_than_copy=int((m[:, 3] < m[:, 5]).sum()))
        print(f" {which}, {model}", {k: np.round(v, 2).tolist() for k, v in o.items()})
S = json.loads((HERE / "scans.json").read_text()); cond = np.array(S["cond"]); tw = np.array(S["twin"]); err, ph = np.array(S["err"]), np.array(S["phase"]); r, d, s = cond.T
# the simple methods see the scans of all even drives, at every speed and setpoint
c2 = np.array([(i, j, k) for i in range(5) for j in range(0, 11, 2) for k in range(8)]); e2, p2 = np.array([ERR[tuple(c)] for c in c2]), np.array([PHASE[tuple(c)] for c in c2])
def X(c): q = np.stack([np.log(RATE[c[:, 0]]), np.log(NOM[c[:, 1]] * FREE), SP[c[:, 2]] / FREE], 1); return np.c_[np.ones(len(q)), q, q ** 2, q[:, :1] * q[:, 1:2], q[:, :1] * q[:, 2:], q[:, 1:2] * q[:, 2:]]
fitted = lambda y: X(cond) @ np.linalg.lstsq(X(c2), y, rcond=None)[0]; near = [np.where((c2[:, 0] == a) & (c2[:, 2] == c) & (np.abs(c2[:, 1] - b) == 1))[0] for a, b, c in cond]
print("2. Scans, odd drives")
for n, q in {"up to 1 line/s": r < 3, "2 and 4 lines/s": r >= 3}.items():
    o = out["scans, " + n] = dict(n=int(q.sum()))
    for k, p in (("twin", tw[:, 0]), ("error proportional to speed", RATE[r] * np.exp(np.median(np.log(e2 / RATE[c2[:, 0]])))), ("regression", np.exp(fitted(np.log(e2)))), ("mean of the two neighbouring drives", np.array([e2[j].mean() for j in near]))):
        o["error, " + k] = dict(factor=ci(np.exp(np.abs(np.log(p / err)[q]))), bias=float(np.exp(np.median(np.log(p / err)[q])))); print(" ", n, "error,", k, o["error, " + k])
    for k, p in (("twin", tw[:, 1]), ("constant", np.full(len(ph), np.median(p2))), ("regression", fitted(p2)), ("mean of the two neighbouring drives", np.array([p2[j].mean() for j in near]))): o["phase, " + k] = ci(np.abs(p - ph)[q]); print(" ", n, "phase,", k, o["phase, " + k])
(HERE / "results.json").write_text(json.dumps(out))
