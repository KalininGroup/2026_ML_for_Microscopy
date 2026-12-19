"""The twin on the calibration grating (stripes 100 nm deep): height, error signal and phase of whole lines, on 20 settings never used to calibrate, next to simple methods; then one test per
possible cause of error. The force comes from distance curves recorded before the scans, the loop gain from loop_gain.py.
python grating.py fit [processes]      instrument numbers from the calibration settings -> grating_params.json
python grating.py [processes]          the held-out settings and the tests of the causes -> grating.json"""
import json, pathlib, sys
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
from numba import njit
from scipy.stats import wilcoxon
from data import DWELL, GRATING_PIXEL as PX, LEVER_GRATING as LEVER, grating_scans
from fit_curves import best, detuning, sample
from twin import Loop, Twin, force, run, table, turn

HERE = pathlib.Path(__file__).parent; G = grating_scans(); SUB = 16; px = np.arange(256); DEPTH, PITCH = 101.8, 63.65 * PX                                      # depth and pitch (nm): medians of the calibration settings, see depth()
TOUCH = np.array([np.ptp(h) > 150 for h in G["height"][:, 0]])                                              # three settings, all in the calibration set, never reach the surface
CAL, TEST = np.where(~G["test"] & TOUCH)[0], np.where(G["test"])[0]
med = lambda k, i: float(np.median(G[k][i])); FREE = [i for i in range(60) if not TOUCH[i]]
RATIO = float(np.median([med("amplitude", i) / G["drive"][i] for i in FREE]))                              # free amplitude as recorded / as set
SET = float(np.median([med("amplitude", i) / G["setpoint"][i] for i in CAL]))                              # recorded / as set: 1.09, the ratio of the two sensitivities in the header
PHASE0 = float(np.median([med("phase", i) for i in FREE])); NOISE = float(np.median([G["amplitude"][i].std(1).mean() for i in FREE])) / np.sqrt(320 * np.pi / 2)             # recorded nm / sqrt(Hz)
START = dict(f_piezo=8e3, blunt=1., lag_h=.2, lag_a=-.9, width=25.3)


# ---------------------------------------------------------------- surface and tip
def stripes(x, width, x0): return np.where((x - x0) % PITCH < width * PX, 0., DEPTH)


def dilate(h, dx, R=10., cone=25.):
    """What an ideal microscope records: the surface widened by a tip of radius R (nm) on a cone of half angle `cone` (Villarrubia 1997)."""
    n = int((DEPTH * np.tan(np.radians(cone)) + R) / dx) + 2; t = np.abs(np.arange(-n, n + 1) * dx); a = np.radians(cone); xt = R * np.cos(a)
    z = np.where(t < xt, R - np.sqrt(np.maximum(R * R - np.minimum(t, R) ** 2, 0)), R * (1 - np.sin(a)) + (t - xt) / np.tan(a)); H = np.pad(h, n, mode="edge")
    return np.max([H[k:k + len(h)] - z[k] for k in range(2 * n + 1)], 0)


def position(i):
    """Where the stripes are in this line (the stage drifts): from the mean of trace and retrace."""
    e = G["height"][i].mean(0); m = e - np.polyval(np.polyfit(px, e, 1), px); return max(np.arange(5, 70, .1), key=lambda s: np.corrcoef(stripes((px + .5) * PX, 24.7, s * PX), m)[0, 1]) * PX


X0 = [position(i) for i in range(60)]


def depth():
    """Depth of the stripes (nm): the flat part of each low stripe against the mean of its two neighbours, pixels near an edge left out. Median over the calibration lines."""
    o = []
    for i in CAL:
        m = stripes((px + .5) * PX, 25.3, X0[i]) > 0; jump = np.diff(m.astype(int)) != 0; e = np.where(jump)[0]; ok = np.array([np.abs(e - q).min() > 4 for q in px]); part = np.r_[0, np.cumsum(jump)]
        for h in G["height"][i]:
            v = [(m[part == k][0], np.median(h[(part == k) & ok])) for k in range(part.max() + 1) if ((part == k) & ok).sum() > 3]; o += [(v[k - 1][1] + v[k + 1][1]) / 2 - v[k][1] for k in range(1, len(v) - 1) if not v[k][0]]
    return np.median(o), *np.quantile(o, (.05, .95))


def surface(i, width, R=10., cone=25.): return dilate(stripes((np.arange(256 * SUB) + .5) * PX / SUB, width, X0[i]), PX / SUB, R, cone)


# ---------------------------------------------------------------- the methods: each returns height, amplitude (as recorded), phase, shape (trace/retrace, 256)
def twin(i, P, model="loss", **k):
    """Settings of line i through the twin. k: changes used to test a cause. blunt: the tip is this many times blunter than when the distance curves were recorded (attraction and loss grow
    with the radius, stiffness with its square root)."""
    p = best("grating", model)["p"]; S, scale = sample(p), k.get("scale", p[3]); b = k.get("blunt", P["blunt"]); S = replace(S, R=S.R * b, loss=S.loss * b); gain = k.get("gain", P["per_unit"] * G["gain"][i]); dwell = k.get("dwell", DWELL); fp = k.get("f_piezo", P["f_piezo"]); A0, Asp = RATIO * G["drive"][i] * scale, SET * G["setpoint"][i] * scale
    h = surface(i, P["width"], k.get("R", 10.), k.get("cone", 25.)); n = len(h); d = dwell / SUB; pre = int(.05 / d); t = Twin(LEVER, S, Loop(gain=gain / scale, f_piezo=fp, noise=NOISE * scale), dt=2e-6)
    w, w0, F0 = t._drive(A0, 0. if model == "first" else detuning(PHASE0, LEVER)); ph = np.arctan2(w * w0 / LEVER.Q, w0 ** 2 - w ** 2); hs = np.r_[np.full(pre, h[0]), h, np.full(pre, h[-1]), h[::-1]]
    o, _, _ = run(table(S), hs, np.tile(S.row, (len(hs), 1)), d, LEVER.k, LEVER.Q, w, w0, F0, h[0] + Asp + 1.5, 0., Asp, t.loop.gain, 0., 5000., fp, t.loop.noise, 0., t._thermal(), t.dt, i, True, (A0 * np.cos(ph), -A0 * np.sin(ph)))
    def rec(y, slow=True):
        """As stored: the 320 Hz filter written in the header, then one value per pixel."""
        if slow:
            q = 1 - np.exp(-2 * np.pi * 320 * d); s, y = y[0], y.copy()
            for j, v in enumerate(y): s += q * (v - s); y[j] = s
        y = np.stack([y[pre:pre + n], y[2 * pre + n:]]).reshape(2, 256, SUB).mean(-1); y[1] = y[1][::-1]; return y
    return rec(o[:, 0], False), rec(o[:, 1]) / scale, rec(turn(o[:, 2])) + (PHASE0 - 90 if model == "first" else 0), rec(np.maximum(force(o[:, 3] - o[:, 4], S), 0), False)


@njit(cache=True)
def _wall(h, A0, Asp, gain, tau, kp, kd, dt, steps, pre):
    n = len(h); z = np.zeros((2 * n, 2)); zi = zp = h[0] + Asp; A = det = Asp
    for i in range(-pre, 2 * n):
        s = h[0] if i < 0 else h[i] if i < n else h[2 * n - 1 - i]; a = b = 0.
        for _ in range(steps): A += dt / tau * (min(A0, max(0., zp - s)) - A); det += kd * (A - det); zi += gain * (Asp - det) * dt; zp += kp * (zi - zp); a += zp; b += det
        if i >= 0: z[i, 0] = a / steps; z[i, 1] = b / steps
    return z


def wall(i, P):
    """The loop alone: same gain, filters and surface as the twin, but no force law. A hard wall cuts the amplitude one to one with the distance, and the lever follows with its free ring-up time."""
    c = best("grating")["p"][3]; h = surface(i, P["width"]); d = DWELL / SUB; m = 40; dt = d / m; f = lambda v: 1 - np.exp(-2 * np.pi * v * dt)
    o = _wall(h, RATIO * G["drive"][i] * c, SET * G["setpoint"][i] * c, P["per_unit"] * G["gain"][i] / c, LEVER.Q / np.pi / LEVER.f0, f(P["wall_piezo"]), f(5000.), dt, m, int(.05 / d)); y = []
    for j in (0, 1):
        v = o[:, j].copy()
        if j:
            q = 1 - np.exp(-2 * np.pi * 320 * d); s = v[0]
            for k in range(len(v)): s += q * (v[k] - s); v[k] = s
        v = v.reshape(2, 256, SUB).mean(-1); v[1] = v[1][::-1]; y.append(v)
    return y[0], y[1] / c, constant(i)[1]


def constant(i): return np.full((2, 256), SET * G["setpoint"][i]), np.full((2, 256), np.median([med("phase", j) for j in CAL]))
def flat(i): return (np.zeros((2, 256)), *constant(i))
def dilation(i, width): h = surface(i, width).reshape(256, SUB).mean(1); return (np.stack([h, h]), *constant(i))


FEATURE = np.stack([np.log(G["drive"]), 2 * G["setpoint"] / G["drive"], np.log(G["gain"])], 1)
def neighbour(i, pool=CAL):
    """The measured calibration line with the most similar settings, moved to the position of the stripes and to the amplitude of this one."""
    j = min((j for j in pool if j != i), key=lambda j: np.abs(FEATURE[j] - FEATURE[i]).sum()); k = px - (X0[i] - X0[j]) / PX; k = np.where(k < 0, k + PITCH / PX, np.where(k > 255, k - PITCH / PX, k)); e = G["height"][j].mean(0); c = np.polyfit(px, e - dilation(j, 25.3)[0][0], 1); q = G["drive"][i] / G["drive"][j]
    mv = lambda y: np.stack([np.interp(k, px, r) for r in y]); return mv(G["height"][j] - np.polyval(c, px)), (mv(G["amplitude"][j]) - SET * G["setpoint"][j]) * q + SET * G["setpoint"][i], mv(G["phase"][j])


def average(i, k, pool=CAL):
    """The mean of the k most similar calibration lines, each moved as above. k is chosen on the calibration settings, each predicted from the others."""
    o = sorted((j for j in pool if j != i), key=lambda j: np.abs(FEATURE[j] - FEATURE[i]).sum())[:k]; q = [neighbour(i, [j]) for j in o]; return tuple(np.mean([v[c] for v in q], 0) for c in range(3))


# ---------------------------------------------------------------- scores
def move(y, s, lag): return np.stack([np.interp(np.clip(px - s - d, 0, 255), px, r) for r, d in zip(y, (lag, -lag))])


def lag(h): return float(np.std((h[0] - h[1])[8:-8]))
def ripple(a): return float(1.48 * np.median(np.abs(a - np.median(a))))                                       # nm: noise on the flat parts; the edges do not enter


def score(i, y, lag_h=0., lag_a=0.):
    """Height: one shift along the line, one offset and one slope are free for every method, then the rms error over trace and retrace. Same shift for amplitude and phase."""
    m = G["height"][i]; b = None
    for s in np.arange(-1.5, 1.51, .1):
        p = move(y[0], s, lag_h); p = p + np.polyval(np.polyfit(np.r_[px, px], (m - p).ravel(), 1), px); e = np.sqrt(np.mean((p - m) ** 2)); b = (e, s, p) if b is None or e < b[0] else b
    a, f = move(y[1], b[1], lag_a), move(y[2], b[1], lag_a); return dict(height=float(b[0]), error=float(np.sqrt(np.mean((a - G["amplitude"][i]) ** 2))), phase=float(np.median(np.abs(f - G["phase"][i]))), lag=abs(lag(b[2]) - lag(m)), ripple=ripple(y[1]), phase_median=float(np.median(f))), (b[2], a, f)


def job(a): i, P, k = a; return twin(i, P, **k)


def show(name, r): v = {k: np.array([q[k] for q in r]) for k in ("height", "error", "phase", "lag")}; print(f"  {name:46s} height {np.median(v['height']):5.2f} nm   error signal {np.median(v['error']):5.3f} nm   phase {np.median(v['phase']):5.1f} deg   trace-retrace {np.median(v['lag']):5.2f} nm   (means {v['height'].mean():.1f} {v['error'].mean():.2f} {v['phase'].mean():.1f} {v['lag'].mean():.1f})", flush=True)


def fit(pool):
    """The numbers of the instrument that no file gives, one at a time, on the calibration settings. Mean of the logarithm of the error, so that a few wild lines do not decide."""
    P = dict(START, per_unit=json.loads((HERE / "loop_gain.json").read_text())["grating_per_unit"]); mean = lambda r, k: float(np.mean([np.log(q[k]) for q in r])); trail = []
    def run_all(Q): y = pool.map(job, [(i, Q, {}) for i in CAL], chunksize=2); return y, [score(i, q, P["lag_h"], P["lag_a"])[0] for i, q in zip(CAL, y)]
    c = []
    for fp in (4e3, 8e3, 1.6e4, 2.4e4):                                                                     # the two together, because both decide whether the loop is stable
        for b in (1., 2., 3., 4., 6.): y, r = run_all(dict(P, f_piezo=fp, blunt=b)); e = [mean(r, "error"), mean(r, "phase")]; c.append((sum(e), fp, b, y)); trail.append(["f_piezo, blunt", fp, b, *e]); print(f"piezo {fp:.0f} Hz, tip {b:g} times blunter: log error of the error signal {e[0]:.3f}, of the phase {e[1]:.3f}, height {mean(r, 'height'):.3f}", flush=True)
    _, P["f_piezo"], P["blunt"], y = min(c, key=lambda q: q[0]); c = []
    for v in (24.8, 25.3, 25.8): q, r = run_all(dict(P, width=v)); c.append((mean(r, "height"), v, q)); trail.append(["width", v, c[-1][0]])
    _, P["width"], y = min(c, key=lambda q: q[0])
    for key, metric in (("lag_h", "height"), ("lag_a", "error")):
        c = [(mean([score(i, q, **{key: v})[0] for i, q in zip(CAL, y)], metric), v) for v in np.arange(-1.2, .61, .1).round(2)]; P[key] = float(min(c)[1]); print(key, P[key]); trail += [[key, float(v), e] for e, v in c]
    c = [(mean([score(i, dilation(i, w), lag_h=s)[0] for i in CAL], "height"), w, float(s)) for w in (24.3, 24.8, 25.3, 25.8, 26.3) for s in (0., .2, .3, .4, .5, .6)]; P["dilation_width"], P["dilation_lag"] = min(c)[1:]
    c = [(mean([score(i, y, P["lag_h"], s)[0] for i, y in w], "error"), fp, float(s)) for fp in (4e3, 8e3, 1.6e4, 2.4e4) for w in ([(i, wall(i, dict(P, wall_piezo=fp))) for i in CAL],) for s in (-1., -.9, -.8, -.7, -.6)]; e, P["wall_piezo"], P["wall_lag"] = min(c); print(f"loop with a hard wall: log error {e:.3f}")      # the simple model gets its own best numbers
    P.pop("trail", None); print(P); (HERE / "grating_params.json").write_text(json.dumps(dict(P, trail=trail)))


if __name__ == "__main__":
    a = sys.argv[1:]; todo = "fit" if "fit" in a else "test"; print(f"free amplitude / drive {RATIO:.3f}, setpoint recorded / set {SET:.3f}, free phase {PHASE0:.1f}, noise {NOISE:.4f} nm/sqrt(Hz), {len(CAL)} calibration and {len(TEST)} held-out settings")
    d = depth(); print("depth measured on the calibration settings %.1f nm, 5-95 %% %.1f-%.1f; used %.1f" % (*d, DEPTH)); assert abs(d[0] - DEPTH) < .5
    with Pool(int(a[-1]) if a and a[-1].isdigit() else 2) as pool:
        if todo == "fit": fit(pool); sys.exit()
        P = json.loads((HERE / "grating_params.json").read_text()); out = dict(test=TEST.tolist(), settings=[[float(G[k][i]) for k in ("drive", "setpoint", "gain")] for i in TEST], measured=[dict(lag=lag(G["height"][i]), ripple=ripple(G["amplitude"][i]), phase=med("phase", i)) for i in TEST], methods={}, causes={}); L = (P["lag_h"], P["lag_a"])
        print("held-out settings, median error"); y = pool.map(job, [(i, P, {}) for i in TEST], chunksize=1); np.savez_compressed(HERE / "grating_lines.npz", test=TEST, **{k: np.array([q[j] for q in y], np.float32) for j, k in enumerate(("height", "amplitude", "phase", "force"))})
        M = out["methods"]; M["twin"] = [score(i, q, *L)[0] for i, q in zip(TEST, y)]; M["loop with a hard wall, no force law"] = [score(i, wall(i, P), P["lag_h"], P["wall_lag"])[0] for i in TEST]; M["flat guess"] = [score(i, flat(i))[0] for i in TEST]; M["tip dilation"] = [score(i, dilation(i, P["dilation_width"]), P["dilation_lag"])[0] for i in TEST]; M["nearest measured line"] = [score(i, neighbour(i))[0] for i in TEST]; near = [float(np.mean([np.log(score(i, average(i, k))[0]["error"]) for i in CAL])) for k in range(1, 11)]; k = out["lines averaged"] = int(np.argmin(near)) + 1; out["log error on the calibration settings, 1 to 10 lines averaged"] = near; M["mean of the nearest lines"] = [score(i, average(i, k))[0] for i in TEST]; print("lines averaged, chosen on the calibration settings:", k)
        M["same setting, line before"] = [score(i, (G["before"][i, :2] * 1e9, G["before"][i, 2:4] * 1e9, G["before"][i, 4:6]))[0] for i in TEST]
        for k, v in M.items(): show(k, v)
        rng = np.random.default_rng(0); out["paired"] = {}
        for k in ("flat guess", "tip dilation", "nearest measured line", "mean of the nearest lines", "loop with a hard wall, no force law", "same setting, line before"):
            for m in ("height", "error", "phase", "lag"):
                d = np.array([p[m] - q[m] for p, q in zip(M["twin"], M[k])]); b = [np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(4000)]; out["paired"][f"{m}: twin minus {k}"] = dict(median=float(np.median(d)), ci=[float(v) for v in np.quantile(b, (.025, .975))], twin_better=int((d < 0).sum()), n=len(d), wilcoxon_p=float(wilcoxon(d).pvalue)); print("   ", f"{m}: twin minus {k}", out["paired"][f"{m}: twin minus {k}"])
        # the same comparison on the calibration settings (the twin was adjusted there, so this flatters it), and which settings oscillate: noise of the flat parts above 0.5 nm
        y = pool.map(job, [(i, P, {}) for i in CAL], chunksize=2); a = [score(i, q, *L)[0] for i, q in zip(CAL, y)]; b = [score(i, wall(i, P), P["lag_h"], P["wall_lag"])[0] for i in CAL]; d = np.array([p["error"] - q["error"] for p, q in zip(a, b)]); shaky = lambda r: [int(i) for i, q in r if q["ripple"] > .5]
        out["calibration"] = dict(n=len(CAL), twin=float(np.median([q["error"] for q in a])), wall=float(np.median([q["error"] for q in b])), twin_better=int((d < 0).sum()), wilcoxon_p=float(wilcoxon(d).pvalue)); print("calibration settings, error signal:", out["calibration"])
        out["oscillating"] = dict(measured=[int(i) for i in np.r_[CAL, TEST] if ripple(G["amplitude"][i]) > .5], held_out=TEST.tolist(), twin=shaky([*zip(CAL, a), *zip(TEST, M["twin"])]), wall=shaky([*zip(CAL, b), *zip(TEST, M["loop with a hard wall, no force law"])]), nearest=shaky(zip(TEST, M["nearest measured line"]))); print("oscillating settings:", out["oscillating"])
        # the fit chose the bluntest tip and the slowest piezo it was offered: calibration settings only, beyond those values. Not used for the results
        out["beyond the fitted range: piezo, blunt, log error of the error signal, of the phase"] = []
        for fp, b in ((2e3, 6.), (2e3, 9.), (2e3, 13.), (4e3, 6.), (4e3, 9.), (4e3, 13.)):
            r = [score(i, q, *L)[0] for i, q in zip(CAL, pool.map(job, [(i, dict(P, f_piezo=fp, blunt=b), {}) for i in CAL], chunksize=2))]; v = [fp, b, *(float(np.mean([np.log(q[k]) for q in r])) for k in ("error", "phase"))]; out["beyond the fitted range: piezo, blunt, log error of the error signal, of the phase"].append(v); print("  piezo %.0f Hz, tip %g times blunter: %.3f, %.3f" % tuple(v), flush=True)
        # settings far from every calibration setting: does the copy still win there?
        far = np.array([min(np.abs(FEATURE[j] - FEATURE[i]).sum() for j in CAL) for i in TEST]); out["distance"] = far.tolist()
        print("one change at a time")
        for name, k in {"gain as fitted on AlScN, the same for all": dict(gain=json.loads((HERE / "loop_gain.json").read_text())["alscn_gain"]), "time per pixel 1.95 ms (no turning time)": dict(dwell=.5 / 1.0016 / 256), "piezo 2 kHz (first assumption)": dict(f_piezo=2e3), "amplitude as stored, scale 1": dict(scale=1.), "no energy loss at touch": dict(model="detuned"), "no loss, free phase set to 90": dict(model="first"),
                        "tip as sharp as in the distance curves": dict(blunt=1.), "shape only: edges widened by a 100 nm tip": dict(R=100.), "shape only: tip cone 35 degrees": dict(cone=35.)}.items():
            y = pool.map(job, [(i, P, k) for i in TEST], chunksize=1); out["causes"][name] = [score(i, q, *L)[0] for i, q in zip(TEST, y)]; show(name, out["causes"][name])
    (HERE / "grating.json").write_text(json.dumps(out))
