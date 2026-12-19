"""D1: why does the old two-lag estimator fail on true temperature holds? Uses the OLD simulator only (development data)."""
import itertools, json, sys
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
from scipy.integrate import solve_ivp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "old_baseline"))
import t210_thermal_drift as old

t = np.linspace(0, 600, 128 * 128); dt = t[1]
zref = old.make_reference_surface()
W = np.array([[.85, .15, 0], [.45, .55, 0], [.15, .75, .10], [.05, .45, .50]])
AD = np.array([[18., 26, -32], [-10, 22, -18], [35, -15, -28]])

def clamp(ramp, hold, peak, seed, noise=.02):
    S = lambda x: np.interp(x, [0, ramp, ramp + hold, ramp + hold + 120], [0, peak, peak, 0])
    f = lambda x, y: [(S(x) - y[0]) / (100 + 2 * y[0]) - y[0] / 650, (y[0] - y[1]) / 340 - y[1] / 900]
    y = solve_ivp(f, (0, 600), [0, 0], t_eval=t, rtol=1e-8, atol=1e-9, max_step=5).y
    T = np.column_stack([S(t), y[0], y[1]])
    return T, T @ W.T + np.random.default_rng(seed).normal(0, noise, (len(t), 4)), T @ AD.T, (ramp, ramp + hold)

def power(th, hold, p, rng):
    T, s, d = old.simulate_thermal_rc(t, dict(t_heat=th, t_hold=hold, p_max=p), rng)
    return T, s, d, (th, th + hold)

def lag(s, tau):
    a = np.exp(-dt / tau); return lfilter([1 - a], [1, -a], s, axis=0)

F = {"instant": lambda s: s, "instant, 10 s smoothing": lambda s: lag(s, 10.)}
def pair(a, b): return lambda s: np.hstack([lag(s, a), lag(s, b)])

def fit(f, runs, lam=.01):
    X = np.vstack([f(r[1]) for r in runs]); Y = np.vstack([r[2] for r in runs])
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)

def score(est, r):
    e = r[2] - est; m = (t >= r[3][0]) & (t < r[3][1])
    img = (old.warp_afm_scan(zref, e) - zref).ravel()
    return [np.sqrt(np.mean(img ** 2)), np.sqrt(np.mean(img[m] ** 2))]

if __name__ == "__main__":
    rng = np.random.default_rng(7)
    A, B = power(120, 240, 2.5, rng), power(45, 180, 3.2, rng)
    C1, C2 = clamp(120, 240, 10, 81), clamp(45, 180, 13, 82)
    extra = clamp(90, 200, 8, 500)         # a third, different temperature run, used only for training
    P2 = power(80, 200, 3.0, np.random.default_rng(501))
    taus = [.5, 1, 2, 4, 8, 16]
    def best(runs):
        return min(itertools.combinations(taus, 2), key=lambda q: sum(np.mean((pair(*q)(r[1]) @ fit(pair(*q), runs) - r[2]) ** 2) for r in runs))
    out = {}
    for tn, tr in [("A only (old recipe)", [A]), ("A + second power run", [A, P2]), ("A + one temperature run", [A, extra])]:
        q = best(tr)
        for name, f in [*F.items(), (f"two-lag {q}", pair(*q))]:
            w = fit(f, tr); out[f"{tn} | {name}"] = {k: np.round(score(f(r[1]) @ w, r), 3).tolist() for k, r in dict(B=B, C1=C1, C2=C2).items()}
    for k, v in out.items(): print("%-58s" % k, v)
    w = fit(pair(.5, 4), [A]); dc = (w[:4] + w[4:]).T
    for nm, T in [("stage only +1 K", [1, 0, 0]), ("holder only +1 K", [0, 1, 0]), ("scanner only +1 K", [0, 0, 1])]:
        T = np.array(T, float)
        print("%-20s truth" % nm, AD @ T, " two-lag steady", np.round(dc @ (W @ T), 1), " instant", np.round(fit(F["instant"], [A]).T @ (W @ T), 1))
        out["steady " + nm] = dict(truth=(AD @ T).tolist(), twolag=(dc @ (W @ T)).tolist(), instant=(fit(F["instant"], [A]).T @ (W @ T)).tolist())
    (HERE / "results").mkdir(exist_ok=True)
    json.dump(out, open(HERE / "results/diagnose.json", "w"), indent=1)
