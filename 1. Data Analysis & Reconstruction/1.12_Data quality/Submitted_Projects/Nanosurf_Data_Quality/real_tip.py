"""Semi-real tip test: real silicon scans, with the contact of a blunter or doubled tip applied by computer. Writes results/real_tip.json.
The part both passes share is treated as the surface, reshaped by the new tip, and the noise measured in the same scan is put back.
The two passes get noise from different lines, so that it is independent, as in a real scan."""
import json, os, multiprocessing as mp, numpy as np
from scipy.ndimage import grey_dilation, shift
import afmq

def split(f, b):
    """Shared surface and the leftover noise of each pass, the feedback blur length, and the delay between the passes."""
    a, b = afmq.flatten(f), afmq.flatten(b); s = afmq.spectra(a, b, 1000); n = a.shape[1]; b = np.fft.irfft(np.fft.rfft(b, axis=1) * np.exp(1j * s["phase"]), n, axis=1)
    c = np.clip(np.convolve(np.pad(s["coh"], 4, "edge"), np.ones(9) / 9, "valid"), 0, 1); m = np.fft.irfft(np.fft.rfft((a + b) / 2, axis=1) * (2 * c / (1 + c)), n, axis=1)       # Wiener filter: keep what repeats
    q = (a - b) / np.sqrt(2); return m, q, np.roll(q, len(q) // 2, 0), afmq.feedback_blur(s["f"], s["C"], s["P"])[0], s["phase"]

def rescan(t, na, nb, phase):
    """Score the new surface with the noise and the forward/backward delay of the real scan."""
    return afmq.score(t + na, np.fft.irfft(np.fft.rfft(t, axis=1) * np.exp(-1j * phase), t.shape[1], axis=1) + nb, 1000)

def tip(m, L, **kw):
    """The tip touches first and the feedback blurs afterwards, so: undo the blur along the lines, apply the tip, blur again."""
    if not kw or not any(kw.values()): return m
    h = np.sqrt(1 + (np.fft.rfftfreq(m.shape[1], 2.0) * L) ** 2); F = lambda z, g: np.fft.irfft(np.fft.rfft(z, axis=1) * g, z.shape[1], axis=1); return F(contact(F(m, h), **kw), 1 / h)

def contact(m, R=None, double=None):
    if R: r = 8; y, x = np.mgrid[-r:r + 1, -r:r + 1] * 2.0; m = grey_dilation(m, structure=-(x * x + y * y) / (2 * R), mode="reflect")
    return np.maximum(m, shift(m, (double[0] / 2, double[1] / 2), order=1, mode="reflect") - double[2]) if double else m

CASES = {"tip unchanged": {}, **{f"tip {R} nm": dict(R=R) for R in (5, 10, 20, 40, 60)}, "double, 0.1 nm shorter": dict(double=(14, 14, .1)), "double, 0.2 nm shorter": dict(double=(14, 14, .2)), "double along lines, 0.1 nm": dict(double=(0, 20, .1)), "double, 0.4 nm shorter": dict(double=(14, 14, .4)), "double, 0.6 nm shorter": dict(double=(14, 14, .6))}
def one(i):
    d = np.load("data/silicon.npz"); m, na, nb, L, ph = split(d["topo_for"][i], d["topo_bac"][i]); o = {}
    for k, kw in CASES.items(): t = tip(m, L, **kw); r = rescan(t, na, nb, ph); o[k] = {q: r[q] for q in ("Q", "tip_x", "tip_y", "double_tip", "blur_nm")}; o[k]["rq"] = float((t + na).std()); o[k]["warn"] = r["warnings"]
    return o

if __name__ == "__main__":
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", 4))) as p: R = p.map(one, range(40))
    names = [m["name"].split("_")[0] for m in json.loads(str(np.load("data/silicon.npz")["meta"]))]; json.dump(dict(names=names, runs=R), open("results/real_tip.json", "w"))
    for k in CASES:
        z = {q: np.array([r[k][q] - r["tip unchanged"][q] for r in R]) for q in ("tip_x", "tip_y", "Q", "rq")}; n = np.array(names); sd = {q: np.mean([np.std([R[i]["tip unchanged"][q] for i in np.where(n == p)[0]], ddof=1) for p in set(names)]) for q in z}
        print(k.ljust(28), {q: f"{v.mean():+.2f} ({v.mean() / sd[q]:+.1f} sd, {v.min():+.2f}..{v.max():+.2f})" for q, v in z.items()}, "double-tip warnings", sum(any("double tip" in w for w in r[k]["warn"]) for r in R), "/40")

def grid(i):
    """One real scan at a range of added tip radii."""
    d = np.load("data/silicon.npz"); m, na, nb, L, ph = split(d["topo_for"][i], d["topo_bac"][i]); o = []
    for R in RADII: t = tip(m, L, R=R or None); r = rescan(t, na, nb, ph); o.append([r["tip_y"], r["tip_x"], r["loop_misfit"], float((t + na).std()), r["corr"]])
    return o
RADII = (0, 4, 8, 12, 16, 20, 25, 30, 35, 40)

def alarms(G, names, runs=100, n=30, seed=5):
    """Runs of 30 scans drawn from one probe's real scans. In half of them the tip grows from scan 10. Scatter comes from that probe's untouched scans."""
    from wear import cusum, LIMIT, first
    rng = np.random.default_rng(seed); names = np.array(names); out = {}
    for p in dict.fromkeys(names):
        s = np.where(names == p)[0]; sd = G[s, 0].std(0, ddof=1)
        for w in (0, 1):
            q = []
            for _ in range(runs):
                pick = rng.choice(s, n); add = w * 40 * np.clip(np.arange(n) - 9, 0, None) / (n - 10); X = np.array([[np.interp(a, RADII, G[i, :, k]) for k in range(5)] for i, a in zip(pick, add)])
                y, x, rq = (cusum(X[:, k], sd[k]) > LIMIT for k in (0, 1, 3)); f = first(y & (x | (X[:, 2] > .08))); q.append((f, first(y), first(rq), None if f is None else float(add[f])))
            out[f"{p} {'wear' if w else 'stable'}"] = dict(both=sum(a[0] is not None for a in q), across=sum(a[1] is not None for a in q), roughness=sum(a[2] is not None for a in q), early=sum(a[0] is not None and a[0] < 10 for a in q), radius=[a[3] for a in q if a[3] is not None], scan=[a[0] for a in q if a[0] is not None]); v = out[f"{p} {'wear' if w else 'stable'}"]
            print(p, "wear" if w else "stable", {k: v[k] for k in ("both", "across", "roughness", "early")}, "of", runs, "median added radius", np.median(v["radius"]) if v["radius"] else None, "median scan", np.median(v["scan"]) if v["scan"] else None)
    return out

if __name__ == "__main__":
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", 4))) as p: G = np.array(p.map(grid, range(40)))
    A = alarms(G, names); json.dump(dict(names=names, runs=R, alarms=A, grid=G.tolist()), open("results/real_tip.json", "w"))
