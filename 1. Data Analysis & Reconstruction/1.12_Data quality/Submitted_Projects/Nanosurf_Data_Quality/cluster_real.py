"""Can scan states be sorted without labels, on real scans? Known faults are added to the 40 real scans by computer. Writes results/cluster_real.json.
Each scan is described by its change against another, untouched scan of the same probe. Labels are used only to check the result."""
import json, os, sys, multiprocessing as mp, numpy as np
from sklearn.metrics import adjusted_rand_score
import afmq, fingerprint as fp, real_tip as rt
STATES = ["healthy", "blunt tip", "double tip", "slow feedback", "high noise", "interference", "damaged lines"]; NM = [m["name"].split("_")[0] for m in json.loads(str(np.load("data/silicon.npz")["meta"]))]

def fault(i, k, seed):
    """Real scan i with fault k. Severity u runs from just visible (0) to strong (1)."""
    d = np.load("data/silicon.npz"); r = np.random.default_rng([seed, i, k]); m, na, nb, L, ph = rt.split(d["topo_for"][i], d["topo_bac"][i]); u = r.random(); info = dict(u=u); s = STATES[k]; n = m.shape[1]; f = np.fft.rfftfreq(n, 2.0); sh = np.exp(-1j * ph)
    if s == "blunt tip": m = rt.tip(m, L, R=15 + 45 * u)
    if s == "double tip": a, q, h = r.uniform(0, np.pi), r.uniform(14, 36), .5 - .45 * u; info.update(dist=q, short=h, at_true=(q * np.cos(a), q * np.sin(a))); m = rt.tip(m, L, double=(q * np.sin(a), q * np.cos(a), h))
    if s == "slow feedback": L2 = L * (1.4 + 1.6 * u); m = np.fft.irfft(np.fft.rfft(m, axis=1) * np.sqrt((1 + (f * L) ** 2) / (1 + (f * L2) ** 2)), n, axis=1); sg = np.sign(np.sum(np.angle(sh)[5:60])) or 1; sh = sh * np.exp(1j * sg * 2 * (np.arctan(f * L2) - np.arctan(f * L)))
    a, b = m + na, np.fft.irfft(np.fft.rfft(m, axis=1) * sh, n, axis=1) + nb
    if s == "high noise": g = (.05 + .15 * u); a, b = a + r.normal(0, g, a.shape), b + r.normal(0, g, a.shape)
    if s == "interference": y, x = np.mgrid[:n, :n] * 2.0; q = r.uniform(15, 60); w = (.05 + .15 * u) * np.sin(2 * np.pi * (x * np.cos(.3) + y * np.sin(.3)) / q); a, b = a + w, b + w
    if s == "damaged lines":
        for q in np.where(r.random(n) < .01 + .09 * u)[0]: w = r.normal(0, .5, 11).repeat(50)[:n]; a[q] += w; b[q] += w
    return a, b, info

def one(j):
    i, k, seed = j; a, b, info = fault(i, k, seed); s = afmq.score(a, b, 1000)
    return dict(i=i, k=k, x=fp.features(a, b, result=s).tolist(), twin=s["double_tip"], at=s["double_at"], Q=s["Q"], warn=s["warnings"], **info)

if __name__ == "__main__":
    SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1; J = [(i, k, SEED) for i in range(40) for k in range(7)]
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", 6))) as p: R = p.map(one, J, 4)
    # reference: the untouched version of the next scan from the same probe
    H = {r["i"]: np.array(r["x"]) for r in R if r["k"] == 0}; nxt = lambda i: next(q for q in [*range(i + 1, 40), *range(40)] if NM[q] == NM[i] and q != i)
    X = np.array([np.array(r["x"]) - H[nxt(r["i"])] for r in R]); X0 = np.array([r["x"] for r in R]); k = np.array([r["k"] for r in R]); u = np.array([r["u"] for r in R]); out = {}
    for t, Z in (("with reference", X), ("without reference", X0)):
        for w, m in (("all", np.ones(len(k), bool)), ("strong half", (u > .5) | (k == 0))):
            l = fp.cluster(Z[m]); out[f"{t}, {w}"] = dict(ari=adjusted_rand_score(k[m], l), clusters=int(l.max() + 1), table=[[int(((k[m] == a) & (l == c)).sum()) for c in range(l.max() + 1)] for a in range(7)], labels=l.tolist()); print(t, w, round(out[f"{t}, {w}"]["ari"], 2), "clusters", l.max() + 1); [print("  ", s.ljust(14), q) for s, q in zip(STATES, out[f"{t}, {w}"]["table"])]
    P = [r for r in R if "possible double tip" in " ".join(r["warn"])]; dt = [r for r in R if r["k"] == 2]; hit = [r for r in P if r["k"] == 2]; err = [min(np.hypot(r["at"][0] - s * r["at_true"][0], r["at"][1] - s * r["at_true"][1]) for s in (1, -1)) for r in hit]
    out["double tip"] = dict(found=len(hit), of=len(dt), false=len(P) - len(hit), clean=len(R) - len(dt), error_nm=err); print("double tip found", len(hit), "of", len(dt), "false", len(P) - len(hit), "of", len(R) - len(dt), "median position error", np.median(err).round(1), "nm, 90%", np.quantile(err, .9).round(1), "missed at", [round(r["short"], 2) for r in dt if r not in hit])
    h = X[k == 0]; out["healthy only"] = int(fp.cluster(h).max() + 1); print("healthy scans alone split into", out["healthy only"], "groups")
    json.dump(dict(seed=SEED, states=STATES, runs=R, X=X.tolist(), out=out), open("results/cluster_real.json", "w"))
