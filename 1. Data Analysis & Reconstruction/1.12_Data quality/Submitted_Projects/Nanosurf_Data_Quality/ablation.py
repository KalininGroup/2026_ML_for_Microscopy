"""Ablation study: remove one part of the method at a time, or add another score to it, and measure what breaks. Writes results/ablation.json.
  A  300 simulated scans: rank agreement with the true quality (the same scans as compare.py)
  B  edits that make a simulated scan worse: does the score fail to fall?
  C  six faults added by computer to each of the 40 real scans: which measurement notices which fault?
  D  retune or replace: which measurements does the verdict need? (uses results/wear_runs.json)
  E  real repeat scans: does a score of one scan predict what a later scan of the same spot repeats?
Usage: python ablation.py 6000000"""
import json, os, sys, multiprocessing as mp, numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr
import afmq, metrics, onepass, twin, validate as va, wear

def parts(f, b):
    r = afmq.score(f, b, 1000); p = metrics.panel(f, b, 1000); w = " ".join(r["warnings"])
    return {**{k: r[k] for k in ("Q", "corr", "real", "clean", "guard", "blur_nm", "tip_x", "tip_y", "double_tip")}, "one": onepass.score(f, 1000)["fidelity"], "ssim": p["SSIM"], "psnr": p["PSNR"], "double": "double tip" in w, "warned": bool(w)}

g = lambda *x: float(np.prod(x) ** (1 / len(x)))
SCORES = {"Q (recommended)": lambda r: r["Q"],
          "without answer 1, overall match": lambda r: r["real"] * r["clean"] * r["guard"], "without answer 2, small details": lambda r: r["corr"] * r["clean"] * r["guard"],
          "without answer 3, all checks": lambda r: g(r["corr"], r["real"]), "without the artifact checks": lambda r: g(r["corr"], r["real"]) * r["guard"], "without the smoothing check": lambda r: g(r["corr"], r["real"]) * r["clean"],
          "One-pass model": lambda r: r["one"], "Mix of Q and one-pass model": lambda r: g(r["Q"], r["one"]), "SSIM": lambda r: r["ssim"], "PSNR": lambda r: r["psnr"], "Plain correlation": lambda r: r["corr"]}

def sim(i): f, b, z, info = va.make(i); return dict(parts(f, b), truth=twin.truth(f, z)["detail"], art=bool(info["art"]))
def edits(i):
    s = va.SEED0 + 2000 + i; z = twin.surface(s); f, b = twin.scan(z, blur=11, noise=.06, pink=.05, seed=s, hyst=0); t = lambda F, B: dict(parts(F, B), truth=twin.truth(F, z)["detail"])
    return {"original": [t(f, b)], **{k: [t(*p) for p in v] for k, v in va.tricks(f, b).items()}}
def real(a):
    import cluster_real as cr
    i, k = a
    if k == 7: d = np.load("data/silicon.npz"); return dict(parts(*(gaussian_filter(d[q][i].astype(float), 1.5) for q in ("topo_for", "topo_bac"))), i=i, k=k)
    f, b, _ = cr.fault(i, k, 3); return dict(parts(f, b), i=i, k=k)

if __name__ == "__main__":
    from cluster_real import STATES, NM
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", 6))) as p: A = p.map(sim, range(300), 5); B = p.map(edits, range(8), 1); C = p.map(real, [(i, k) for i in range(40) for k in range(8)], 4)
    t = np.array([r["truth"] for r in A]); art = np.array([r["art"] for r in A]); out = dict(seed=va.SEED0, scores={}, faults=STATES[1:] + ["smoothed by software"]); rng = np.random.default_rng(0); boot = [rng.integers(0, 300, 300) for _ in range(1000)]; nm = np.array(NM)
    T = {(r["i"], r["k"]): r for r in C}; PR = json.load(open("results/validation.json"))["real"]["pairs"]; q = np.array([SCORES["Q (recommended)"](r) for r in A])
    def noticed(f):
        """Faults on real scans, out of 40: the score moves by more than twice its usual scatter between untouched scans of one probe."""
        M = np.array([[f(T[i, k]) for k in range(8)] for i in range(40)], float); sd = np.sqrt(np.mean([M[nm == p, 0].var(ddof=1) for p in set(NM)])); return M, float(sd)
    for n, f in SCORES.items():
        v = np.array([f(r) for r in A]); M, sd = noticed(f); fool = {}
        for e in B:
            o = e["original"][0]
            for k, L in e.items():
                for r in L if k != "original" else []:
                    if r["truth"] < o["truth"] - .05: fool.setdefault(k, []).append(bool(f(r) >= f(o) - .02 * abs(f(o))))
        o = dict(rank=spearmanr(v, t)[0], rank_clean=spearmanr(v[~art], t[~art])[0], rank_artifact=spearmanr(v[art], t[art])[0], gain=np.quantile([spearmanr(v[s], t[s])[0] - spearmanr(q[s], t[s])[0] for s in boot], (.025, .975)).tolist(),
                 fooled=int(sum(map(sum, fool.values()))), edits=int(sum(map(len, fool.values()))), fooled_by={k: [int(sum(x)), len(x)] for k, x in fool.items()}, noticed=(M[:, 1:] < M[:, :1] - 2 * sd).sum(0).tolist(), scatter=sd, mean_error=float(np.abs(v - t).mean()),
                 repeat=spearmanr([f(T[x["i"], 0]) for x in PR], [x["seen"] for x in PR])[0]); out["scores"][n] = o
        print(n.ljust(34), "rank %.3f (no artifacts %.3f, artifacts %.3f) vs Q %+.3f..%+.3f | fooled %d/%d" % (o["rank"], o["rank_clean"], o["rank_artifact"], *o["gain"], o["fooled"], o["edits"]), "| noticed on real", o["noticed"], "| repeat %.2f | err %.3f" % (o["repeat"], o["mean_error"]), flush=True)
    out["who"], W = {}, {}                                # the team: which check notices which fault, and all together
    for n, f, side in (("Q", lambda r: r["Q"], -1), ("Feedback blur", lambda r: np.log(r["blur_nm"]), 1), ("across", lambda r: r["tip_y"], -1), ("along", lambda r: r["tip_x"], -1)): M, sd = noticed(f); W[n] = side * (M[:, 1:] - M[:, :1]) > 2 * sd
    W["Sharpness, both directions"] = W.pop("across") & W.pop("along"); W["Warnings"] = np.array([[T[i, k]["warned"] for k in range(1, 8)] for i in range(40)]); W["All four together"] = np.any(list(W.values()), 0); out["who"] = {k: v.sum(0).tolist() for k, v in W.items()}
    out["false_warnings"] = sum(T[i, 0]["warned"] for i in range(40)); print(out["faults"]); [print(k.ljust(28), v) for k, v in out["who"].items()]; print("warnings on untouched scans", out["false_warnings"])
    # Trust: where Q and the one-pass model disagree, is Q less accurate?
    one = np.array([r["one"] for r in A]); d = np.abs(q - one); out["trust"] = dict(agree=int((d <= .1).sum()), err_agree=float(np.abs(q - t)[d <= .1].mean()), err_disagree=float(np.abs(q - t)[d > .1].mean())); print("trust", out["trust"])
    W = json.load(open("results/wear_runs.json")); c = lambda x, s: wear.cusum(x, s) > wear.LIMIT; V = {}
    for l in ("first", "second"):
        st = [r for j, r in zip(W["jobs"], W["runs"]) if j[:2] == ["stable", l]]; sd = {k: float(np.mean([np.std(r[k], ddof=1) for r in st[:wear.N]])) for k in wear.KEYS}
        for k in wear.KINDS:
            for r in [r for j, r in zip(W["jobs"], W["runs"]) if j[:2] == [k, l]][-wear.N:]:
                y, x, raw, rq, Q = (c(r[a], sd[a]) for a in ("tip_y", "tip_x", "sharp_raw", "rq", "Q")); m = np.array(r["loop_misfit"]) > .08
                for n, a in {"Both directions (recommended)": y & (x | m), "Across the lines only": y, "Along the lines only": x, "Along, feedback blur left in": raw, "Roughness": rq, "Q": Q}.items():
                    z = V.setdefault(n, dict(worn=[0, 0], other=[0, 0]))["worn" if "wear" in k else "other"]; z[0] += bool(a.any()); z[1] += 1
    out["verdict"] = V; [print(k.ljust(32), v) for k, v in V.items()]; json.dump(out, open("results/ablation.json", "w"), indent=1)
