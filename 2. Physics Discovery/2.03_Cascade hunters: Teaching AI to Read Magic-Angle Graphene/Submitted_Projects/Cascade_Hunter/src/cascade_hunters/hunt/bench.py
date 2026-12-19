"""Validation bench on fresh seeds, paired with the baseline, and calibration of the probability temperature.

The 240 test maps are independent draws of the public generator on the same 86 cascades, so maps drawn here with
fresh seeds, exactly as `_pseudo_set.main` draws them (uniform cascade, profiles balanced per level, jitter 0.7-1.3,
float32 storage), estimate the test score directly. Both methods see the same maps (paired comparison). The
interval is a bootstrap stratified by level, on the official weighted score (easy 1, medium 2, hard 3).

    python -m cascade_hunters.hunt.bench --n 100 --seed 101 --workers 8 --out bench/run1     # 300 maps
    python -m cascade_hunters.hunt.bench --calibrate bench/run1 --save models/calibration.json

With --split_half, every other map calibrates tau and the others evaluate.
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
from ..forward import params_for, PROFILES, LEVELS, Grid, make_pseudo
from ..io import theory_index, load_theory
from ..score import score, WEIGHTS
from .decide import probabilities, decide, near_matrix, fit_temperature

_STATE = {}


def draw(n_per_level, seed, names):
    """List of (map_id, level, profile, cascade, seed) in the official way."""
    rng = np.random.default_rng(seed)
    jobs, k = [], 0
    for level in LEVELS:
        profs = [list(PROFILES)[i % len(PROFILES)] for i in range(n_per_level)]
        rng.shuffle(profs)
        for prof in profs:
            jobs.append((f"b{seed}_{k:04d}", level, prof, names[rng.integers(len(names))], int(rng.integers(2**31))))
            k += 1
    return jobs


def _map(job, max_nu_gap):
    _, level, prof, name, seed = job
    c = _STATE.get(("c", name))
    if c is None:
        c = _STATE[("c", name)] = load_theory(name)
    r = np.random.default_rng(seed)
    while True:
        p = params_for(PROFILES[prof], LEVELS[level], r, jitter=(0.7, 1.3))
        try:
            pe = make_pseudo(c, p, Grid.like("wong2020-low"), r, max_nu_gap=max_nu_gap)
            break
        except ValueError:
            continue
    return {k: pe[k].astype(np.float32).astype(float) for k in ("current", "didv", "gate")}, p


def _init(opts):
    from .pipeline import Hunter
    from ..baseline import Baseline
    _STATE["opts"] = opts
    _STATE["hunter"] = Hunter(k=opts["k"], cnn=opts["cnn"], calibration=dict(tau=1.0), edge_prior=False)
    _STATE["baseline"] = Baseline()


def _run(job):
    out = Path(_STATE["opts"]["out"]) / "maps" / f"{job[0]}.json"
    if out.exists():
        return json.loads(out.read_text())
    pe, p = _map(job, _STATE["opts"]["max_nu_gap"])
    H, B = _STATE["hunter"], _STATE["baseline"]
    t0 = time.time()
    a = H.predict(pe["current"], pe["gate"], pe["didv"])
    b = B.predict(pe["didv"], pe["gate"])
    rec = dict(id=job[0], level=job[1], profile=job[2], truth=job[3], misfit=a["misfit"], widening=a["widening"],
               baseline=b["cascade"], seconds=time.time() - t0, fitted_params=a["fitted_params"], true_params=p,
               edge_penalty=a["edge_penalty"], n_cols=a["n_cols"])
    out.write_text(json.dumps(rec, default=float))
    return rec


def evaluate(records, index, tau, edge_prior=False, n_boot=2000, seed=0):
    A = near_matrix(index); by = {r["name"]: r for r in index}
    sub_h, sub_b, ans = {}, {}, {}
    per_map = []
    for r in records:
        mis = dict(r["misfit"])
        if edge_prior:
            mis = {n: m + r["edge_penalty"].get(n, 0.0) / r["n_cols"] for n, m in mis.items()}
        d = decide(probabilities(mis, tau), index, A)
        t = by[r["truth"]]
        ans[r["id"]] = dict(level=r["level"], theta=t["theta"], eps=t["eps"], w0w1=t["w0w1"])
        sub_h[r["id"]] = d
        bb = by[r["baseline"]]
        sub_b[r["id"]] = dict(theta=bb["theta"], eps=bb["eps"], w0w1=bb["w0w1"])
        per_map.append((r["level"], _near(d, t), _near(bb, t)))
    sh, sb = score(sub_h, ans), score(sub_b, ans)
    lo_hi = _bootstrap(per_map, n_boot, seed)
    return dict(hunter=sh, baseline=sb, bootstrap=lo_hi)


def _near(a, t):
    return int(abs(a["theta"] - t["theta"]) <= 0.021 and abs(a["eps"] - t["eps"]) <= 1.0001
               and abs(a["w0w1"] - t["w0w1"]) < 1e-6)


def _bootstrap(per_map, n_boot, seed):
    """Stratified by level: resample maps within each level; weighted score of hunter, baseline, difference."""
    rng = np.random.default_rng(seed)
    levels = sorted({l for l, _, _ in per_map})
    arr = {l: np.array([(h, b) for ll, h, b in per_map if ll == l]) for l in levels}
    wsum = sum(WEIGHTS[l] for l in levels)
    S = []
    for _ in range(n_boot):
        h = b = 0.0
        for l in levels:
            x = arr[l][rng.integers(len(arr[l]), size=len(arr[l]))]
            h += WEIGHTS[l] * x[:, 0].mean(); b += WEIGHTS[l] * x[:, 1].mean()
        S.append((h / wsum, b / wsum, (h - b) / wsum))
    S = np.array(S)
    q = lambda i: [float(np.percentile(S[:, i], 2.5)), float(np.percentile(S[:, i], 97.5))]
    return dict(hunter_95=q(0), baseline_95=q(1), difference_95=q(2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=40, help="maps per level")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--cnn", default=None)
    ap.add_argument("--max_nu_gap", type=float, default=0.151)
    ap.add_argument("--out", default="bench/run")
    ap.add_argument("--calibrate", default=None, help="bench folder: fit tau on its maps")
    ap.add_argument("--save", default=None, help="where to write the calibration json")
    ap.add_argument("--split_half", action="store_true", help="calibrate on every other map, evaluate on the rest")
    a = ap.parse_args(argv)
    index = theory_index()
    if a.calibrate:
        recs = [json.loads(f.read_text()) for f in sorted((Path(a.calibrate) / "maps").glob("*.json"))]
        cal_recs, ev_recs = (recs[0::2], recs[1::2]) if a.split_half else (recs, recs)   # alternate: both halves span all levels
        tau, nll = fit_temperature([(r["misfit"], r["truth"]) for r in cal_recs])
        cal = dict(tau=tau, nll_per_map=nll, n_maps=len(cal_recs), source=str(a.calibrate))
        if a.save:
            Path(a.save).parent.mkdir(parents=True, exist_ok=True); Path(a.save).write_text(json.dumps(cal, indent=1))
        res = {"no_edges": evaluate(ev_recs, index, tau), "edge_prior": evaluate(ev_recs, index, tau, True)}
        print(json.dumps(dict(calibration=cal, **res), indent=1, default=float))
        Path(a.calibrate, "evaluation.json").write_text(json.dumps(dict(calibration=cal, **res), indent=1, default=float))
        return
    names = [r["name"] for r in index]
    jobs = draw(a.n, a.seed, names)
    (Path(a.out) / "maps").mkdir(parents=True, exist_ok=True)
    opts = dict(k=a.k, cnn=a.cnn, out=a.out, max_nu_gap=a.max_nu_gap)
    t0 = time.time(); recs = []
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers, initializer=_init, initargs=(opts,)) as pool:
            for i, r in enumerate(pool.imap_unordered(_run, jobs)):
                recs.append(r); _log(i, len(jobs), r, t0)
    else:
        _init(opts)
        for i, j in enumerate(jobs):
            r = _run(j); recs.append(r); _log(i, len(jobs), r, t0)
    tau, nll = fit_temperature([(r["misfit"], r["truth"]) for r in recs])
    res = dict(calibration=dict(tau=tau, nll_per_map=nll, note="fitted on these same maps; use --split_half for an "
                                "honest estimate"), no_edges=evaluate(recs, index, tau),
               edge_prior=evaluate(recs, index, tau, True))
    Path(a.out, "evaluation.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


def _log(i, n, r, t0):
    best = min(r["misfit"], key=r["misfit"].get)
    print(f"[{i + 1}/{n}] {r['level']:6s} {r['profile']:13s} truth {r['truth']} -> fit {best} | baseline "
          f"{r['baseline']} ({r['seconds']:.0f}s) [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
