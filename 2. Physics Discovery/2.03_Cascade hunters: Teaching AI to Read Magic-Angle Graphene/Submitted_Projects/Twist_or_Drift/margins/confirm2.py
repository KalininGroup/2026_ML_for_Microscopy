"""Second, separately locked test (protocol: PREREG_C2.md): the edge-and-margin rule R2 on 24 fresh library materials.

Each material is rendered under the task condition of the main test and fitted with (a) its own member removed
("member") and (b) every member of its angle removed ("node": the true angle is missing from the grid).
R2: trust a call if margin >= 0.10 and the fitted angle is strictly inside the angle range of the members in use.

Usage: python confirm2.py --lock | --run [--budget S] | --analyze        (stats: confirm2_stats.jsonl)
"""
import argparse, json, sys, time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import mcommon as mc

HERE = Path(__file__).resolve().parent
THRESH = 0.10
REPS = (0, 1)
SAMPLE_SEED, BOOT_SEED, INDEX_OFFSET = 20261722, 20261723, 1000   # map seed: SeedSequence([20261717, 1000 + library index, rep])
ALREADY_USED = {"th1.04_xi10_eps6", "th1.06_xi10_eps6"} | {m["src"] for m in mc.MATERIALS if m["kind"] == "library"}


def materials():
    names, P = mc.lib_labels()
    rng = np.random.default_rng(SAMPLE_SEED)
    out = []
    for th in sorted({round(float(t), 2) for t in P[:, 0]}):
        pool = [n for n, p in zip(names, P) if abs(p[0] - th) < 1e-9 and n not in ALREADY_USED]
        out += sorted(rng.choice(pool, size=4, replace=False).tolist())
    return out


def jobs():
    for rep in REPS:
        for name in materials():
            for mode in ("member", "node"):
                for win in mc.WINDOWS:
                    yield dict(id=f"task{rep}|{mode}|{name}|{win}", rep=rep, material=name, mode=mode, window=win)


def fit_excluding(fitter, Z, v, g, excluded):
    names, _ = mc.lib_labels()
    full = list(fitter.names)
    try:
        fitter.names = [n for n in full if n not in excluded]
        r = fitter.run(Z, v, g)
    finally:
        fitter.names = full
    T = np.full((len(names), 4), np.nan)
    for i, n in enumerate(names):
        if n in r["chi2"]:
            T[i] = [r["chi2"][n][q] for q in mc.PROFILE_ORDER]
    return T, int(r["npix"])


def lock_digests():
    return {n: mc.sha256(HERE / n) for n in ("PREREG_C2.md", "confirm2.py", "mcommon.py", "LOCK.json", "stats.jsonl")}


def do_lock():
    f = HERE / "LOCK_C2.json"
    if f.exists():
        raise SystemExit("LOCK_C2.json exists; it is written once")
    f.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), sha256=lock_digests(),
                                 materials=materials(), n_fits=len(list(jobs())), threshold=THRESH), indent=1))
    print(f.read_text())


def check_lock():
    f = HERE / "LOCK_C2.json"
    if not f.exists():
        raise SystemExit("LOCK_C2.json is missing")
    lock = json.loads(f.read_text())
    cur = lock_digests()
    for n in ("PREREG_C2.md", "confirm2.py", "mcommon.py"):
        if cur[n] != lock["sha256"][n]:
            raise SystemExit(f"{n} differs from the locked digest")
    assert lock["materials"] == materials()
    return lock


def do_run(budget):
    t0 = time.time(); lock = check_lock()
    out = HERE / "confirm2_stats.jsonl"
    done = {json.loads(s)["id"] for s in out.read_text().splitlines() if s.strip()} if out.exists() else set()
    todo = [j for j in jobs() if j["id"] not in done]
    print(f"locked {lock['utc']}; {len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return
    from chid.fit import Fitter
    fitter = Fitter("hard"); names, P = mc.lib_labels(); v, g = mc.axes(); masks = mc.window_masks(v, g)
    cache = {}
    with out.open("a") as fh:
        for j in todo:
            if time.time() - t0 > budget:
                print("budget reached before", j["id"]); break
            i = names.index(j["material"]); truth = [float(x) for x in P[i]]
            if (j["material"], j["rep"]) not in cache:
                cas = mc.cascade_of(dict(key=j["material"], kind="library", src=j["material"], truth=tuple(truth)))
                cache[(j["material"], j["rep"])] = mc.render(cas, "task", INDEX_OFFSET + i, j["rep"], v, g)
            Z, p, glitch, nu_true = cache[(j["material"], j["rep"])]
            excluded = [j["material"]] if j["mode"] == "member" else [n for n, q in zip(names, P) if abs(q[0] - truth[0]) < 1e-9]
            mb, mg = masks[j["window"]]
            t1 = time.time()
            T, npix = fit_excluding(fitter, Z[np.ix_(mb, mg)], v[mb], g[mg], set(excluded))
            s = mc.statistics(T, npix, truth[0])
            present = np.isfinite(T).all(1)
            lo, hi = P[present, 0].min(), P[present, 0].max()
            row = dict(j, library_index=i, truth=truth, n_excluded=len(excluded), **{k: s[k] for k in (
                "best", "theta_hat", "eps_hat", "w_hat", "second", "theta_second", "chi2_best", "chi2_second", "margin", "loss_pp",
                "npix", "abs_err", "wrong", "p_near")},
                       edge_present=bool(abs(s["theta_hat"] - lo) < 1e-9 or abs(s["theta_hat"] - hi) < 1e-9),
                       angle_range=[float(lo), float(hi)], params=p,
                       chi2=[None if not np.isfinite(r).all() else [float(x) for x in r] for r in T],
                       seconds=round(time.time() - t1, 2), utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
            fh.write(json.dumps(row) + "\n"); fh.flush()
            print(f"{row['id']:50s} theta {row['theta_hat']:.2f} margin {row['margin']:.4f} edge {int(row['edge_present'])} wrong {int(row['wrong'])}", flush=True)
    print(f"elapsed {time.time() - t0:.1f} s")


RULES = {"R1_margin": lambda r: r["margin"] >= THRESH, "R2_margin_and_interior": lambda r: r["margin"] >= THRESH and not r["edge_present"],
         "interior_only": lambda r: not r["edge_present"], "trust_all": lambda r: True}


def rate(o):
    return (sum(r["wrong"] for r in o) / len(o)) if o else None


def do_analyze():
    rows = [json.loads(s) for s in (HERE / "confirm2_stats.jsonl").read_text().splitlines() if s.strip()]
    assert len(rows) == len(list(jobs())) and len({r["id"] for r in rows}) == len(rows), "incomplete run"
    rng = np.random.default_rng(BOOT_SEED)
    S = dict(n_rows=len(rows), threshold=THRESH, sets={})
    for sname, modes in (("both", ("member", "node")), ("member", ("member",)), ("node", ("node",))):
        o = [r for r in rows if r["mode"] in modes]
        by = defaultdict(list)
        for r in o:
            by[r["material"]].append(r)
        keys = sorted(by)
        cell = lambda q, e, f: [r for r in q if r["edge_present"] == e and (r["margin"] < THRESH) == f]
        X = dict(n=len(o), wrong=sum(r["wrong"] for r in o), n_materials=len(keys), base_rate=rate(o), rules={},
                 edge_x_margin={f"{'edge' if e else 'interior'}|{'m<0.10' if f else 'm>=0.10'}": dict(n=len(cell(o, e, f)), wrong=sum(r["wrong"] for r in cell(o, e, f)))
                                for e in (False, True) for f in (False, True)})
        boots = [[r for k in rng.integers(len(keys), size=len(keys)) for r in by[keys[k]]] for _ in range(2000)]
        for rn, f in RULES.items():
            t = [r for r in o if f(r)]
            d = np.array([(rate([r for r in b if f(r)]), rate([r for r in b if f(r)]) - rate(b)) for b in boots if any(f(r) for r in b)])
            X["rules"][rn] = dict(trusted=len(t), wrong=sum(r["wrong"] for r in t), risk=rate(t), coverage=len(t) / len(o),
                                  risk_ci95=[float(np.percentile(d[:, 0], 2.5)), float(np.percentile(d[:, 0], 97.5))],
                                  risk_minus_base=None if not t else rate(t) - rate(o),
                                  risk_minus_base_ci95=[float(np.percentile(d[:, 1], 2.5)), float(np.percentile(d[:, 1], 97.5))],
                                  materials_with_trusted_call=len({r["material"] for r in t}),
                                  materials_with_trusted_wrong_call=sorted({r["material"] for r in t if r["wrong"]}))
        con = {}
        for cn, (ea, fa), (eb, fb) in (("edge_minus_interior_at_high_margin", (True, False), (False, False)),
                                       ("low_minus_high_margin_in_interior", (False, True), (False, False))):
            d = [rate(cell(b, ea, fa)) - rate(cell(b, eb, fb)) for b in boots if cell(b, ea, fa) and cell(b, eb, fb)]
            pa, pb = rate(cell(o, ea, fa)), rate(cell(o, eb, fb))
            con[cn] = dict(difference=None if pa is None or pb is None else pa - pb,
                           ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))] if len(d) >= 200 else None, valid_draws=len(d))
        X["contrasts"] = con
        R2 = X["rules"]["R2_margin_and_interior"]
        if R2["trusted"] < 10 or X["wrong"] < 5:
            X["verdict_R2"] = "NOT ESTIMABLE"
        elif R2["risk"] >= X["base_rate"]:
            X["verdict_R2"] = "REFUTED"
        elif R2["risk"] <= 0.5 * X["base_rate"] and R2["risk_minus_base_ci95"][1] < 0:
            X["verdict_R2"] = "SUPPORTED"
        else:
            X["verdict_R2"] = "INCONCLUSIVE"
        S["sets"][sname] = X
        print(sname, "n", X["n"], "wrong", X["wrong"], "|", {rn: f"{R['wrong']}/{R['trusted']}" for rn, R in X["rules"].items()},
              "| R2 d", R2["risk_minus_base"], R2["risk_minus_base_ci95"], "|", X["edge_x_margin"], "|", X["verdict_R2"])
    (HERE / "confirm2_summary.json").write_text(json.dumps(S, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", action="store_true"); ap.add_argument("--run", action="store_true")
    ap.add_argument("--analyze", action="store_true"); ap.add_argument("--budget", type=float, default=200.0)
    a = ap.parse_args()
    if a.lock:
        do_lock()
    if a.run:
        do_run(a.budget)
    if a.analyze:
        do_analyze()
