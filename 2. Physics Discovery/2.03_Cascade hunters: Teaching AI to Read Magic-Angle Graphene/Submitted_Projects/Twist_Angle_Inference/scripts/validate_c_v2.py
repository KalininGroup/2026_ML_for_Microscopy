"""Fresh-seed, paired validation suite for Physics v2 vs Baseline & optional ML checkout (Role C).

Usage:
    ./.venv/bin/python scripts/validate_c_v2.py [check480] [paired1200] [test] [real] [--ml-root PATH]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import os
import pickle
import subprocess
import tempfile
import time
from pathlib import Path
import numpy as np

import cascade_hunters as ch
from cascade_hunters.baseline import Baseline
from cascade_hunters.forward import Grid, LEVELS, PROFILES, make_pseudo, params_for
from cascade_hunters.io import load_theory, theory_index
from cascade_hunters.score import report, score
from ch_team import harness
from ch_team.inference import infer, predict, write_submission

PROFILES_ORDER = ("noisy-tip", "warm-broad", "miscalibrated", "mixed")


def _worker_predict_row(item):
    pid, pe = item
    pred = predict(pe)
    row = pred.row(pid)
    return pid, row, pred.cascade, pred.posterior


def _is_near(row, ans):
    return (
        abs(float(row["theta"]) - float(ans["theta"])) <= 0.021
        and abs(float(row["eps"]) - float(ans["eps"])) <= 1.0001
        and abs(float(row["w0w1"]) - float(ans["w0w1"])) < 1e-6
    )


def _is_exact(row, ans):
    return (
        abs(float(row["theta"]) - float(ans["theta"])) < 1e-6
        and abs(float(row["eps"]) - float(ans["eps"])) < 1e-6
        and abs(float(row["w0w1"]) - float(ans["w0w1"])) < 1e-6
    )


def check_480(seed=3002, n_per_profile=30, n_workers=6):
    """Fresh-seed 480-map hard check on the 4 previously-disputed cascades."""
    targets = [
        "th1.10_xi10_eps10",
        "th1.08_w0.9_xi10_eps10",
        "th1.00_w0.7_xi10_eps10",
        "th1.00_xi10_eps9",
    ]
    idx_map = {r["name"]: r for r in theory_index()}
    grid = Grid.like("wong2020-low")
    rng = np.random.default_rng(seed)

    items = []
    meta = {}
    k = 0
    for cname in targets:
        cas = load_theory(cname)
        r = idx_map[cname]
        for prof in PROFILES_ORDER:
            for _ in range(n_per_profile):
                p = params_for(PROFILES[prof], LEVELS["hard"], rng, jitter=(0.7, 1.3))
                pe = make_pseudo(cas, p, grid=grid, rng=rng, max_nu_gap=0.151)
                pid = f"c480_{k:04d}"
                k += 1
                items.append((pid, pe))
                meta[pid] = dict(cascade=cname, profile=prof, theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"])

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(_worker_predict_row, items, chunksize=8))
    dt = time.perf_counter() - t0

    print(f"\n== Fresh-seed 480-map hard check (seed={seed}, {dt:.1f}s on {n_workers} workers) ==")
    for cname in targets:
        c_pids = [pid for pid, m in meta.items() if m["cascade"] == cname]
        by_p = {}
        tot_near = 0
        misses = []
        for pid, row, _, _ in results:
            if meta[pid]["cascade"] != cname:
                continue
            ok = _is_near(row, meta[pid])
            tot_near += int(ok)
            by_p.setdefault(meta[pid]["profile"], []).append(int(ok))
            if not ok:
                misses.append((meta[pid]["profile"], (row["theta"], row["eps"], row["w0w1"])))
        prof_str = " ".join(f"{p}={sum(by_p[p])}/{len(by_p[p])}" for p in PROFILES_ORDER)
        print(f"  {cname:22s}: {tot_near:3d}/{len(c_pids)} near  ({prof_str})")
        if misses:
            print(f"    misses: {misses[:5]}")


def _run_ml_on_items(items, ml_root=None):
    """Optionally run an external ML checkout's mlpost model on identical pickled items."""
    if ml_root is None:
        return None
    ml_root = Path(ml_root)
    ml_python = ml_root / ".venv" / "bin" / "python"
    if not ml_python.exists():
        print(f"ML python not found at {ml_python}; skipping ML comparison.")
        return None
    with tempfile.TemporaryDirectory() as td:
        in_pkl = Path(td) / "items.pkl"
        out_pkl = Path(td) / "ml_out.pkl"
        with open(in_pkl, "wb") as f:
            pickle.dump({pid: {"bias": pe["bias"], "gate": pe["gate"], "didv": pe["didv"]} for pid, pe in items.items()}, f)
        code = (
            "import pickle, time, numpy as np\n"
            "from ch_team import synth, mlpost\n"
            f"items = pickle.load(open({str(in_pkl)!r}, 'rb'))\n"
            "models = mlpost.load_models()\n"
            "cal = mlpost._cal()\n"
            "names = [r['name'] for r in synth.index()]\n"
            "pids = list(items.keys())\n"
            "t0 = time.perf_counter()\n"
            "xs, ms = zip(*(synth.encode(items[p]['didv'], items[p]['bias'], items[p]['gate']) for p in pids))\n"
            "S = dict(x=np.stack(xs), mask=np.stack(ms), k=np.zeros(len(xs), np.int64), axes=np.zeros((len(xs), 5), np.float32))\n"
            "lp = mlpost.logits_of(models, S)\n"
            "point, sigma, probs, _ = mlpost.decode(lp, cal['T'], cal['sigma_scale'])\n"
            "dt = time.perf_counter() - t0\n"
            "out = {}\n"
            "for i, pid in enumerate(pids):\n"
            "    row = dict(id=pid, theta=float(point[i,0]), eps=float(point[i,1]), w0w1=float(point[i,2]), theta_sigma=float(sigma[i,0]), eps_sigma=float(sigma[i,1]))\n"
            "    out[pid] = (row, {n: float(probs[i, j]) for j, n in enumerate(names)})\n"
            f"pickle.dump((dt, out), open({str(out_pkl)!r}, 'wb'))\n"
        )
        subprocess.run([str(ml_python), "-c", code], cwd=str(ml_root), check=True)
        with open(out_pkl, "rb") as f:
            return pickle.load(f)


def paired_1200(seed=7777, n_per_cell=100, n_workers=6, ml_root=None):
    """Fresh-seed 1,200-map paired benchmark across all 86 cascades: Baseline vs Physics vs ML."""
    print(f"\nGenerating paired 1,200-map benchmark across all 86 cascades (seed={seed}, n_per_cell={n_per_cell})...")
    items, answers = harness.make_synth_split(n_per_cell=n_per_cell, seed=seed)
    pids = list(items.keys())

    # 1. Baseline
    B = Baseline()
    t0 = time.perf_counter()
    sub_base = {}
    for pid in pids:
        pe = items[pid]
        p = B.predict(pe["didv"], pe["gate"])
        sub_base[pid] = dict(id=pid, theta=p["theta"], eps=p["eps"], w0w1=p["w0w1"])
    dt_base = time.perf_counter() - t0
    res_base = score(sub_base, answers)
    print(f"\n=== Baseline (n={len(pids)}, {dt_base:.1f}s = {1e3 * dt_base / len(pids):.1f} ms/item) ===")
    print(report(res_base))

    # 2. Fixed Physics v2
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        res_list = list(ex.map(_worker_predict_row, [(pid, items[pid]) for pid in pids], chunksize=10))
    dt_phys = time.perf_counter() - t0
    sub_phys = {}
    phys_posts = {}
    for pid, row, _, post in res_list:
        sub_phys[pid] = row
        phys_posts[pid] = post

    res_phys = score(sub_phys, answers)
    nll_phys = float(np.mean([-np.log(max(phys_posts[p][answers[p]["cascade"]], 1e-12)) for p in pids]))
    mean_ts = float(np.mean([float(sub_phys[p]["theta_sigma"]) for p in pids]))
    mean_es = float(np.mean([float(sub_phys[p]["eps_sigma"]) for p in pids]))
    print(f"\n=== Physics v2 (n={len(pids)}, {dt_phys:.1f}s on {n_workers}w = {1e3 * dt_phys / len(pids):.1f} ms/item wall) ===")
    print(report(res_phys))
    print(f"NLL={nll_phys:.4f}, mean_sigma=({mean_ts:.4f} deg, {mean_es:.3f} eps)")
    print("by profile (near-hit):")
    for g, r in harness.by(sub_phys, answers, "profile").items():
        print(f"  {g:16s} " + "  ".join(f"{l} {r[l]['near']:.3f}" for l in ("easy", "medium", "hard")))
    phys_misses = [(p, answers[p]["level"], answers[p]["profile"], answers[p]["cascade"], sub_phys[p]) for p in pids if not _is_near(sub_phys[p], answers[p])]
    print(f"physics misses ({len(phys_misses)}/{len(pids)}): {[(m[1], m[2], m[3], round(m[4]['theta'],2), round(m[4]['eps'],0), round(m[4]['w0w1'],1)) for m in phys_misses[:10]]}")

    # Paired bootstrap diff Physics - Baseline
    rng = np.random.default_rng(0)
    diffs_pb = []
    w_map = {"easy": 1.0, "medium": 2.0, "hard": 3.0}
    arr_ok_p = np.array([int(_is_near(sub_phys[p], answers[p])) for p in pids], dtype=float)
    arr_ok_b = np.array([int(_is_near(sub_base[p], answers[p])) for p in pids], dtype=float)
    arr_w = np.array([w_map[answers[p]["level"]] for p in pids], dtype=float)
    for _ in range(2000):
        idx = rng.integers(0, len(pids), size=len(pids))
        ws = arr_w[idx]
        diffs_pb.append(float((ws @ (arr_ok_p[idx] - arr_ok_b[idx])) / ws.sum()))
    print(f"paired diff (Physics v2 - Baseline): {res_phys['overall'] - res_base['overall']:+.4f} (95% CI [{np.quantile(diffs_pb, 0.025):+.4f}, {np.quantile(diffs_pb, 0.975):+.4f}])")

    # 3. Optional ML comparison on identical 1,200 items
    ml_out = _run_ml_on_items(items, ml_root=ml_root)
    if ml_out is not None:
        dt_ml, ml_dict = ml_out
        sub_ml = {p: ml_dict[p][0] for p in pids}
        ml_posts = {p: ml_dict[p][1] for p in pids}
        res_ml = score(sub_ml, answers)
        nll_ml = float(np.mean([-np.log(max(ml_posts[p][answers[p]["cascade"]], 1e-12)) for p in pids]))
        mean_ts_ml = float(np.mean([float(sub_ml[p]["theta_sigma"]) for p in pids]))
        mean_es_ml = float(np.mean([float(sub_ml[p]["eps_sigma"]) for p in pids]))
        print(f"\n=== ML pilot (identical {len(pids)} items, {dt_ml:.1f}s = {1e3 * dt_ml / len(pids):.1f} ms/item) ===")
        print(report(res_ml))
        print(f"NLL={nll_ml:.4f}, mean_sigma=({mean_ts_ml:.4f} deg, {mean_es_ml:.3f} eps)")
        print("by profile (near-hit):")
        for g, r in harness.by(sub_ml, answers, "profile").items():
            print(f"  {g:16s} " + "  ".join(f"{l} {r[l]['near']:.3f}" for l in ("easy", "medium", "hard")))
        ml_misses = [(p, answers[p]["level"], answers[p]["profile"], answers[p]["cascade"]) for p in pids if not _is_near(sub_ml[p], answers[p])]
        print(f"ML misses ({len(ml_misses)}/{len(pids)}): {ml_misses[:10]}")

        arr_ok_m = np.array([int(_is_near(sub_ml[p], answers[p])) for p in pids], dtype=float)
        diffs_pm = []
        for _ in range(2000):
            idx = rng.integers(0, len(pids), size=len(pids))
            ws = arr_w[idx]
            diffs_pm.append(float((ws @ (arr_ok_p[idx] - arr_ok_m[idx])) / ws.sum()))
        print(f"paired diff (Physics v2 - ML): {res_phys['overall'] - res_ml['overall']:+.4f} (95% CI [{np.quantile(diffs_pm, 0.025):+.4f}, {np.quantile(diffs_pm, 0.975):+.4f}])")


def test_tiebreaker(out_path="submissions/c_physics_v2.csv", n_workers=6, ml_root=None):
    pids = ch.pseudo_ids("test")
    items = [(pid, ch.load_pseudo(pid, "test")) for pid in pids]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(_worker_predict_row, items, chunksize=8))
    dt = time.perf_counter() - t0
    rows = {pid: row for pid, row, _, _ in results}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    write_submission([rows[p] for p in pids], out_path)
    print(f"\n== Test export ({len(pids)} items in {dt:.1f}s -> {out_path}) ==")

    if ml_root is None:
        print("No --ml-root passed; skipping ML CSV cross-check.")
        return
    ml_csv = Path(ml_root) / "submissions" / "c_ml_pilot.csv"
    if not ml_csv.exists():
        print(f"ML CSV not found at {ml_csv}; skipping cross-check.")
        return
    with open(ml_csv, newline="") as f:
        ml_rows = {r["id"]: r for r in csv.DictReader(f)}

    exact_agree = sum(_is_exact(rows[p], ml_rows[p]) for p in pids)
    near_agree = sum(_is_near(rows[p], ml_rows[p]) for p in pids)
    print(f"vs {ml_csv.name}: exact {exact_agree}/{len(pids)} ({exact_agree / len(pids):.3f}), near {near_agree}/{len(pids)} ({near_agree / len(pids):.3f})")
    for pid in pids:
        if not _is_exact(rows[pid], ml_rows[pid]):
            a, b = rows[pid], ml_rows[pid]
            tag = "NEAR" if _is_near(a, b) else "DISAGREE"
            print(
                f"  [{tag}] {pid}: physics=({float(a['theta']):.2f}, {float(a['eps']):.0f}, {float(a['w0w1']):.1f}) "
                f"vs ml=({float(b['theta']):.2f}, {float(b['eps']):.0f}, {float(b['w0w1']):.1f})"
            )


def real_pinned_check():
    print("\n== Real STM: free vs pinned calibration (Task 3) ==")
    for ds, pan in [("wong2020", "fig1c_low_res"), ("oh2021", "fig1c")]:
        e = ch.load_experiment(ds, pan)
        auth = e["panel_meta"].get("twist_angle_deg")
        for label, kw in [
            ("free (dv +-15%)", {}),
            ("pinned (dv +-1%, vcnp +-0.5V)", {"dv_rel_tol": 0.01, "vcnp_tol": 0.5}),
        ]:
            pred, ax = infer(e, **kw)
            probs = np.array(list(pred.posterior.values()))
            names = list(pred.posterior.keys())
            top = np.argsort(probs)[::-1][:3]
            top_str = ", ".join(f"{names[i]} {probs[i]:.3f}" for i in top)
            print(
                f"  [{ds}/{pan} | {label}] auth={auth} -> "
                f"theta={pred.theta:.2f}+-{pred.theta_sigma:.4f}, eps={pred.eps:.0f}+-{pred.eps_sigma:.3f}, w={pred.w0w1:.1f} | "
                f"ax=(vcnp={ax.v_cnp:+.2f}, dv={ax.dv_per_nu:.2f}) | top3: {top_str}"
            )


def stress26(n_workers=6, ml_root=None):
    """Worst-case 2.6x broadening corner: T_exp=6.5, V_mod=3.25, sigma_E=2.6, sigma_nu=0.065, r_cf=0.30."""
    idx_rows = theory_index()
    idx_map = {r["name"]: r for r in idx_rows}
    all_names = sorted(idx_map)
    cas_cache = {n: load_theory(n) for n in all_names}
    grid = Grid.like("wong2020-low")

    items = {}
    answers = {}
    k = 0

    def _add_batch(rng, cname_list, prof_list, tag):
        nonlocal k
        for cname in cname_list:
            for prof in prof_list:
                p = params_for(PROFILES[prof], LEVELS["hard"], rng, jitter=(0.7, 1.3))
                p.update({"T_exp": 6.5, "V_mod": 3.25, "sigma_E": 2.6, "sigma_nu": 0.065, "r_cf": 0.30})
                pe = make_pseudo(cas_cache[cname], p, grid=grid, rng=rng, max_nu_gap=0.151)
                pid = f"s26_{tag}_{k:04d}"
                k += 1
                items[pid] = {"bias": pe["bias"], "gate": pe["gate"], "didv": pe["didv"]}
                r = idx_map[cname]
                answers[pid] = {
                    "id": pid,
                    "set": tag,
                    "level": "hard",
                    "profile": prof,
                    "theta": float(r["theta"]),
                    "eps": float(r["eps"]),
                    "w0w1": float(r["w0w1"]),
                    "cascade": cname,
                }

    rng_a = np.random.default_rng(8888)
    for prof in ("warm-broad", "mixed"):
        cnames = [all_names[int(rng_a.integers(len(all_names)))] for _ in range(120)]
        _add_batch(rng_a, cnames, [prof], "rand86")

    rng_b = np.random.default_rng(8889)
    for cname in ("th1.10_xi10_eps10", "th1.08_w0.9_xi10_eps10"):
        for prof in ("warm-broad", "mixed"):
            _add_batch(rng_b, [cname] * 30, [prof], "target2")

    pids = list(items.keys())
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        res_list = list(ex.map(_worker_predict_row, [(pid, items[pid]) for pid in pids], chunksize=8))
    dt_phys = time.perf_counter() - t0
    sub_phys = {pid: row for pid, row, _, _ in res_list}
    posts_phys = {pid: post for pid, _, _, post in res_list}

    ml_out = _run_ml_on_items(items, ml_root=ml_root)
    dt_ml, ml_dict = ml_out if ml_out is not None else (0.0, {})
    sub_ml = {p: ml_dict[p][0] for p in pids} if ml_dict else {}
    posts_ml = {p: ml_dict[p][1] for p in pids} if ml_dict else {}

    print(f"\n== Extreme 2.6x broadening stress test (n={len(pids)}: 240 random-86 + 120 targeted) ==")
    for label, sub, posts, dt in [("Physics v2", sub_phys, posts_phys, dt_phys), ("ML pilot", sub_ml, posts_ml, dt_ml)]:
        if not sub:
            continue
        for set_name in ("rand86", "target2", "ALL"):
            sub_pids = [p for p in pids if set_name == "ALL" or answers[p]["set"] == set_name]
            sub_ans = {p: answers[p] for p in sub_pids}
            sub_rows = {p: sub[p] for p in sub_pids}
            r = score(sub_rows, sub_ans)["hard"]
            nll = float(np.mean([-np.log(max(posts[p][answers[p]["cascade"]], 1e-12)) for p in sub_pids]))
            misses = [
                (
                    p,
                    answers[p]["profile"],
                    answers[p]["cascade"],
                    (round(float(sub[p]["theta"]), 2), round(float(sub[p]["eps"]), 0), round(float(sub[p]["w0w1"]), 1)),
                    round(max(posts[p].values()), 3),
                    round(posts[p][answers[p]["cascade"]], 4),
                )
                for p in sub_pids
                if not _is_near(sub[p], answers[p])
            ]
            print(
                f"  [{label:10s} | {set_name:7s} n={len(sub_pids):3d}] "
                f"near={r['near']:.3f} exact={r['exact']:.3f} cov2s={r['coverage_2sigma']:.3f} NLL={nll:.4f} misses={len(misses)}"
            )
            if misses and set_name == "ALL":
                maxps = [m[4] for m in misses]
                ptrues = [m[5] for m in misses]
                print(f"    miss max_p med={np.median(maxps):.3f}, p(true) med={np.median(ptrues):.4f}: {misses[:12]}")


def check_3001(n_workers=6):
    """Reproduce the exact seed=[3001, ci, pi, j] 480-map audit without touching ML repo."""
    names = ["th1.10_xi10_eps10", "th1.00_w0.7_xi10_eps10", "th1.08_w0.9_xi10_eps10", "th1.00_xi10_eps9"]
    idx_map = {r["name"]: r for r in theory_index()}
    grid = Grid.like("wong2020-low")
    cas_cache = {n: load_theory(n) for n in names}

    items = []
    meta = {}
    k = 0
    for ci, n in enumerate(names):
        r = idx_map[n]
        for pi, prof in enumerate(PROFILES):
            for j in range(30):
                rng = np.random.default_rng([3001, ci, pi, j])
                p = params_for(PROFILES[prof], LEVELS["hard"], rng, jitter=(0.7, 1.3))
                pe = make_pseudo(cas_cache[n], p, grid=grid, rng=rng, max_nu_gap=0.151)
                pid = f"c3001_{k:04d}"
                k += 1
                items.append((pid, {"bias": pe["bias"], "gate": pe["gate"], "didv": pe["didv"]}))
                meta[pid] = dict(cascade=n, profile=prof, theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"])

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(_worker_predict_row, items, chunksize=8))
    dt = time.perf_counter() - t0

    print(f"\n== seed=3001 480-map check (Physics v2, {dt:.1f}s on {n_workers} workers) ==")
    for n in names:
        c_pids = [pid for pid, m in meta.items() if m["cascade"] == n]
        by_p = {}
        tot_near, tot_exact = 0, 0
        misses = []
        for pid, row, _, _ in results:
            if meta[pid]["cascade"] != n:
                continue
            ok_n = _is_near(row, meta[pid])
            ok_e = _is_exact(row, meta[pid])
            tot_near += int(ok_n)
            tot_exact += int(ok_e)
            by_p.setdefault(meta[pid]["profile"], []).append(int(ok_n))
            if not ok_n:
                misses.append((meta[pid]["profile"], (row["theta"], row["eps"], row["w0w1"])))
        prof_str = " ".join(f"{p}={sum(by_p[p])}/{len(by_p[p])}" for p in PROFILES_ORDER)
        print(f"  {n:22s}: {tot_near:3d}/{len(c_pids)} near, {tot_exact:3d}/{len(c_pids)} exact  ({prof_str})")
        if misses:
            print(f"    misses: {misses[:5]}")


def main():
    os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ch.io.data_dir()))
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="*", default=["check480", "paired1200", "test", "real"])
    ap.add_argument("--ml-root", default=None, help="optional path to ML worktree for paired comparison")
    args = ap.parse_args()
    todo = args.steps
    if "check480" in todo:
        check_480()
    if "check3001" in todo:
        check_3001()
    if "stress26" in todo:
        stress26(ml_root=args.ml_root)
    if "paired1200" in todo:
        paired_1200(ml_root=args.ml_root)
    if "test" in todo:
        test_tiebreaker(ml_root=args.ml_root)
    if "real" in todo:
        real_pinned_check()


if __name__ == "__main__":
    main()
