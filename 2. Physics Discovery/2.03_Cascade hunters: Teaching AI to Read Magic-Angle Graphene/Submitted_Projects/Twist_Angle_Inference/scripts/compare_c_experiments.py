"""Compare physics matcher (c/inference) vs ML pilot (c/ml-posterior) & real STM datasets.

Usage:
    ./.venv/bin/python scripts/compare_c_experiments.py [test] [ablation] [real]
"""
from concurrent.futures import ProcessPoolExecutor
import csv
import os
import sys
import time
from pathlib import Path
import numpy as np

import cascade_hunters as ch
from cascade_hunters.score import score
from ch_team import harness
from ch_team.inference import infer, predict, write_submission

PROFILES = ("noisy-tip", "warm-broad", "miscalibrated", "mixed")
LEVELS = ("easy", "medium", "hard")
ML_CSV = Path(__file__).resolve().parents[2] / "cascade-hunters-ml" / "submissions" / "c_ml_pilot.csv"


def _worker_predict_row(item):
    pid, pe = item
    return pid, predict(pe).row(pid)


def _worker_crop_predict(args):
    pid, pe, lo, hi = args
    g = pe["gate"]
    d = pe["didv"]
    end = len(g) - hi
    cropped = dict(pe, gate=g[lo:end], didv=d[:, lo:end])
    return pid, predict(cropped).row(pid)


def run_test_comparison(out_path="submissions/c_physics_v1.csv", n_workers=6):
    pids = ch.pseudo_ids("test")
    items = [(pid, ch.load_pseudo(pid, "test")) for pid in pids]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        rows = dict(ex.map(_worker_predict_row, items, chunksize=8))
    dt = time.perf_counter() - t0

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    write_submission([rows[pid] for pid in pids], out_path)
    pts = np.array([[rows[p]["theta"], rows[p]["eps"], rows[p]["w0w1"]] for p in pids])
    print(f"\n== test export ({len(pids)} items in {dt:.1f}s on {n_workers} workers) ==")
    print(f"wrote {out_path}; distinct grid points: {len(np.unique(pts, axis=0))}")

    if not ML_CSV.exists():
        print(f"ML CSV not found at {ML_CSV}; skipping cross-check.")
        return

    with open(ML_CSV, newline="") as f:
        ml_rows = {r["id"]: r for r in csv.DictReader(f)}

    exact_agree = 0
    near_agree = 0
    diffs = []
    for pid in pids:
        a = rows[pid]
        b = ml_rows[pid]
        dt_ab = abs(float(a["theta"]) - float(b["theta"]))
        de_ab = abs(float(a["eps"]) - float(b["eps"]))
        same_w = abs(float(a["w0w1"]) - float(b["w0w1"])) < 1e-6
        ex = dt_ab < 1e-6 and de_ab < 1e-6 and same_w
        nr = dt_ab <= 0.021 and de_ab <= 1.0001 and same_w
        exact_agree += int(ex)
        near_agree += int(nr)
        if not ex:
            diffs.append((pid, nr, a, b))

    print(
        f"vs {ML_CSV.name}: exact agreement {exact_agree}/{len(pids)} ({exact_agree / len(pids):.3f}), "
        f"near agreement {near_agree}/{len(pids)} ({near_agree / len(pids):.3f})"
    )
    for pid, nr, a, b in diffs[:25]:
        tag = "NEAR" if nr else "DISAGREE"
        print(
            f"  [{tag}] {pid}: physics=({float(a['theta']):.2f}, {float(a['eps']):.0f}, {float(a['w0w1']):.1f}) "
            f"vs ml=({float(b['theta']):.2f}, {float(b['eps']):.0f}, {float(b['w0w1']):.1f})"
        )
    if len(diffs) > 25:
        print(f"  ... and {len(diffs) - 25} more non-exact differences")


def run_ablation(n_per_cell=30, seed=20261215, n_workers=6):
    items, answers = harness.make_synth_split(n_per_cell=n_per_cell, seed=seed)
    pids = list(items.keys())
    print(f"\n== clip-shortcut ablation (n={len(pids)} held-out, seed={seed}, {n_workers} workers) ==")
    print("crop       near e/m/h            score  exact | hard near: " + " / ".join(PROFILES))

    for name, lo, hi in [("none", 0, 0), ("2+2", 2, 2), ("4+4", 4, 4), ("left 8", 8, 0), ("right 8", 0, 8)]:
        tasks = [(pid, items[pid], lo, hi) for pid in pids]
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            sub = dict(ex.map(_worker_crop_predict, tasks, chunksize=8))

        res = score(sub, answers)
        by_p = harness.by(sub, answers, "profile")
        hard_p = [by_p[p]["hard"]["near"] for p in PROFILES]
        exact_all = float(
            np.mean([
                abs(float(sub[pid]["theta"]) - answers[pid]["theta"]) < 1e-6
                and abs(float(sub[pid]["eps"]) - answers[pid]["eps"]) < 1e-6
                and abs(float(sub[pid]["w0w1"]) - answers[pid]["w0w1"]) < 1e-6
                for pid in pids
            ])
        )
        print(
            f"{name:8s}  {res['easy']['near']:.3f}/{res['medium']['near']:.3f}/{res['hard']['near']:.3f}"
            f"  {res['overall']:.3f}  {exact_all:.3f} | " + " / ".join(f"{h:.2f}" for h in hard_p)
        )


def run_real():
    print("\n== real STM datasets (blind fits; twist_angle_deg checked after) ==")
    panels = [
        ("wong2020", "fig1c_low_res"),
        ("wong2020", "fig1c_high_res"),
        ("oh2021", "fig1c"),
        ("choi2021natphys", "fig4a"),
        ("zhang2026", "fig1b"),
    ]
    for ds, pan in panels:
        e = ch.load_experiment(ds, pan)
        pm = e["panel_meta"]
        cal = pm.get("gate_to_filling") or {}
        pred, ax = infer(e)
        probs = np.array(list(pred.posterior.values()), dtype=float)
        names = list(pred.posterior.keys())
        top = np.argsort(probs)[::-1][:5]
        ent = float(-np.sum(probs * np.log(probs + 1e-12)))

        author_theta = pm.get("twist_angle_deg")
        theta_diff_str = ""
        if author_theta is not None:
            dt = abs(pred.theta - float(author_theta))
            inside = "inside" if dt <= 2 * pred.theta_sigma + 1e-9 else "OUTSIDE"
            theta_diff_str = f" | authors={author_theta} deg, |dtheta|={dt:.3f} ({inside} 2sigma)"

        print(f"\n[{ds}/{pan}] shape={e['didv'].shape}{theta_diff_str}")
        print(
            f"  pred: theta={pred.theta:.2f}+-{pred.theta_sigma:.4f}, eps={pred.eps:.0f}+-{pred.eps_sigma:.3f}, "
            f"w0w1={pred.w0w1:.1f} | max_p={probs.max():.3f}, entropy={ent:.2f} nats"
        )
        print("  top-5: " + ", ".join(f"{names[i]} {probs[i]:.3f}" for i in top))
        print(
            f"  AxisFit: v_cnp={ax.v_cnp:+.3f}V (nom {cal.get('V_g_cnp', cal.get('V_g_cnp_at_Vb0', 0.0))}), "
            f"dv={ax.dv_per_nu:.3f}V/nu (nom {cal.get('V_per_nu', 9.5)}), "
            f"c_nl={ax.c_nl:+.4f}, de0={ax.de0:+.3f}meV, gamma={ax.gamma_tip:+.3f}meV/nu"
        )


def main():
    # Ensure HF dataset path is cached cleanly before spawning workers
    os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ch.io.data_dir()))
    todo = sys.argv[1:] or ["test", "ablation", "real"]
    if "test" in todo:
        run_test_comparison()
    if "ablation" in todo:
        run_ablation()
    if "real" in todo:
        run_real()


if __name__ == "__main__":
    main()
