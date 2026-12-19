"""Three specimen-held-out folds: fixed plans, sequential stop rule, random controls.

Run from anywhere:  python evaluate.py
Writes results/ (CSV, JSON, figures) next to this file.

Per held-out region, every view set is measured once from images only (each set uses
only its own views, so a policy replaying this table sees exactly what Replay would
give it). The headline policy is also run end-to-end through the starter's Replay
and must match the table. Labels of the held-out specimen are read only after all
measurements, to score them.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from know_when_to_stop import (
    START, STARTER, VIEWS, Measurer, PixelBank, calibrate, canon, cost_of,
    run_policy, view_features, view_sets,
)
from reliable_sem.benchmark import summarize
from reliable_sem.core import Dataset, iou

OUT = Path(__file__).resolve().parent / "results"
TOLERANCE = 5.0
SWEEP = [1.0, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0]
SEEDS = range(20)


def label_set(vs):
    return "+".join(vs)


def simulate(table, order, tol, max_extra=3, force=False):
    """Sequential stop rule replayed from the per-view-set table of one region."""
    current, plan = (START,), order[:max_extra]
    while True:
        row = table[current]
        if row["bound_pp"] <= tol:
            return row, True
        nxt = next((v for v in plan if v not in current), None)
        if nxt is None:
            return row, force
        current = canon((*current, nxt))


def main(data=None, out=None):
    global OUT
    t0 = time.time()
    ds = Dataset(data or STARTER / "data" / "processed")
    OUT = Path(out) if out else OUT
    assert data or not ds.synthetic
    print("Building pixel bank ...", flush=True)
    bank = PixelBank(ds, ds.regions)
    tables, rows, crossfit, folds_info, replay_rows = {}, [], [], [], []
    for held, train, test in ds.folds():
        train_rois = [r["roi"] for r in train]
        assert held not in {r["specimen"] for r in train}
        print(f"[{time.time()-t0:5.0f}s] fold {held}: fit", flush=True)
        measurer = Measurer().fit(train_rois, bank)
        print(f"[{time.time()-t0:5.0f}s] fold {held}: calibrate", flush=True)
        cal = calibrate(train, bank, ds)
        training_mean = float(np.mean([ds.label(r).mean() for r in train_rois]))
        folds_info.append(dict(held_out=held, q=cal.q, order=cal.order,
                               training_mean=training_mean))
        for x in cal.rows:
            crossfit.append({**x, "outer_fold": held, "views": label_set(x["views"]),
                             "bound_pp": 100 * cal.q * x["signal"]})
        print(f"[{time.time()-t0:5.0f}s] fold {held}: q={cal.q:.2f} order={cal.order}",
              flush=True)
        # Image-only measurements for every view set of every held-out region.
        for r in test:
            feats = {v: view_features(ds.image(r["roi"], v)) for v in VIEWS}
            t = {}
            for vs in view_sets():
                m = measurer.measure({v: feats[v] for v in vs})
                t[vs] = dict(views=vs, fraction=m.fraction, mask=m.mask,
                             bound_pp=100 * cal.q * m.signal(), band=m.band, ens=m.ens,
                             spread=m.spread,
                             cost=sum(cost_of(r, v) for v in vs))
            # End-to-end check through the label-free Replay (headline policy).
            dec, replay = run_policy(r, ds.image, measurer, cal, TOLERANCE)
            sim, acc = simulate(t, cal.order, TOLERANCE)
            assert np.isclose(dec.fraction, sim["fraction"]) and dec.accepted == acc
            assert np.isclose(replay.cost, sim["cost"])
            truth = ds.label(r["roi"])  # evaluator only, after all measurements
            ref = float(truth.mean())
            (OUT / "masks").mkdir(parents=True, exist_ok=True)
            for vs in {(START,), sim["views"], tuple(VIEWS)}:
                np.save(OUT / "masks" / f"{r['roi']}__{label_set(vs)}.npy",
                        np.packbits(t[vs]["mask"]))
            for row in t.values():
                row["iou"] = iou(row.pop("mask"), truth)
                row["error_pp"] = 100 * abs(row["fraction"] - ref)
                row["ref"] = ref
            replay_rows.append(dict(roi=r["roi"], specimen=held, trace=dec.trace,
                                    accepted=dec.accepted, requested=dec.requested,
                                    error_pp=100 * abs(dec.fraction - ref),
                                    bound_pp=dec.bound_pp))
            tables[r["roi"]] = dict(region=r, held=held, table=t, cal=cal,
                                    training_mean=training_mean, ref=ref)
        print(f"[{time.time()-t0:5.0f}s] fold {held}: done", flush=True)

    def add(policy, roi, row, accepted, fraction=None, iou_=None, extra=None):
        info = tables[roi]
        f = row["fraction"] if fraction is None else fraction
        rows.append(dict(policy=policy, specimen=info["held"], roi=roi,
                         prediction_fraction=f, reference_fraction=info["ref"],
                         error_pp=100 * abs(f - info["ref"]),
                         iou=row["iou"] if iou_ is None else iou_,
                         accepted=bool(accepted), cost_proxy=row["cost"],
                         requested=label_set(row["views"]), bound_pp=row["bound_pp"],
                         **(extra or {})))

    for roi, info in tables.items():
        t, order = info["table"], info["cal"].order
        base = t[(START,)]
        add("training_mean", roi, base, True, fraction=info["training_mean"],
            iou_=None)
        rows[-1]["iou"] = None
        for vs in view_sets():
            add(f"fixed:{label_set(vs)}", roi, t[vs], True)
        for tol in SWEEP:
            row, acc = simulate(t, order, tol)
            add(f"stop_abstain@{tol:g}", roi, row, acc)
            row, acc = simulate(t, order, tol, force=True)
            add(f"stop_forced@{tol:g}", roi, row, True)
        for k in (1, 2):
            row, acc = simulate(t, order, TOLERANCE, max_extra=k, force=True)
            add(f"stop_forced@5_max{k}", roi, row, True)
            row, acc = simulate(t, order, TOLERANCE, max_extra=k)
            add(f"stop_abstain@5_max{k}", roi, row, acc)

    # Random control: permute the headline policy's acquisition plans across the
    # held-out regions of each fold (same plans, same total views; costs differ only
    # through 0.3 vs 0.5 us low dwell). Tests whether *which* regions get more views
    # matters. The random arm accepts everything (forced).
    random_rows = []
    by_fold = {}
    for roi, info in tables.items():
        by_fold.setdefault(info["held"], []).append(roi)
    head = {r["roi"]: r for r in rows if r["policy"] == "stop_forced@5"}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for held, rois in by_fold.items():
            plans = [tuple(head[r]["requested"].split("+")) for r in rois]
            perm = rng.permutation(len(rois))
            for roi, j in zip(rois, perm):
                vs = canon(plans[j])
                row = tables[roi]["table"][vs]
                info = tables[roi]
                random_rows.append(dict(
                    policy=f"random_plan_seed{seed}", specimen=held, roi=roi,
                    prediction_fraction=row["fraction"], reference_fraction=info["ref"],
                    error_pp=row["error_pp"], iou=row["iou"], accepted=True,
                    cost_proxy=row["cost"], requested=label_set(vs),
                    bound_pp=row["bound_pp"]))

    summary = summarize(rows, TOLERANCE)
    rand_summary = summarize(random_rows, TOLERANCE)
    rand_mae = [v["mae_pp"] for v in rand_summary.values()]
    rand_cost = [v["cost_proxy"] for v in rand_summary.values()]
    summary["random_plan_20_seeds"] = dict(
        mae_pp_mean=float(np.mean(rand_mae)), mae_pp_min=float(np.min(rand_mae)),
        mae_pp_max=float(np.max(rand_mae)), cost_proxy_mean=float(np.mean(rand_cost)),
        coverage=1.0)

    # Calibration of the bound on held-out regions: fraction of measurements whose
    # true error is within the bound, over every view set.
    allt = [row for info in tables.values() for row in info["table"].values()]
    within = float(np.mean([r["error_pp"] <= r["bound_pp"] for r in allt]))
    from scipy.stats import spearmanr
    rho = spearmanr([r["bound_pp"] for r in allt], [r["error_pp"] for r in allt])
    diagnostics = dict(
        heldout_measurements=len(allt), bound_coverage=within,
        spearman_bound_vs_error=float(rho.statistic), spearman_p=float(rho.pvalue),
        nominal_level=0.8, folds=folds_info)

    OUT.mkdir(exist_ok=True)
    with (OUT / "roi_results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (OUT / "random_plan_rows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(random_rows[0]))
        w.writeheader()
        w.writerows(random_rows)
    flat = []
    for roi, info in tables.items():
        for vs, row in info["table"].items():
            flat.append(dict(roi=roi, specimen=info["held"], views=label_set(vs),
                             **{k: row[k] for k in ("fraction", "ref", "error_pp",
                                                    "bound_pp", "band", "ens",
                                                    "spread", "iou", "cost")}))
    with (OUT / "heldout_viewset_table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    with (OUT / "crossfit_training.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(crossfit[0]))
        w.writeheader()
        w.writerows(crossfit)
    (OUT / "summary.json").write_text(json.dumps(
        dict(tolerance_pp=TOLERANCE, policies=summary, diagnostics=diagnostics,
             replay_traces=replay_rows,
             cost_units="dwell_microseconds_times_registered_crop_pixels; not time or dose"),
        indent=2, default=lambda o: list(o) if isinstance(o, tuple) else str(o)) + "\n")
    print(f"[{time.time()-t0:5.0f}s] wrote {OUT}")
    for name in ["training_mean", "fixed:bse_low", "fixed:bse_low+bse_high",
                 "fixed:bse_low+se_low", "fixed:bse_low+bse_high+se_low+se_high",
                 "stop_forced@5", "stop_abstain@5"]:
        s = summary[name]
        print(f"{name:42s} MAE={s['mae_pp']}  cov={s['coverage']:.2f}  "
              f"wrong/all={s['wrong_stop_fraction_of_all']:.2f}  cost={s['cost_proxy']:.3g}")
    print("random plans (20 seeds):", summary["random_plan_20_seeds"])
    print("bound diagnostics:", {k: v for k, v in diagnostics.items() if k != "folds"})


if __name__ == "__main__":
    main()
