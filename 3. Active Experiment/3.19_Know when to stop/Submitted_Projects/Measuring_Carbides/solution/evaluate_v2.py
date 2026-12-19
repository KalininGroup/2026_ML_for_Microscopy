"""Evaluate v2 (U-Net + shift-aware bound) on the three specimen-held-out folds.

Same protocol and outputs as evaluate.py (v1), written to results_v2/. IoU is computed
at half resolution (prediction and 2x2-pooled reference).
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import v2_unet as V2
from evaluate import SEEDS, SWEEP, TOLERANCE, label_set, simulate
from know_when_to_stop import START, STARTER, VIEWS, canon, cost_of, view_sets
from reliable_sem.benchmark import summarize
from reliable_sem.core import Dataset, iou

OUT = Path(__file__).resolve().parent / "results_v2"


def log(msg, t0=[time.time()]):
    print(f"[{time.time()-t0[0]:6.0f}s] {msg}", flush=True)


def main(iters=None):
    if iters:
        V2.ITERS = iters
    OUT.mkdir(exist_ok=True)
    (OUT / "masks").mkdir(exist_ok=True)
    ds = Dataset(STARTER / "data" / "processed")
    Vh = {r["roi"]: {v: V2.prep_view(ds.image(r["roi"], v)) for v in VIEWS}
          for r in ds.regions}
    tables, crossfit, folds_info, replay_rows = {}, [], [], []
    for held, train, test in ds.folds():
        log(f"fold {held}")
        L = {r["roi"]: V2.prep_label(ds.label(r["roi"])) for r in train}  # train only
        cal = V2.calibrate(train, Vh, L, log)
        log(f"  b={np.round(cal.b, 3).tolist()} q={cal.q:.2f} order={cal.order}")
        log("  final model on all training regions")
        model = V2.train_unet([(Vh[r["roi"]], L[r["roi"]], slice(None)) for r in train],
                              seed=0, log=log)
        nref = V2.NoveltyRef(model, V2.all_sets_inputs([Vh[r["roi"]] for r in train]))
        training_mean = float(np.mean([L[r["roi"]].mean() for r in train]))
        folds_info.append(dict(held_out=held, b=cal.b.tolist(), q=cal.q,
                               order=cal.order, training_mean=training_mean))
        for x in cal.rows:
            crossfit.append({**x, "outer_fold": held, "views": label_set(x["views"]),
                             "bound_pp": 100 * cal.q * V2.raw(
                                 cal.b, x["nov"], x["tta"] + x["band"] + x["spread"])})
        for r in test:
            sm = V2.SetMeasurer(model, nref, Vh[r["roi"]])
            t, masks = {}, {}
            for vs in view_sets():
                m = sm(vs)
                masks[vs] = m.mask
                t[vs] = dict(views=vs, fraction=m.fraction, bound_pp=cal.bound_pp(m),
                             nov=m.nov, tta=m.tta, band=m.band, spread=m.spread,
                             cost=sum(cost_of(r, v) for v in vs))
            m, bound, acc, replay, trace = V2.run_policy(r, ds.image, model, nref, cal,
                                                         TOLERANCE)
            sim, sacc = simulate(t, cal.order, TOLERANCE)
            assert np.isclose(m.fraction, sim["fraction"]) and acc == sacc, (r["roi"],)
            assert np.isclose(replay.cost, sim["cost"])
            truth = V2.prep_label(ds.label(r["roi"]))  # evaluator only, after decisions
            ref = float(ds.label(r["roi"]).mean())
            for vs in {(START,), sim["views"], tuple(VIEWS)}:
                np.save(OUT / "masks" / f"{r['roi']}__{label_set(vs)}.npy",
                        np.packbits(masks[vs]))
            for vs, row in t.items():
                row["iou"] = iou(masks[vs], truth)
                row["error_pp"] = 100 * abs(row["fraction"] - ref)
                row["ref"] = ref
            replay_rows.append(dict(roi=r["roi"], specimen=held, trace=trace,
                                    accepted=acc, requested=list(replay.requested),
                                    error_pp=100 * abs(m.fraction - ref), bound_pp=bound))
            tables[r["roi"]] = dict(held=held, table=t, cal=cal,
                                    training_mean=training_mean, ref=ref)
            log(f"  {r['roi']}: BL err {t[(START,)]['error_pp']:.1f} pp "
                f"bound {t[(START,)]['bound_pp']:.1f} nov {t[(START,)]['nov']:.2f} | "
                f"policy {'+'.join(replay.requested)} acc={acc}")
        del model
        torch.mps.empty_cache() if torch.backends.mps.is_available() else None

    rows = []

    def add(policy, roi, row, accepted, fraction=None):
        info = tables[roi]
        f = row["fraction"] if fraction is None else fraction
        rows.append(dict(policy=policy, specimen=info["held"], roi=roi,
                         prediction_fraction=f, reference_fraction=info["ref"],
                         error_pp=100 * abs(f - info["ref"]),
                         iou=None if fraction is not None else row["iou"],
                         accepted=bool(accepted), cost_proxy=row["cost"],
                         requested=label_set(row["views"]), bound_pp=row["bound_pp"],
                         nov=row["nov"]))

    for roi, info in tables.items():
        t, order = info["table"], info["cal"].order
        add("training_mean", roi, t[(START,)], True, fraction=info["training_mean"])
        for vs in view_sets():
            add(f"fixed:{label_set(vs)}", roi, t[vs], True)
        for tol in SWEEP:
            row, acc = simulate(t, order, tol)
            add(f"stop_abstain@{tol:g}", roi, row, acc)
            row, _ = simulate(t, order, tol, force=True)
            add(f"stop_forced@{tol:g}", roi, row, True)

    by_fold = {}
    for roi, info in tables.items():
        by_fold.setdefault(info["held"], []).append(roi)
    head = {r["roi"]: r for r in rows if r["policy"] == "stop_forced@5"}
    random_rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for held, rois in by_fold.items():
            plans = [tuple(head[r]["requested"].split("+")) for r in rois]
            for roi, j in zip(rois, rng.permutation(len(rois))):
                row = tables[roi]["table"][canon(plans[j])]
                random_rows.append(dict(
                    policy=f"random_plan_seed{seed}", specimen=held, roi=roi,
                    prediction_fraction=row["fraction"],
                    reference_fraction=tables[roi]["ref"], error_pp=row["error_pp"],
                    iou=row["iou"], accepted=True, cost_proxy=row["cost"],
                    requested=label_set(canon(plans[j])), bound_pp=row["bound_pp"],
                    nov=row["nov"]))

    summary = summarize(rows, TOLERANCE)
    rs = summarize(random_rows, TOLERANCE)
    summary["random_plan_20_seeds"] = dict(
        mae_pp_mean=float(np.mean([v["mae_pp"] for v in rs.values()])),
        mae_pp_min=float(np.min([v["mae_pp"] for v in rs.values()])),
        mae_pp_max=float(np.max([v["mae_pp"] for v in rs.values()])),
        cost_proxy_mean=float(np.mean([v["cost_proxy"] for v in rs.values()])))
    allt = [row for info in tables.values() for row in info["table"].values()]
    from scipy.stats import spearmanr
    rho = spearmanr([r["bound_pp"] for r in allt], [r["error_pp"] for r in allt])
    rho_n = spearmanr([r["nov"] for r in allt], [r["error_pp"] for r in allt])
    diagnostics = dict(
        heldout_measurements=len(allt),
        bound_coverage=float(np.mean([r["error_pp"] <= r["bound_pp"] for r in allt])),
        spearman_bound_vs_error=float(rho.statistic), spearman_p=float(rho.pvalue),
        spearman_novelty_vs_error=float(rho_n.statistic), nominal_level=0.8,
        folds=folds_info, iters=V2.ITERS)

    def write(name, data):
        with (OUT / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)

    write("roi_results.csv", rows)
    write("random_plan_rows.csv", random_rows)
    write("crossfit_training.csv", crossfit)
    write("heldout_viewset_table.csv", [
        dict(roi=roi, specimen=info["held"], views=label_set(vs),
             **{k: row[k] for k in ("fraction", "ref", "error_pp", "bound_pp", "nov",
                                    "tta", "band", "spread", "iou", "cost")})
        for roi, info in tables.items() for vs, row in info["table"].items()])
    (OUT / "summary.json").write_text(json.dumps(
        dict(tolerance_pp=TOLERANCE, policies=summary, diagnostics=diagnostics,
             replay_traces=replay_rows,
             cost_units="dwell_microseconds_times_registered_crop_pixels; not time or dose"),
        indent=2, default=str) + "\n")
    log(f"wrote {OUT}")
    for name in ["training_mean", "fixed:bse_low", "fixed:bse_low+bse_high",
                 "fixed:bse_low+se_low", "fixed:bse_low+bse_high+se_low+se_high",
                 "stop_forced@5", "stop_abstain@5", "stop_abstain@10"]:
        s = summary[name]
        print(f"{name:42s} MAE={s['mae_pp']}  cov={s['coverage']:.2f}  "
              f"wrong/all={s['wrong_stop_fraction_of_all']:.2f}  cost={s['cost_proxy']:.3g}")
    print("random plans:", summary["random_plan_20_seeds"])
    print("diagnostics:", {k: v for k, v in diagnostics.items() if k != "folds"})


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
