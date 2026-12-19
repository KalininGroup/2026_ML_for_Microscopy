"""The single LOCKED batch (decision D-012). Protocol: docs/FINAL_EVAL_PROTOCOL.md.

  --dry-run  LABEL-FREE. Takes the *preview* record and SIMULATED choices on the LOCKED
             candidate sets and runs the same tables, to show what 30 decisions per trace can
             establish. Scenarios: every trace chooses exactly like its own stored
             prediction model (best case); uniformly at random; and two in which a
             confirmatory statement is false by construction (false-confirmation rates).
             Writes reports/locked_eval_dryrun.json.

  default    THE REAL EVALUATION, to be run once, after the final freeze. In this order:
               1 refuse if a result or an attempt marker exists;
               2 verify the sealed record strictly (code, configuration, protocol, data);
               3 make the guard checks the label loader will make, for every trace; check the
                 stored predictions: exact key sets, shapes, finite values; recompute
                 every one from the candidate patches and require agreement to 1e-9;
               4 run the whole scoring and serialisation path on SYNTHETIC labels;
               5 write reports/locked_eval_attempt.json (exclusive; marks the one attempt);
               6 read the LOCKED labels of the ten traces through dmf.dataset.load_choices (logged);
               7 write reports/locked_eval_per_step.json and reports/locked_eval.json (write-once).
             Steps 1-4 read no label. If anything fails after step 5 the script cannot be run
             again: a second attempt needs the project lead's explicit authorisation and the
             manual removal of the marker, both recorded in the decision log. Nothing is fitted.
"""
import argparse
import hashlib
import json
import sys

import numpy as np

from dmf import dataset, experiment, final, io, protocol

from freeze_final import PREVIEW

RESULT = "reports/locked_eval.json"
PER_STEP = "reports/locked_eval_per_step.json"
ATTEMPT = "reports/locked_eval_attempt.json"
DRYRUN = "reports/locked_eval_dryrun.json"
ONE_SIDED = 0.05 / 4 / 2      # one tail of a 98.75 % interval: the level the exact rank test is compared with in the dry run
LOCKED = dataset.LOCKED_STEPS
TOLERANCE = 1e-9


def stored_predictions(record: dict) -> dict:
    return {s: {k: np.array(v, dtype=float) for k, v in d.items()} for s, d in record["locked_predictions"].items()}


def recompute_and_compare(record: dict, designs=final.designs) -> float:
    """Check the stored predictions, then return their largest difference from recomputed ones. Label-free."""
    final.check_predictions(record, record["locked_predictions"], len(LOCKED))       # keys, shapes, finite values
    predictors, worst = final.all_predictors(record), 0.0
    for s, stored in stored_predictions(record).items():
        design = designs(s, record["feature_names"], LOCKED)
        for k, v in stored.items():
            fresh = final.predict(predictors[k], design, record["feature_names"])
            if fresh.shape != v.shape or not np.isfinite(fresh).all():
                raise ValueError(f"recomputed prediction {k} on collection {s} is malformed")
            worst = max(worst, float(np.abs(fresh - v).max()))
    return worst


def score(record: dict, labels: dict, n_boot: int, run: dict, worst: float) -> tuple[str, str]:
    """Both result files as text: (per-step, summary). The same code serves the rehearsal and the real run."""
    cfg, pred = record["config"], stored_predictions(record)
    detail = {"evaluation": "steps 70-99 of every trace: selected index and each predictor's ordering, step by step",
              "contains": "the labels of the LOCKED steps; derived from the organisers' data, not for public redistribution "
                          "without their agreement",
              "final_freeze_record_sha256": record["record_sha256"], "traces": final.per_step(record, pred, labels, LOCKED)}
    detail_text = json.dumps(detail, indent=1)
    res = final.tables(record, pred, labels, n_boot, cfg["seed"])
    payload = {"evaluation": "steps 70-99 of every trace; stored predictions scored once; nothing fitted",
               "final_freeze_record_sha256": record["record_sha256"], "freeze_commit": record["run"]["git_commit"],
               "reviewed_preview_sha256": record.get("reviewed_preview_sha256"), "authorisation": record["authorisation"],
               "max_prediction_difference": worst, "prediction_check": record["prediction_check"],
               "per_step_file": {"path": PER_STEP, "sha256": hashlib.sha256(detail_text.encode()).hexdigest()},
               "run": run, **res}
    return detail_text, experiment.result_text(payload, cfg, "LOCKED (steps 70-99), all traces")


def dry_run(root, n_sim: int, n_boot: int) -> None:
    record = json.loads((root / PREVIEW).read_text())
    cfg, pred = record["config"], stored_predictions(record)
    spec = record["analysis"]
    print(f"stored vs recomputed predictions: max difference {recompute_and_compare(record):.2e}")
    rng = np.random.default_rng([cfg["seed"], 71])
    traces = list(spec["rows"])
    own = dict(record["roles"]["prediction_primary"])
    scenarios = {     # which stored predictor generates each trace's simulated choices (None = uniformly random)
        "each trace chooses exactly like its own stored prediction model": own,
        "every trace chooses uniformly at random": {t: None for t in traces},
        "gpt0 and gpt1 both choose like the shared raw model": {**own, "gpt0": "shared/raw", "gpt1": "shared/raw"},
        "gpt0 chooses like its raw model without ridge_dark, gpt2 like its display model without the edges family":
            {**own, "gpt0": "gpt0/raw-without-ridge_dark", "gpt2": "gpt2/display-without-edges"},
    }
    truth = {label: {t: np.zeros((len(LOCKED), io.N_CAND)) if k is None else pred[dataset.SET_OF_TRACE[t]][k]
                     for t, k in keys.items()} for label, keys in scenarios.items()}
    out = {}
    for label, logp in truth.items():
        hits = {t: [] for t in traces}
        primary = {t: 0 for t in spec["primary_endpoints"]}
        readings = {c["id"]: {} for c in spec["contrasts"] if c["status"] == "confirmatory"}
        means = {c["id"]: [] for c in spec["contrasts"]}
        exact = {c["id"]: 0 for c in spec["contrasts"] if c["status"] == "confirmatory" and c["metric"] == "rank"}
        for _ in range(n_sim):
            y = {t: (logp[t] + rng.gumbel(size=logp[t].shape)).argmax(-1) for t in traces}
            res = final.tables(record, pred, y, n_boot, cfg["seed"])
            for t in traces:
                hits[t].append(res["rows"][t][record["roles"]["prediction_primary"][t]]["top1_hits"])
            for t, row in res["primary_endpoints"].items():
                primary[t] += row["p_vs_chance"] < row["family_alpha"]
            for cid, row in res["contrasts"].items():
                means[cid].append(row["nominal"]["mean"])
                if cid in exact and row.get("exact_uniform_rank_test"):
                    side = "p_ranked_low" if row["expected_sign"] < 0 else "p_ranked_high"
                    exact[cid] += row["exact_uniform_rank_test"][side] < ONE_SIDED
                if cid in readings:
                    readings[cid][row["reading"]] = readings[cid].get(row["reading"], 0) + 1
        out[label] = {
            "top1_hits_of_30": {t: {"mean": float(np.mean(h)), "p05": int(np.percentile(h, 5)), "p95": int(np.percentile(h, 95))}
                                for t, h in hits.items()},
            "primary_endpoint_above_chance": {t: k / n_sim for t, k in primary.items()},
            "confirmatory_readings": {cid: {r: k / n_sim for r, k in sorted(d.items())} for cid, d in readings.items()},
            "exact_uniform_rank_test_below_one_sided_level": {cid: k / n_sim for cid, k in exact.items()},
            "contrast_means": {cid: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for cid, v in means.items()}}
        print(f"\nIf {label}:")
        for t in spec["primary_endpoints"]:
            h = out[label]["top1_hits_of_30"][t]
            print(f"  {t}: top-1 hits {h['mean']:.1f} of 30 (5th-95th pct {h['p05']}-{h['p95']}); "
                  f"'above chance' in {out[label]['primary_endpoint_above_chance'][t]:.1%}")
        for cid, d in out[label]["confirmatory_readings"].items():
            m = out[label]["contrast_means"][cid]
            print(f"  {cid}: mean {m['mean']:+.3f} (SD {m['sd']:.3f}); " + ", ".join(f"{r} {v:.1%}" for r, v in d.items())
                  + (f"; exact rank test below {ONE_SIDED:.5f}: {exact[cid] / n_sim:.1%}" if cid in exact else ""))
    experiment.save_result(root / DRYRUN, {
        "label_free": True, "record": PREVIEW, "simulations": n_sim, "bootstrap_draws": n_boot,
        "note": "SIMULATED choices on the LOCKED candidate sets; no LOCKED label was read. The first scenario is a best "
                "case: the simulated agent is the stored model.", "generating_predictor": scenarios, "scenarios": out},
        cfg, partition="LOCKED candidate sets (steps 70-99) with SIMULATED choices; no LOCKED label")


class Refused(RuntimeError):
    """The evaluation did not start; no LOCKED label was read."""


def evaluate_once(root, data_dir=None, designs=final.designs, require_clean=True) -> dict:
    """The single LOCKED evaluation, steps 1-7 of the module docstring. Returns the summary result."""
    data_dir = data_dir or root / "data"
    # 1 --- one attempt only
    for rel in (RESULT, PER_STEP, ATTEMPT):
        if (root / rel).exists():
            raise Refused(f"{rel} exists: the LOCKED batch has been started or completed. It is never run twice; a new "
                          "attempt needs the project lead's explicit authorisation.")
    # 2, 3 --- the record and its predictions, without any label
    try:
        record = protocol.verify(root, "final", data_dir, strict=True)
        final.check_record_structure(record, protocol.FINAL_SCHEMA)
        for t in record["analysis"]["rows"]:                # the guard checks load_choices will make, made now
            data_file = io.trace_path(t, data_dir).name
            if t not in io.ALL_TRACES or not (data_dir / data_file).is_file():
                raise ValueError(f"trace {t!r} of the analysis has no data file")
            protocol.verify(root, "final", data_dir, data_files=[data_file])
            if t == "gpt2":
                protocol.verify(root, "gpt01", data_dir, data_files=[data_file])
        worst = recompute_and_compare(record, designs)
    except (protocol.FreezeError, ValueError, KeyError) as exc:
        raise Refused(f"LOCKED labels stay closed: {exc}") from exc
    if worst > TOLERANCE:
        raise Refused(f"recomputed predictions differ from the stored ones by {worst:.2e}; LOCKED labels were not read")
    cfg, traces = record["config"], list(record["analysis"]["rows"])
    run = protocol.run_metadata(root)
    if require_clean and (run["git_uncommitted"] is None or run["git_uncommitted"]):
        raise Refused(f"the evaluation needs a clean git working tree; uncommitted: {run['git_uncommitted']}; "
                      "LOCKED labels were not read")
    # 4 --- the whole scoring and serialisation path on synthetic labels
    rng = np.random.default_rng([cfg["seed"], 81])
    synthetic = {t: rng.integers(0, io.N_CAND, len(LOCKED)) for t in traces}
    for text in score(record, synthetic, cfg["bootstrap_ci_draws"], run, worst):
        json.loads(text)
    # 5 --- the attempt marker: from here on there is no second run
    protocol.write_once(root / ATTEMPT, json.dumps({
        "started": run["time"], "git_commit": run["git_commit"], "final_freeze_record_sha256": record["record_sha256"],
        "preflight": {"record_verified_strictly": True, "max_prediction_difference": worst,
                      "prediction_check": final.check_predictions(record, record["locked_predictions"], len(LOCKED)),
                      "scoring_path_rehearsed_on_synthetic_labels": True},
        "note": "written after all label-free checks and before any LOCKED label was read"}, indent=1))
    # 6 --- the labels
    labels = {t: dataset.load_choices(t, LOCKED, data_dir=data_dir, root=root, purpose="final LOCKED batch (D-012)")
              for t in traces}
    # 7 --- the results
    detail_text, result_text = score(record, labels, cfg["bootstrap_ci_draws"], run, worst)
    protocol.write_once(root / PER_STEP, detail_text)
    protocol.write_once(root / RESULT, result_text)
    return json.loads(result_text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="label-free simulation with the preview record")
    ap.add_argument("--simulations", type=int, default=400)
    args = ap.parse_args()
    root = io.project_root()

    if args.dry_run:
        dry_run(root, args.simulations, 1000)
        return
    try:
        res = evaluate_once(root)
    except Refused as exc:
        sys.exit(str(exc))
    print(f"wrote {PER_STEP}\nwrote {RESULT}")
    for t, row in res["primary_endpoints"].items():
        print(f"  {t}: top-1 {row['top1_hits']}/{row['n']} [{row['top1_wilson95'][0]:.1%}, {row['top1_wilson95'][1]:.1%}]"
              f"  p {row['p_vs_chance']:.2g}  {row['reading']}")
    for cid, row in res["contrasts"].items():
        n = row["nominal"]
        print(f"  {cid} ({row['status']}): {n['mean']:+.3f} [{n['ci'][0]:+.3f}, {n['ci'][1]:+.3f}]" + (f"  {row['reading']}" if "reading" in row else ""))
    for t in res["rows"]:
        print(f"  {t}: " + "  ".join(f"{k} {r['top1_hits']}/{r['n']}" for k, r in res["rows"][t].items()))


if __name__ == "__main__":
    main()
