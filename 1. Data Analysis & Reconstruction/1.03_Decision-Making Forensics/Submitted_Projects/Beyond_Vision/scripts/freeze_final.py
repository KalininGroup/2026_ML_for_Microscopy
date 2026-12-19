"""Build the record of the final (LOCKED) evaluation (decision D-012). Protocol: docs/FINAL_EVAL_PROTOCOL.md.

Two modes.

  default (preview)  writes reports/final_eval_preview.json: every model and comparator fitted
                     on DEV steps 0-69, their roles, the analysis specification, and the
                     models' predictions for the LOCKED candidate sets (computed from candidate
                     patches only). NOT a freeze: dmf.protocol.verify rejects it and every
                     LOCKED label stays closed.

  --freeze --decision D-NNN --preview-seal SHA
                     writes configs/final_eval_frozen.json, a sealed record that unlocks the
                     LOCKED steps while it stays valid. Requires: the id of the project lead's
                     approving decision, which must be an approved row of docs/DECISION_LOG.md;
                     the seal of the reviewed preview, which must be the seal of the committed
                     preview file; a preview whose own hashes match the current code, protocol,
                     configuration and data; a rebuilt record identical to that preview in every
                     part that is not a timestamp; a clean git tree; audited data. Never overwrites.

Only DEV labels are read (gpt2's through the guard, logged). No model is fitted by the
evaluator; it applies what is stored here.
"""
import argparse
import importlib.metadata as md
import json
import platform
import re
import sys

import numpy as np

from dmf import choice, dataset, evaluate, experiment, features, final, io, protocol, transfer

CONFIG = "configs/dev_experiments.json"
PROTOCOL_DOC = "docs/FINAL_EVAL_PROTOCOL.md"
PREVIEW = "reports/final_eval_preview.json"
SCRIPTS = ("scripts/freeze_final.py", "scripts/run_locked_eval.py")
GPT = ("gpt0", "gpt1", "gpt2")
SIM = io.SIM_TRACES
REPS = transfer.REPRESENTATIONS
EDGES = features.CONTENT_FAMILIES["edges"]
DEV, LOCKED = dataset.DEV_STEPS, dataset.LOCKED_STEPS
PACKAGES = ("numpy", "scipy", "pandas", "matplotlib", "scikit-learn", "igor2", "dmf")
AUTHORISING_TITLE = "**The lead authorises the final freeze and one LOCKED evaluation.**"
# Parts of a record that legitimately differ between a preview and the freeze built from it.
VOLATILE = ("status", "created", "run", "authorisation", "reviewed_preview_sha256", "record_sha256")


def analysis(explanation: dict) -> dict:
    """What the evaluator computes. Written into the record; the evaluator adds nothing of its own."""
    rows = {
        "gpt0": ["gpt0/selected", "gpt0/raw", "gpt0/display", "gpt0/both", "shared/raw", "shared/display", "shared/both",
                 final.MEAN_BASELINE, "rule/gpt0", "gpt0/raw-without-ridge_dark", "gpt0/raw-ridge_dark-only",
                 "gpt1/selected", "gpt2/selected"],
        "gpt1": ["gpt1/selected", "gpt1/raw", "gpt1/display", "gpt1/both", "shared/raw", "shared/display", "shared/both",
                 final.MEAN_BASELINE, "rule/gpt1", "gpt0/selected", "gpt2/selected"],
        "gpt2": ["gpt2/selected", "gpt2/raw", "gpt2/display", "gpt2/both", final.MEAN_BASELINE, "rule/gpt2",
                 "gpt2/display-without-edges", "gpt2/display-edges-only", "gpt0/selected", "gpt1/selected"],
        **{t: [f"{t}/selected", f"{t}/raw", final.MEAN_BASELINE, f"rule/{t}"] for t in SIM},
    }
    confirm = {"status": "confirmatory", "family": "secondary"}
    contrasts = [
        {"id": "heterogeneity_raw", "metric": "logp", **confirm, "expected_sign": 1,
         "terms": [["gpt0", "gpt0/raw", "shared/raw"], ["gpt1", "gpt1/raw", "shared/raw"]]},
        {"id": "gpt0_ridge_dark_ablation", "metric": "logp", **confirm, "expected_sign": 1,
         "terms": [["gpt0", "gpt0/raw", "gpt0/raw-without-ridge_dark"]]},
        {"id": "gpt2_edges_family_ablation", "metric": "logp", **confirm, "expected_sign": 1,
         "terms": [["gpt2", "gpt2/display", "gpt2/display-without-edges"]]},
        {"id": "gpt2_ranked_by_gpt0_model", "metric": "rank", **confirm, "expected_sign": -1,
         "terms": [["gpt2", "gpt0/selected", final.UNIFORM]]},
    ]
    describe = {"status": "descriptive"}
    for rep in ("display", "both"):
        contrasts.append({"id": f"heterogeneity_{rep}", "metric": "logp", **describe,
                          "terms": [["gpt0", f"gpt0/{rep}", f"shared/{rep}"], ["gpt1", f"gpt1/{rep}", f"shared/{rep}"]]})
    contrasts += [
        {"id": "gpt0_ridge_dark_alone", "metric": "logp", **describe, "terms": [["gpt0", "gpt0/raw-ridge_dark-only", final.UNIFORM]]},
        {"id": "gpt2_edges_family_alone", "metric": "logp", **describe, "terms": [["gpt2", "gpt2/display-edges-only", final.UNIFORM]]},
        {"id": "gpt1_display_minus_raw", "metric": "logp", **describe, "terms": [["gpt1", "gpt1/display", "gpt1/raw"]]},
        {"id": "gpt2_ranked_by_gpt1_model", "metric": "rank", **describe, "terms": [["gpt2", "gpt1/selected", final.UNIFORM]]},
        {"id": "gpt2_rank_gpt0_minus_gpt1_model", "metric": "rank", **describe, "terms": [["gpt2", "gpt0/selected", "gpt1/selected"]]},
        {"id": "gpt0_ranked_by_gpt2_model", "metric": "rank", **describe, "terms": [["gpt0", "gpt2/selected", final.UNIFORM]]},
        {"id": "gpt1_ranked_by_gpt2_model", "metric": "rank", **describe, "terms": [["gpt1", "gpt2/selected", final.UNIFORM]]},
        {"id": "gpt0_ranked_by_gpt1_model", "metric": "rank", **describe, "terms": [["gpt0", "gpt1/selected", final.UNIFORM]]},
        {"id": "gpt1_ranked_by_gpt0_model", "metric": "rank", **describe, "terms": [["gpt1", "gpt0/selected", final.UNIFORM]]},
    ]
    for t in GPT:
        contrasts.append({"id": f"{t}_prediction_minus_explanation", "metric": "logp", **describe,
                          "terms": [[t, f"{t}/selected", explanation[t]]]})
        contrasts.append({"id": f"{t}_prediction_minus_uniform", "metric": "logp", **describe,
                          "terms": [[t, f"{t}/selected", final.UNIFORM]]})
    return {"evaluation_steps": [int(LOCKED[0]), int(LOCKED[-1])],
            "primary_endpoints": {t: f"{t}/selected" for t in GPT},
            "families": ["secondary"], "rows": rows, "contrasts": contrasts,
            "baselines": {"uniform": "every candidate equally likely", final.MEAN_BASELINE:
                          "the official notebook's example reward, argmax of the raw patch mean; fixed, not fitted, same for every trace",
                          "rule/<trace>": "the single content feature and direction with the most DEV hits for that trace"},
            "tie_rule": "ranks tie-averaged; top-k by stable sort, an exact tie goes to the lower list index",
            "inference": "primary: three one-sided exact binomial tests against 5 %, Bonferroni 0.05/3, assuming independent "
                         "choices under the uniform null. secondary: four percentile-bootstrap intervals over steps at 98.75 %, "
                         "approximate, conditional on the fitted models, steps treated as exchangeable. The two families are "
                         "separate; no joint 5 % family-wise claim is made. Wilson intervals are nominal 95 %, not simultaneous. "
                         "exact_uniform_rank_test is a sensitivity check and never changes a reading",
            "chance": {"top1": 0.05, "top3": 0.15, "logp": float(evaluate.UNIFORM_LOGP)}}


def build_record(root, status: str, authorisation: dict) -> dict:
    cfg = experiment.load_config(root / CONFIG)
    names, grid, inner_k, seed = cfg["content_features"], cfg["grids"]["independent"], cfg["cv"]["inner_k"], cfg["seed"]
    gpt01 = protocol.verify(root, "gpt01", root / "data")
    assert cfg == gpt01["config"] and names == gpt01["feature_names"]
    own = json.loads((root / "reports/gpt2_own_dev.json").read_text())
    choice.fit_report(reset=True)

    dev = {s: final.designs(s, names, DEV) for s in ("A", "B")}
    y = {t: experiment.dev_choices([t])[0] for t in experiment.SET_A_TRACES}
    y["gpt2"] = dataset.load_choices("gpt2", DEV, purpose="final-evaluation record: refit of gpt2 DEV models")

    models = dict(gpt01["models"])                                # gpt0, gpt1, shared: exactly the frozen ones
    for trace in ("gpt2", *SIM):
        d = dev[dataset.SET_OF_TRACE[trace]]
        for rep in REPS:
            coef, scaler, hyper = evaluate.fit_full(d[rep], y[trace], "independent", grid, inner_k, seed)
            models[f"{trace}/{rep}"] = transfer.record(coef[0], scaler, "independent", rep, hyper["lam"], names)
        _, _, chosen = evaluate.fit_full(d, y[trace], "independent", grid, inner_k, seed)
        models[f"{trace}/selected"] = {"pointer": f"{trace}/{chosen['rep']}"}
    for key, m in own["models"].items():                          # the gpt2 models reported on DEV, reproduced
        if key in models and "pointer" not in m:
            assert np.allclose(m["coef"], models[key]["coef"], atol=1e-9) and m["lam"] == models[key]["lam"], key
    explanation = {"gpt0": "gpt0/raw", "gpt1": "gpt1/display", "gpt2": f"gpt2/{own['explanation_representation']['chosen']}"}
    assert models["gpt2/selected"] == own["models"]["gpt2/selected"]

    comparators = {final.MEAN_BASELINE: final.rule_model("mean", "max")}   # fixed; uses no label

    def subset(key, trace, rep, keep):
        d = dev[dataset.SET_OF_TRACE[trace]][rep][..., [names.index(n) for n in keep]]
        coef, scaler, hyper = evaluate.fit_full(d, y[trace], "independent", grid, inner_k, seed)
        comparators[key] = final.subset_model(coef[0], scaler, rep, hyper["lam"], keep)

    subset("gpt0/raw-without-ridge_dark", "gpt0", "raw", [n for n in names if n != "ridge_dark"])
    subset("gpt0/raw-ridge_dark-only", "gpt0", "raw", ["ridge_dark"])
    subset("gpt2/display-without-edges", "gpt2", "display", [n for n in names if n not in EDGES])
    subset("gpt2/display-edges-only", "gpt2", "display", [n for n in names if n in EDGES])
    for trace in (*GPT, *SIM):                                    # best single content rule on DEV; first in feature order on ties
        raw = dev[dataset.SET_OF_TRACE[trace]]["raw"]
        scan = evaluate.rule_scan({n: raw[..., i] for i, n in enumerate(names)}, y[trace])
        best = max(scan, key=lambda r: max(r["hits_max"], r["hits_min"]))
        comparators[f"rule/{trace}"] = {**final.rule_model(best["feature"], "max" if best["hits_max"] >= best["hits_min"] else "min"),
                                        "dev_hits": max(best["hits_max"], best["hits_min"])}

    record = {
        "schema": protocol.FINAL_SCHEMA, "status": status, "created": protocol.run_metadata(root)["time"],
        "run": protocol.run_metadata(root), "authorisation": authorisation,
        "training_data": "steps 0-69 (DEV) of every trace; no LOCKED label",
        "gpt01_freeze_record_sha256": gpt01["record_sha256"],
        "feature_names": names, "models": models, "comparators": comparators,
        "roles": {"prediction_primary": {t: f"{t}/selected" for t in (*GPT, *SIM)}, "explanation": explanation,
                  "shared": [f"shared/{rep}" for rep in REPS]},
        "analysis": analysis(explanation), "optimizer": choice.fit_report(),
        "environment": {"python": platform.python_version(), "platform": f"{platform.system()} {platform.machine()}",
                        **{pkg: md.version(pkg) for pkg in PACKAGES}},
        "config": cfg, "config_sha256": protocol.hash_files(root, [CONFIG]),
        "code_sha256": protocol.hash_files(root, sorted(str(p.relative_to(root)) for p in (root / "src/dmf").glob("*.py")) + list(SCRIPTS)),
        "protocol_sha256": protocol.hash_files(root, [PROTOCOL_DOC]),
        "data_sha256": protocol.data_hashes(root / "data"),
    }
    final.check_record_structure(record, protocol.FINAL_SCHEMA)
    predictors = final.all_predictors(record)
    locked = {s: final.designs(s, names, LOCKED) for s in ("A", "B")}
    record["locked_predictions"] = {s: {k: final.predict(predictors[k], locked[s], names).tolist() for k in keys}
                                    for s, keys in final.needed_keys(record).items()}
    record["prediction_check"] = final.check_predictions(record, record["locked_predictions"], len(LOCKED))
    return record


def stable_part(record: dict) -> dict:
    return {k: v for k, v in record.items() if k not in VOLATILE}


def seal_of(record: dict) -> str:
    """The seal a record should carry, recomputed from its content."""
    return protocol.seal({k: v for k, v in record.items() if k != "record_sha256"})["record_sha256"]


def approved_by_lead(root, decision: str) -> bool:
    """Is ``decision`` a row of the decision log whose status cell says it was approved by the lead?"""
    for line in (root / "docs/DECISION_LOG.md").read_text().splitlines():
        cells = [c.strip() for c in line.split("|")]
        if len(cells) > 5 and cells[1] == decision:
            return cells[-2].startswith("**approved** (lead") and cells[3].startswith(AUTHORISING_TITLE)
    return False


def stale_hashes(root, record: dict) -> list[str]:
    """Files listed in a record whose current content differs from the recorded hash."""
    listed = {**record["code_sha256"], **record["protocol_sha256"], **record["config_sha256"]}
    out = [f for f, h in listed.items() if not (root / f).is_file() or protocol.sha256_file(root / f) != h]
    out += [f for f, h in record["data_sha256"].items() if protocol.data_hashes(root / "data").get(f) != h]
    current_code = sorted(str(p.relative_to(root)) for p in (root / "src/dmf").glob("*.py")) + list(SCRIPTS)
    return out + [f for f in current_code if f not in record["code_sha256"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true", help="write the real, sealed record (unlocks LOCKED labels)")
    ap.add_argument("--decision", default="", help="id of the lead's decision approving the final evaluation (required with --freeze)")
    ap.add_argument("--preview-seal", default="", help="record_sha256 of the reviewed preview (required with --freeze)")
    args = ap.parse_args()
    root = io.project_root()

    if not args.freeze:
        record = protocol.seal(build_record(root, "PREVIEW - not a freeze; all LOCKED labels remain closed",
                                            {"decision": "none - preview", "by": "nobody"}))
        (root / PREVIEW).write_text(json.dumps(record, indent=1))
        print(f"preview seal {record['record_sha256']}; exact ties in stored predictions: "
              f"{record['prediction_check']['steps_with_an_exact_tie']} steps")
        for t, k in record["roles"]["prediction_primary"].items():
            m = transfer.resolve(record["models"], k)
            print(f"  {t:>11}: prediction model {m['representation']}, lam {m['lam']}; rule baseline "
                  f"{record['comparators'][f'rule/{t}']['direction']} {record['comparators'][f'rule/{t}']['feature']}")
        print(f"wrote {PREVIEW} (preview; unlocks nothing)")
        return

    if not re.fullmatch(r"D-\d{3}", args.decision) or not approved_by_lead(root, args.decision):
        sys.exit("--freeze needs --decision D-NNN naming a row of docs/DECISION_LOG.md in which the project lead approves "
                 "the LOCKED evaluation")
    preview = json.loads((root / PREVIEW).read_text())
    if not args.preview_seal or preview.get("record_sha256") != args.preview_seal or seal_of(preview) != args.preview_seal:
        sys.exit("--preview-seal must be the intact seal of reports/final_eval_preview.json (the reviewed preview)")
    stale = stale_hashes(root, preview)
    if stale:
        sys.exit(f"the preview was built from other versions of: {stale}; rebuild it and have it checked before freezing")
    target = root / protocol.FINAL_FREEZE_FILE
    if target.exists():
        sys.exit(f"{target} already exists; a freeze is never overwritten")
    dirty = protocol.run_metadata(root)["git_uncommitted"]
    if dirty is None or dirty:
        sys.exit(f"the freeze needs a clean git working tree; uncommitted: {dirty}")
    bad = [f for f, ok in io.verify_inventory(root / "data", root / "reports/data_audit_summary.json").items() if not ok]
    if bad:
        sys.exit(f"raw data differ from the audited inventory: {bad}")
    record = build_record(root, protocol.FROZEN, {
        "decision": args.decision, "by": "project lead",
        "basis": "review round 3 (docs/reviews/round3/PEER_REVIEW_ROUND_3.md) and the lead's authorisation of one LOCKED evaluation"})
    record["reviewed_preview_sha256"] = args.preview_seal
    if any(row["not_converged"] for row in record["optimizer"].values()):
        sys.exit(f"an optimiser run did not converge: {record['optimizer']}")
    record = json.loads(json.dumps(record))                       # as it will be read back
    differing = sorted(k for k in set(stable_part(record)) | set(stable_part(preview))
                       if stable_part(record).get(k) != stable_part(preview).get(k))
    if differing:
        sys.exit(f"the rebuilt record differs from the reviewed preview in {differing}; nothing was written")
    protocol.write_once(target, json.dumps(protocol.seal(record), indent=1))
    protocol.verify(root, "final", root / "data", strict=True)
    print(f"FROZEN: {target}\nLOCKED labels are now readable through dmf.dataset.load_choices. Commit this file now, "
          "then run scripts/run_locked_eval.py once.")


if __name__ == "__main__":
    main()
