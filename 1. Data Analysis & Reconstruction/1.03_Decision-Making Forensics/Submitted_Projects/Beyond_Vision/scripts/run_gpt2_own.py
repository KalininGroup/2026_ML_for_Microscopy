"""gpt2's own content model on set-B DEV (decision D-013 step 3; protocol section 7). DEV only.

Run after the zero-shot transfer result is committed. The pipeline, grids and features are
the ones used for gpt0 and gpt1; the two rules below were fixed in the protocol before any
gpt2 label was read.

  prediction model   representation and ridge penalty chosen by inner CV (D-026 B)
  explanation model  11 features, raw unless display - raw has a 95 % interval above 0

Parts
  1 single-rule scan with a full-scan max-statistic null
  2 nested CV under each fixed representation and with the representation selected
  3 the explanation model: coefficients with a whole-pipeline bootstrap, leader frequency,
    leave-one-feature-out, each feature alone, family ablations, two audited comparators
  4 gpt2's models stored as plain numbers, and applied without refitting to gpt0 and gpt1 on
    set-A DEV (reverse transfer; descriptive - the approved protocol covers one direction)
  5 transfer matrix over the three GPT traces (diagonal: nested CV; off-diagonal: stored models)

Writes reports/gpt2_own_dev.json. Reads gpt2 DEV labels through the guard (logged).
"""
import json
import sys
from collections import Counter

import numpy as np

from dmf import dataset, evaluate, experiment, features, io, protocol, transfer

from freeze_gpt01 import CONFIG, REPS, designs_for

TRACE = "gpt2"
SOURCES = ("gpt0", "gpt1")
FAMILY = {n: fam for fam, members in features.CONTENT_FAMILIES.items() for n in members}


def main() -> None:
    root = io.project_root()
    if not (root / "reports/gpt2_transfer_dev.json").exists():
        sys.exit("run and commit the zero-shot transfer first (protocol section 7)")
    frozen = protocol.verify(root, "gpt01", root / "data")
    cfg = experiment.load_config(root / CONFIG)
    assert cfg == frozen["config"], "the configuration differs from the frozen one"
    names, grid, cv, seed = cfg["content_features"], cfg["grids"]["independent"], cfg["cv"], cfg["seed"]
    designs = designs_for("B", names)
    y = dataset.load_choices(TRACE, dataset.DEV_STEPS, purpose="gpt2 own model on set-B DEV (D-013 step 3)")
    out = {}

    def ci(values):
        mean, lo, hi = evaluate.bootstrap_mean_ci(values, cfg["bootstrap_ci_draws"], seed)
        return {"mean": mean, "ci95": [lo, hi]}

    def nested(x):
        res = evaluate.nested_cv(x, y, "independent", grid, cv["outer_k"], cv["inner_k"], cv["repeats"], seed)
        scores = evaluate.decision_scores(res["logp"], np.broadcast_to(y, (cv["repeats"], 1, len(y))))
        scores["implied_top1"] = np.exp(res["logp"]).max(-1)
        return {k: v[:, 0].mean(0) for k, v in scores.items()}, res["hyper"]      # per step, averaged over repeats

    def summary(s):
        return {"top1": float(s["top1"].mean()), "top3": float(s["top3"].mean()), "logp": float(s["logp"].mean()),
                "logp_minus_uniform": ci(s["logp"] - evaluate.UNIFORM_LOGP), "rank_minus_half": ci(s["rank"] - 0.5),
                "implied_top1": float(s["implied_top1"].mean())}

    # ------------------------------------------------------------------ 1 single-rule scan
    feats = {k: v for k, v in experiment.dev_content("B").items() if k in names}
    feats["index_lin"] = features.index_features(len(y))["index_lin"]
    null = evaluate.rule_scan_null(feats, cfg["scan_null_draws"], seed)
    rows = evaluate.rule_scan(feats, y)
    best = max(rows, key=lambda r: max(r["hits_max"], r["hits_min"]))
    hits = max(best["hits_max"], best["hits_min"])
    strongest = max(rows, key=lambda r: abs(r["mean_rank"] - 0.5))
    out["scan"] = {
        "rows": rows,
        "best_rule": {"feature": best["feature"], "direction": "max" if best["hits_max"] >= best["hits_min"] else "min",
                      "hits": hits, "p_max_stat": float((1 + (null["best_hits"] >= hits).sum()) / (1 + len(null["best_hits"])))},
        "strongest_rank": {"feature": strongest["feature"], "mean_rank": strongest["mean_rank"],
                           "p_max_stat": float((1 + (null["best_rank_dev"] >= abs(strongest["mean_rank"] - 0.5)).sum())
                                               / (1 + len(null["best_rank_dev"])))}}
    b, s = out["scan"]["best_rule"], out["scan"]["strongest_rank"]
    print(f"scan: best rule {b['direction']} {b['feature']} {b['hits']}/70 (p={b['p_max_stat']:.4f});"
          f" strongest rank {s['feature']} {s['mean_rank']:.2f} (p={s['p_max_stat']:.4f})")
    for r in sorted(rows, key=lambda r: -abs(r["mean_rank"] - 0.5)):
        print(f"    {r['feature']:>12}: mean rank {r['mean_rank']:.2f}  hits max {r['hits_max']:>2}  min {r['hits_min']:>2}")

    # ------------------------------------------------------- 2 nested CV, fixed and selected
    scores, hypers = {}, {}
    for rep in REPS:
        scores[rep], hypers[rep] = nested(designs[rep])
    scores["selected"], hypers["selected"] = nested(designs)
    out["nested_cv"] = {k: summary(v) for k, v in scores.items()}
    out["nested_cv"]["selected"]["fold_choices"] = dict(Counter(h["rep"] for h in hypers["selected"]))
    for k in (*REPS, "selected"):
        m = out["nested_cv"][k]
        print(f"  {k:>8}: top1 {m['top1']:.1%}  top3 {m['top3']:.1%}  logp {m['logp']:.3f}  rank-0.5 {m['rank_minus_half']['mean']:+.3f}"
              f"  implied {m['implied_top1']:.1%}")
    print(f"  selected representation per outer fold: {out['nested_cv']['selected']['fold_choices']}")
    out["paired"] = {"display_minus_raw": ci(scores["display"]["logp"] - scores["raw"]["logp"]),
                     "both_minus_raw": ci(scores["both"]["logp"] - scores["raw"]["logp"]),
                     "selected_minus_raw": ci(scores["selected"]["logp"] - scores["raw"]["logp"]),
                     "selected_minus_display": ci(scores["selected"]["logp"] - scores["display"]["logp"])}
    d = out["paired"]["display_minus_raw"]
    explanation = "display" if d["ci95"][0] > 0 else "raw"
    out["explanation_representation"] = {"rule": "raw unless display - raw has a 95 % interval above 0 (protocol section 7)",
                                         "display_minus_raw": d, "chosen": explanation}
    for k, v in out["paired"].items():
        print(f"  {k}: {v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
    print(f"  explanation representation by the pre-fixed rule: {explanation}")

    # ------------------------------------------------------------- 3 the explanation model
    x = designs[explanation]
    coef, scaler, hyper = evaluate.fit_full(x, y, "independent", grid, cv["inner_k"], seed)
    boot = evaluate.bootstrap_coefficients(x, y, "independent", grid, cfg["bootstrap_coefficients"], cv["inner_k"], seed)[:, 0]
    leaders = np.array(names)[np.abs(boot).argmax(1)]
    base = scores[explanation]["logp"]
    drop = {n: ci(base - nested(x[..., [i for i in range(len(names)) if i != j]])[0]["logp"]) for j, n in enumerate(names)}
    alone = {n: ci(nested(x[..., [j]])[0]["logp"] - evaluate.UNIFORM_LOGP) for j, n in enumerate(names)}
    families = {}
    for fam, members in features.CONTENT_FAMILIES.items():
        keep = [j for j, n in enumerate(names) if n not in members]
        only = [j for j, n in enumerate(names) if n in members]
        families[fam] = {"full_minus_without": ci(base - nested(x[..., keep])[0]["logp"]),
                         "alone_minus_uniform": ci(nested(x[..., only])[0]["logp"] - evaluate.UNIFORM_LOGP)}
    raw = designs["raw"]
    comparators = {
        "plus_distinctiveness": np.concatenate([x, features.distinctiveness(raw)[..., None]], -1),
        "plus_index": np.concatenate([x, features.feature_matrix(features.index_features(len(y)),
                                                                  ("index_lin", "index_row", "index_col"))], -1)}
    out["explanation_model"] = {
        "representation": explanation, "hyper_all_dev": hyper,
        "coefficients": {n: {"estimate": float(coef[0, j]),
                             "boot_ci95": [float(np.percentile(boot[:, j], 2.5)), float(np.percentile(boot[:, j], 97.5))],
                             "sign_stability": float((np.sign(boot[:, j]) == np.sign(coef[0, j])).mean())}
                         for j, n in enumerate(names)},
        "bootstrap_resamples": len(boot),
        "leader_frequency_by_feature": {n: float((leaders == n).mean()) for n in names},
        "leader_frequency_by_family": {f: float(np.mean([FAMILY[n] == f for n in leaders])) for f in features.CONTENT_FAMILIES},
        "full_minus_without_feature": drop, "feature_alone_minus_uniform": alone, "family_ablation": families,
        "comparators_minus_model": {k: ci(nested(v)[0]["logp"] - base) for k, v in comparators.items()}}
    e = out["explanation_model"]
    print(f"\nexplanation model ({explanation}, lam {hyper['lam']}): standardised coefficient, bootstrap 95 % interval, sign stability")
    for n, c in sorted(e["coefficients"].items(), key=lambda kv: -abs(kv[1]["estimate"])):
        print(f"  {n:>12} {c['estimate']:+.2f}  [{c['boot_ci95'][0]:+.2f}, {c['boot_ci95'][1]:+.2f}]  {c['sign_stability']:.0%}")
    print("  leader across bootstrap: " + ", ".join(f"{n} {v:.0%}" for n, v in sorted(e["leader_frequency_by_feature"].items(), key=lambda kv: -kv[1])[:4]))
    print("  leader's family: " + ", ".join(f"{f} {v:.0%}" for f, v in e["leader_frequency_by_family"].items()))
    for title, table in (("costliest to drop", drop), ("best alone (vs uniform)", alone)):
        print(f"  {title}: " + "; ".join(f"{n} {v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
                                           for n, v in sorted(table.items(), key=lambda kv: -kv[1]["mean"])[:4]))
    for fam, v in families.items():
        a, w = v["alone_minus_uniform"], v["full_minus_without"]
        print(f"  family {fam:<9}: drop costs {w['mean']:+.3f} [{w['ci95'][0]:+.3f}, {w['ci95'][1]:+.3f}]; alone {a['mean']:+.3f} [{a['ci95'][0]:+.3f}, {a['ci95'][1]:+.3f}]")
    for k, v in e["comparators_minus_model"].items():
        print(f"  {k}: {v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")

    # ------------------------------------------- 4 stored gpt2 models and the reverse transfer
    models = {}
    for rep in REPS:
        c, sc, h = evaluate.fit_full(designs[rep], y, "independent", grid, cv["inner_k"], seed)
        models[f"{TRACE}/{rep}"] = transfer.record(c[0], sc, "independent", rep, h["lam"], names)
    _, _, chosen = evaluate.fit_full(designs, y, "independent", grid, cv["inner_k"], seed)
    models[f"{TRACE}/selected"] = {"pointer": f"{TRACE}/{chosen['rep']}"}
    models[f"{TRACE}/explanation"] = {"pointer": f"{TRACE}/{explanation}"}
    out["models"] = models
    out["selected_all_dev"] = chosen
    print(f"\nall-DEV selection: {chosen}")

    designs_a = designs_for("A", names)
    logp_a = transfer.log_probs(models, designs_a)
    y_a = {t: experiment.dev_choices([t])[0] for t in SOURCES}

    def applied(logp, labels):
        s = evaluate.decision_scores(logp, labels)
        hits = int(s["top1"].sum())
        return {"rank_minus_half": ci(s["rank"] - 0.5), "logp_minus_uniform": ci(s["logp"] - evaluate.UNIFORM_LOGP),
                "top1_hits": hits, "n": len(labels), "top3": float(s["top3"].mean())}

    out["reverse_transfer"] = {t: {k: applied(logp_a[k], y_a[t]) for k in models} for t in SOURCES}
    print("reverse transfer (gpt2 models applied to set-A DEV, no refitting; descriptive):")
    for t in SOURCES:
        for k in models:
            r = out["reverse_transfer"][t][k]
            print(f"  {k:>16} on {t}: rank-0.5 {r['rank_minus_half']['mean']:+.3f} [{r['rank_minus_half']['ci95'][0]:+.3f}, "
                  f"{r['rank_minus_half']['ci95'][1]:+.3f}]  logp-uniform {r['logp_minus_uniform']['mean']:+.3f}  top1 {r['top1_hits']}/70")

    # -------------------------------------------------------------------- 5 transfer matrix
    forward = json.loads((root / "reports/gpt2_transfer_dev.json").read_text())["models"]
    frozen_logp = transfer.log_probs(frozen["models"], designs_a)
    matrix = {src: {} for src in (*SOURCES, TRACE)}
    for src in SOURCES:
        for tgt in SOURCES:
            if src != tgt:                      # same candidate sets and steps, the other trace's choices
                matrix[src][tgt] = applied(frozen_logp[f"{src}/selected"], y_a[tgt])["rank_minus_half"]["mean"]
        matrix[src][TRACE] = forward[f"{src}/selected"]["rank_minus_half"]["mean"]
        matrix[TRACE][src] = out["reverse_transfer"][src][f"{TRACE}/selected"]["rank_minus_half"]["mean"]
    matrix[TRACE][TRACE] = out["nested_cv"]["selected"]["rank_minus_half"]["mean"]
    rep_dev = json.loads((root / "reports/representation_dev.json").read_text())
    out["transfer_matrix_rank_minus_half"] = {
        "note": "rows: model's source trace (selected model); columns: whose DEV choices. gpt2 diagonal: nested CV. "
                "gpt0/gpt1 diagonals are in reports/representation_dev.json (nested CV). gpt0<->gpt1: same steps, in-sample candidates.",
        "matrix": matrix}
    print("transfer matrix, rank - 0.5 (rows: model; columns: choices): " + json.dumps(matrix))
    del rep_dev

    experiment.save_result(root / "reports/gpt2_own_dev.json", out, cfg, partition="set B DEV (steps 0-69), trace gpt2")


if __name__ == "__main__":
    main()
