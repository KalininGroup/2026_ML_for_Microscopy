"""Zero-shot transfer of the frozen gpt0 / gpt1 models to gpt2 (decision D-013, step 2).

Protocol: docs/GPT2_TRANSFER_PROTOCOL.md (approved, D-034). Evaluation set: the 70 set-B
DEV steps (independently drawn candidate sets of the same image, separate run). Nothing is
fitted here; the frozen coefficients are applied as they are.

  --power   LABEL-FREE. Uses the preview models and SIMULATED choices on the set-B DEV
            candidate sets to state, before any gpt2 label is read, what this evaluation
            can and cannot detect. Writes reports/gpt2_transfer_power.json.

  default   THE REAL EVALUATION, to be run once. Requires a valid sealed freeze record whose
            listed code, configuration, protocol document and data are unchanged
            (dmf.protocol.verify, strict). Uses the configuration stored in the record, reads
            gpt2 DEV labels through dmf.dataset.load_choices, and writes
            reports/gpt2_transfer_dev.json. Refuses to run if that file already exists.

Both modes use the same scoring (tie-averaged ranks), the same tables and the same
pre-fixed readings.
"""
import argparse
import json
import sys

import numpy as np
from scipy.stats import rankdata

from dmf import dataset, evaluate, experiment, io, protocol, transfer
from dmf.transfer import log_probs

from freeze_gpt01 import CONFIG, PREVIEW, REPS, designs_for

RESULT = "reports/gpt2_transfer_dev.json"
SOURCES = ("gpt0", "gpt1")
# One pre-specified family of three statements: alignment with the gpt0 model, alignment with
# the gpt1 model, and the paired contrast between them. Readings use Bonferroni-adjusted
# intervals (family-wise 5 %); nominal 95 % intervals are reported next to them.
FAMILY = 3
FAMILY_LEVEL = 1 - 0.05 / FAMILY

ALIGNMENT = {
    "positive": "the {m} model ranks gpt2's chosen candidates higher than chance (positive alignment)",
    "negative": "the {m} model ranks gpt2's chosen candidates lower than chance (negative alignment)",
    "inconclusive": "no detectable alignment between the {m} model and gpt2's choices (inconclusive; not evidence of none)",
}
COMPARISON = {
    "closer_gpt0": "gpt2's choices are ranked higher by the gpt0 model than by the gpt1 model: closer to gpt0 than to gpt1 on this measure",
    "closer_gpt1": "gpt2's choices are ranked higher by the gpt1 model than by the gpt0 model: closer to gpt1 than to gpt0 on this measure",
    "both": "positively aligned with both models; the two are not distinguishable",
    "one_only": "positively aligned with the {m} model; the paired contrast is inconclusive, so no 'closer to' statement",
    "neither": "no detectable positive alignment with either model. This is not evidence of a third objective",
}


def sign(lo: float, hi: float) -> str:
    return "positive" if lo > 0 else "negative" if hi < 0 else "inconclusive"


def comparison(align0: str, align1: str, contrast: str) -> str:
    """The pre-fixed reading (protocol section 6) from the three family statements."""
    if align0 == "positive" and contrast == "positive":
        return "closer_gpt0"
    if align1 == "positive" and contrast == "negative":
        return "closer_gpt1"
    if align0 == "positive" and align1 == "positive":
        return "both"
    if align0 == "positive" or align1 == "positive":
        return "one_only"
    return "neither"


def tables(logp: dict[str, np.ndarray], y: np.ndarray, roles: dict, n_boot: int, seed: int) -> dict:
    """Per-model scores, the pre-specified contrasts and the pre-fixed readings (protocol sections 4 and 6)."""
    scores = {k: evaluate.decision_scores(v, y) for k, v in logp.items()}

    def ci(diff, level=0.95):
        mean, lo, hi = evaluate.bootstrap_mean_ci(diff, n_boot, seed, level)
        return {"mean": mean, "ci": [lo, hi], "level": level}

    def both_levels(diff):
        return {"nominal": ci(diff), "family": ci(diff, FAMILY_LEVEL)}

    per_model = {}
    for k, s in scores.items():
        hits = int(s["top1"].sum())
        per_model[k] = {"rank_minus_half": ci(s["rank"] - 0.5), "rank": float(s["rank"].mean()),
                        "logp": float(s["logp"].mean()), "logp_minus_uniform": ci(s["logp"] - evaluate.UNIFORM_LOGP),
                        "top1_hits": hits, "n": len(y), "top1": hits / len(y),
                        "top1_wilson95": list(evaluate.wilson_interval(hits, len(y))),
                        "top3": float(s["top3"].mean()),
                        "implied_top1": float(np.exp(logp[k]).max(-1).mean())}

    def contrast(pair):
        a, b = (scores[pair[t]] for t in SOURCES)
        return {"rank": ci(a["rank"] - b["rank"]), "logp": ci(a["logp"] - b["logp"])}

    p0, p1 = (roles["transfer_primary"][t] for t in SOURCES)
    family = {"alignment_gpt0": both_levels(scores[p0]["rank"] - 0.5),
              "alignment_gpt1": both_levels(scores[p1]["rank"] - 0.5),
              "contrast_gpt0_minus_gpt1": both_levels(scores[p0]["rank"] - scores[p1]["rank"])}
    signs = {k: sign(*v["family"]["ci"]) for k, v in family.items()}
    which = comparison(signs["alignment_gpt0"], signs["alignment_gpt1"], signs["contrast_gpt0_minus_gpt1"])
    one = "gpt0" if signs["alignment_gpt0"] == "positive" else "gpt1"
    reading = {"based_on": f"Bonferroni-adjusted intervals, {FAMILY} statements, level {FAMILY_LEVEL:.4f}",
               "signs": signs,
               "alignment_gpt0": ALIGNMENT[signs["alignment_gpt0"]].format(m="gpt0"),
               "alignment_gpt1": ALIGNMENT[signs["alignment_gpt1"]].format(m="gpt1"),
               "comparison_code": which, "comparison": COMPARISON[which].format(m=one)}
    return {"primary": {"models": {"gpt0": p0, "gpt1": p1}, "family": family, "reading": reading,
                        "contrast_logp": ci(scores[p0]["logp"] - scores[p1]["logp"])},
            "sensitivity_fixed_representation": {rep: contrast(pair) for rep, pair in roles["transfer_sensitivity"].items()},
            "models": per_model}


def power(models, roles, designs, seed: int, n_sim: int, n_boot: int) -> dict:
    """What the 70-decision evaluation would show if gpt2 behaved exactly like a given model."""
    logp = log_probs(models, designs)
    p0, p1 = (roles["transfer_primary"][t] for t in SOURCES)
    rng = np.random.default_rng([seed, 51])
    truths = {"uniformly random": np.full_like(logp[p0], evaluate.UNIFORM_LOGP),
              "exactly like the gpt0 model": logp[p0],
              "exactly like the gpt1 model": logp[p1]}
    n_steps, n_cand = logp[p0].shape
    # tie-averaged ranks, exactly as evaluate.decision_scores computes them
    rank = {m: (rankdata(logp[m], axis=-1) - 1) / (n_cand - 1) for m in (p0, p1)}
    tails = {"nominal": 2.5, "family": 100 * (1 - FAMILY_LEVEL) / 2}
    out = {}
    for label, truth in truths.items():
        ys = (truth[None] + rng.gumbel(size=(n_sim,) + truth.shape)).argmax(-1)          # (n_sim, T)
        idx = rng.integers(0, n_steps, (n_boot, n_steps))
        pick = lambda table: np.take_along_axis(table[None], ys[..., None], -1)[..., 0]  # noqa: E731
        series = {"alignment_gpt0": pick(rank[p0]) - 0.5, "alignment_gpt1": pick(rank[p1]) - 0.5}
        series["contrast_gpt0_minus_gpt1"] = series["alignment_gpt0"] - series["alignment_gpt1"]
        series["logp_minus_uniform_gpt0"] = pick(logp[p0]) - evaluate.UNIFORM_LOGP
        series["logp_minus_uniform_gpt1"] = pick(logp[p1]) - evaluate.UNIFORM_LOGP
        series["logp_contrast_gpt0_minus_gpt1"] = series["logp_minus_uniform_gpt0"] - series["logp_minus_uniform_gpt1"]
        row, signs = {}, {}
        for name, d in series.items():                                                    # d: (n_sim, T)
            boot = d[:, idx].mean(-1)                                                     # (n_sim, n_boot)
            row[name] = {"expected": float(d.mean()), "sd_of_estimate": float(d.mean(1).std(ddof=1))}
            for kind, tail in tails.items():
                lo, hi = np.percentile(boot, [tail, 100 - tail], axis=1)
                row[name][kind] = {"p_above_zero": float((lo > 0).mean()), "p_below_zero": float((hi < 0).mean())}
                if kind == "family":
                    signs[name] = np.where(lo > 0, "positive", np.where(hi < 0, "negative", "inconclusive"))
        codes = [comparison(a, b, c) for a, b, c in zip(signs["alignment_gpt0"], signs["alignment_gpt1"],
                                                        signs["contrast_gpt0_minus_gpt1"])]
        row["reading_frequency"] = {code: codes.count(code) / n_sim for code in COMPARISON}
        row["expected_top1"] = {m: float((logp[m].argmax(-1)[None] == ys).mean()) for m in (p0, p1)}
        out[label] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--power", action="store_true", help="label-free simulation with the preview models")
    ap.add_argument("--simulations", type=int, default=2000)
    args = ap.parse_args()
    root = io.project_root()

    if args.power:
        cfg = experiment.load_config(root / CONFIG)
        designs = designs_for("B", cfg["content_features"])      # set-B DEV candidates; no labels
        preview = json.loads((root / PREVIEW).read_text())
        res = power(preview["models"], preview["roles"], designs, cfg["seed"], args.simulations, 1000)
        for label, row in res.items():
            print(f"If gpt2 chose {label}:")
            for name, r in row.items():
                if name == "reading_frequency":
                    print("    reading: " + ", ".join(f"{k} {v:.1%}" for k, v in r.items()))
                elif name != "expected_top1":
                    print(f"    {name:>30}: expected {r['expected']:+.3f} (SD {r['sd_of_estimate']:.3f}); nominal interval "
                          f"above 0 {r['nominal']['p_above_zero']:.1%}, below {r['nominal']['p_below_zero']:.1%}; "
                          f"family above {r['family']['p_above_zero']:.1%}, below {r['family']['p_below_zero']:.1%}")
        experiment.save_result(root / "reports/gpt2_transfer_power.json", {
            "label_free": True, "models_from": PREVIEW, "simulations": args.simulations,
            "family_level": FAMILY_LEVEL, "ranks": "tie-averaged, as in the real evaluation",
            "note": "best case: the simulated agent IS the model being scored", "scenarios": res},
            cfg, partition="set-B DEV candidate sets (steps 0-69) with SIMULATED choices; no gpt2 label")
        return

    target = root / RESULT
    if target.exists():
        sys.exit(f"{target} already exists: the transfer evaluation is run once and never overwritten")
    try:
        frozen = protocol.verify(root, "gpt01", root / "data", strict=True)
    except protocol.FreezeError as exc:
        sys.exit(f"gpt2 labels stay locked: {exc}")
    cfg = frozen["config"]                                        # the frozen configuration, not a supplied one
    designs = designs_for("B", frozen["feature_names"])
    for key in frozen["models"]:                                  # design columns in the stored order
        m = transfer.resolve(frozen["models"], key)
        assert designs[m["representation"]].shape[-1] == len(m["columns"])
        assert m["columns"] == transfer.columns(m["representation"], frozen["feature_names"])
    run = protocol.run_metadata(root)
    y = dataset.load_choices("gpt2", dataset.DEV_STEPS, purpose="zero-shot transfer evaluation (D-013 step 2)")
    res = tables(log_probs(frozen["models"], designs), y, frozen["roles"], cfg["bootstrap_ci_draws"], cfg["seed"])
    payload = {"evaluation": "set B, steps 0-69, trace gpt2; frozen models applied without refitting",
               "freeze_record_sha256": frozen["record_sha256"], "freeze_created": frozen["created"],
               "freeze_commit": frozen["run"]["git_commit"], "run": run, **res}
    protocol.write_once(target, experiment.result_text(payload, cfg, "set B DEV (steps 0-69), trace gpt2"))
    print(f"wrote {target}")
    for name, f in res["primary"]["family"].items():
        n, fam = f["nominal"], f["family"]
        print(f"  {name:>26}: {n['mean']:+.3f}  95% [{n['ci'][0]:+.3f}, {n['ci'][1]:+.3f}]"
              f"  family [{fam['ci'][0]:+.3f}, {fam['ci'][1]:+.3f}]")
    for k in ("alignment_gpt0", "alignment_gpt1", "comparison"):
        print("  " + res["primary"]["reading"][k])
    for k, m in res["models"].items():
        r, d = m["rank_minus_half"], m["logp_minus_uniform"]
        print(f"  {k:>14}: rank-0.5 {r['mean']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]"
              f"  logp-uniform {d['mean']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"
              f"  top1 {m['top1_hits']}/{m['n']}  top3 {m['top3']:.1%}  implied {m['implied_top1']:.1%}")
    for rep, c in res["sensitivity_fixed_representation"].items():
        print(f"  gpt0 - gpt1, {rep:>7}: rank {c['rank']['mean']:+.3f} [{c['rank']['ci'][0]:+.3f}, {c['rank']['ci'][1]:+.3f}]"
              f"  logp {c['logp']['mean']:+.3f} [{c['logp']['ci'][0]:+.3f}, {c['logp']['ci'][1]:+.3f}]")


if __name__ == "__main__":
    main()
