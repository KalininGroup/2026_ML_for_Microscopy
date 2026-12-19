"""Non-LLM policies on the U-Net segmenter, per fold. Test images ONLY via Replay.

Policies:
  unet_always_low      bse_low, always accept
  unet_always_high     bse_low + bse_high, accept bse_high
  unet_random_up@f     bse_high on round(f·4) random ROIs (seeds 0-19), always accept
  unet_random_matched  same total extra cost per fold as rule_policy@λ, random views (seeds 0-19),
                       estimate = view with lowest std, always accept
  rule_policy@λ        eval/rule_policy.py fitted with cross-fit of the training specimens
  training_mean        starter control

Usage: python eval/run_policies.py --config subset_v1
Output: results/policies/<config>/{roi_results.csv, summary.json, rule_params.json, traces.jsonl}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.env import ReplaySession, view_cost  # noqa: E402
from eval.rule_policy import OBJECTIVE, TOL_PP, crossfit_tables, fit_rule, run_rule  # noqa: E402
from reliable_sem.benchmark import summarize  # noqa: E402
from reliable_sem.core import Dataset, iou  # noqa: E402
from seg.common import ROOT, Ensemble  # noqa: E402

SEEDS = list(range(20))
FRACTIONS = [0.25, 0.5, 0.75]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="subset_v1")
    a = ap.parse_args()
    ds = Dataset(ROOT / "starter/data/processed")
    by_roi = {r["roi"]: r for r in ds.regions}
    pred_csv = ROOT / "results/seg" / a.config / "predictions.csv"
    out = ROOT / "results/policies" / a.config
    out.mkdir(parents=True, exist_ok=True)
    decisions, rule_params, traces = [], {}, []

    def add(policy, region, session, d, held_out, seed=None):
        decisions.append({"policy": policy, "seed": seed, "held_out_specimen": held_out, "region": region,
                          "decision": d, "cost": session.cost, "requested": ";".join(session.requested),
                          "session": session})

    for held_out, train, test in ds.folds():
        pair = sorted({r["specimen"] for r in train})
        ens = Ensemble(a.config, pair)
        mk = lambda region: ReplaySession(region, ds.image, a.config, pair, ensemble=ens)  # noqa: E731

        # Pre-segment (cache) via Replay; policy sessions are created afterwards, each with its own cost.
        for region in test:
            s = mk(region)
            for v in region["views"]:
                s.request_view(v)
                s.segment(v)

        for region in test:
            s = mk(region); s.request_view("bse_low"); f = s.segment("bse_low")["fraction"]
            add("unet_always_low", region, s, s.decide("accept", f), held_out)
            s = mk(region); s.request_view("bse_low"); s.segment("bse_low"); s.request_view("bse_high")
            f = s.segment("bse_high")["fraction"]
            add("unet_always_high", region, s, s.decide("accept", f), held_out)
        for frac in FRACTIONS:
            k = int(round(frac * len(test)))
            for seed in SEEDS:
                up = set(np.random.default_rng(seed).choice(len(test), k, replace=False))
                for i, region in enumerate(test):
                    s = mk(region); s.request_view("bse_low"); f = s.segment("bse_low")["fraction"]
                    if i in up:
                        s.request_view("bse_high"); f = s.segment("bse_high")["fraction"]
                    add(f"unet_random_up@{frac}", region, s, s.decide("accept", f), held_out, seed)

        tables = crossfit_tables(pred_csv, held_out)
        for lam in OBJECTIVE["lambdas"]:
            p, stats = fit_rule(tables, by_roi, lam)
            rule_params[f"{held_out}@{lam}"] = {"params": p, **stats, "n_crossfit_tables": len(tables)}
            extra = 0.0
            for region in test:
                s = mk(region)
                d = run_rule(s, p)
                add(f"rule_policy@{lam}", region, s, d, held_out)
                traces.append({"policy": f"rule_policy@{lam}", "roi": region["roi"], "trace": s.trace})
                extra += s.cost - view_cost(region, "bse_low")
            # Random comparator with the same total extra cost in the fold.
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                cands = [(i, v) for i in range(len(test)) for v in ("bse_high", "se_low", "se_high")]
                rng.shuffle(cands)
                chosen, spent = [], 0.0
                for i, v in cands:
                    c = view_cost(test[i], v)
                    if spent + c <= extra + 1e-6:
                        chosen.append((i, v)); spent += c
                for i, region in enumerate(test):
                    s = mk(region); s.request_view("bse_low"); seen = {"bse_low": s.segment("bse_low")}
                    for j, v in chosen:
                        if j == i:
                            s.request_view(v); seen[v] = s.segment(v)
                    best = min(seen.values(), key=lambda r: r["fraction_std"])["fraction"]
                    add(f"unet_random_matched@{lam}", region, s, s.decide("accept", best), held_out, seed)
        tm = float(np.mean([ds.label(r["roi"]).mean() for r in train]))
        for region in test:
            s = mk(region); s.request_view("bse_low")
            add("training_mean", region, s, s.decide("accept", tm), held_out)
        print(f"fold {held_out} done", flush=True)

    # Scoring: held-out labels are read only here.
    rows = []
    for d in decisions:
        truth = ds.label(d["region"]["roi"])
        dec = d["decision"]
        acc = dec["action"] == "accept"
        f = dec["fraction"] if acc else None
        sess = d["session"]
        last = dec["views"][-1] if dec["views"] else None
        m = sess._mask(last) if (acc and d["policy"] != "training_mean" and last) else None
        rows.append({"policy": d["policy"], "seed": d["seed"], "held_out_specimen": d["held_out_specimen"],
                     "specimen": d["region"]["specimen"], "roi": d["region"]["roi"],
                     "prediction_fraction": f, "reference_fraction": float(truth.mean()),
                     "error_pp": abs(f - float(truth.mean())) * 100 if acc else None,
                     "iou": iou(m, truth) if m is not None else None,
                     "accepted": acc, "cost_proxy": d["cost"], "requested": d["requested"],
                     "rationale": dec.get("rationale", "")})
    df = pd.DataFrame(rows)
    df.to_csv(out / "roi_results.csv", index=False)

    summary = {"config": a.config, "tolerance_pp": TOL_PP, "objective": OBJECTIVE, "policies": {}}
    for pol, g in df.groupby("policy"):
        if g.seed.notna().any():
            per = [summarize(gs.to_dict("records"), TOL_PP)[pol] for _, gs in g.groupby("seed")]
            summary["policies"][pol] = {
                k: {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
                for k in ("mae_pp", "coverage", "wrong_stop_fraction_of_all", "cost_proxy")
                if (v := [p[k] for p in per if p[k] is not None])
            } | {"n_seeds": len(per)}
        else:
            summary["policies"][pol] = summarize(g.to_dict("records"), TOL_PP)[pol]
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    (out / "rule_params.json").write_text(json.dumps(rule_params, indent=2) + "\n")
    with (out / "traces.jsonl").open("w") as fh:
        for t in traces:
            fh.write(json.dumps(t, default=float) + "\n")
    for pol, s in summary["policies"].items():
        if "n_seeds" in s:
            print(f"{pol:28s} MAE={s['mae_pp']['mean']:.2f} [{s['mae_pp']['min']:.2f}-{s['mae_pp']['max']:.2f}] "
                  f"cost={s['cost_proxy']['mean']:.0f}")
        else:
            mae = s["mae_pp"]
            print(f"{pol:28s} MAE={'—' if mae is None else f'{mae:.2f}'} cov={s['coverage']:.2f} "
                  f"ws_all={s['wrong_stop_fraction_of_all']:.2f} cost={s['cost_proxy']:.0f}")


if __name__ == "__main__":
    main()
