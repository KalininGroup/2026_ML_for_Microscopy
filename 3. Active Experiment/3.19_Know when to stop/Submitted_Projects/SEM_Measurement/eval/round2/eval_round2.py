"""Round 2 · pre-registered evaluation (PREREG §8) on `round2_subset` (48 new shifted episodes).

- Policies designed by Claude (results/round2/designs/<arm>/rep<k>/<fold>/policy.py): `fit` with the fold's
  cross-fit data (the same ones the designer saw) and `act` on the held-out episodes,
  with images ONLY via Replay (ReplaySession) and the training-pair ensemble (subset_v1).
- References (already computed on all episodes, filtered to round2_subset): always_low, always_high,
  calibrated_rule@0.1, rule_policy@0.1, random_up@0.5 and random_matched@0.1 (seeds 0-19), oracle_view,
  high_gate@2/3 (designed after round 1, fixed here in advance) and the frozen agent (Sonnet ×3).
- Metric: utility@0.1 macro per specimen. Design k of an arm = its 3 folds (rep k).

Usage: python eval/round2/eval_round2.py [--subset round2_subset] [--designs DIR] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval.ds_common import DS, TILE_COST_UNIT, load_episodes, make_loader, pair_for, session, tile_label  # noqa: E402
from eval.ds_policies import utility  # noqa: E402
from eval.round2.design_policy import CONFIG, OUT as DESIGNS, fold_data  # noqa: E402
from eval.rule_policy import TOL_PP  # noqa: E402
from seg.common import ROOT, SPECIMENS, Ensemble  # noqa: E402
from eval.round2.sandbox_runner import public_episode  # noqa: E402

LAM = 0.1


def run_design(policy_path, held, test_eps, loader, ens):
    ns = {}
    exec(compile(policy_path.read_text(encoding="utf-8"), str(policy_path), "exec"), ns)
    state = ns["fit"](fold_data(held))
    recs = []
    for e in test_eps:
        s = session(e, loader, CONFIG, pair_for(held), ensemble=ens)
        s.request_view("bse_low"); s.segment("bse_low")

        def observe(v, s=s):
            if v not in s.available_views:
                raise ValueError(f"view {v} not available")
            if v not in s.requested:
                s.request_view(v)
            r = s.segment(v)
            return {k: float(r[k]) for k in ("fraction", "fraction_std", "fraction_soft", "uncertain_px")}
        pe = public_episode({**e, "specimen_state": e["specimen"],
                             "condition_seen_by_segmenter": e["sem"] == "Helios NanoLab" and e["kv"] == 10000,
                             "lam": LAM, "views": {v: {"cost_units": s.available_views[v] / TILE_COST_UNIT}
                                                   for v in e["views"]}})
        d = ns["act"](state, pe, observe)
        dec = (s.decide("accept", float(d["fraction"])) if d["action"] == "accept" else s.decide("abstain"))
        ref = float(tile_label(e).mean())  # score after deciding
        acc = dec["action"] == "accept"
        recs.append({"roi": e["roi"], "specimen": held, "sem": e["sem"], "kv": e["kv"], "accepted": acc,
                     "error_pp": abs(dec["fraction"] - ref) * 100 if acc else None, "cost_proxy": dec["cost"],
                     "views": ";".join(s.requested), "utility@0.1": utility(dec, ref, LAM)})
    return recs


def metrics(df):
    per = df.groupby("specimen")
    acc = df[df.accepted]
    return {"utility@0.1": float(per["utility@0.1"].mean().mean()),
            "coverage": float(per.accepted.mean().mean()),
            "wrong_stop_rate": float(per.apply(lambda x: (x.error_pp > TOL_PP).mean()).mean()),
            "mae_accepted_pp": float(acc.groupby("specimen").error_pp.mean().mean()) if len(acc) else None,
            "cost_units": float(per.cost_proxy.mean().mean()) / TILE_COST_UNIT, "n": int(len(df))}


def spread(ms):
    keys = [k for k in ms[0] if isinstance(ms[0][k], float)]
    return {k: {"mean": float(np.mean([m[k] for m in ms if m[k] is not None])),
                "min": float(np.min([m[k] for m in ms if m[k] is not None])),
                "max": float(np.max([m[k] for m in ms if m[k] is not None]))} for k in keys} | {"n_runs": len(ms)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="round2_subset")
    ap.add_argument("--designs", default=str(DESIGNS))
    ap.add_argument("--out", default=str(ROOT / "results/round2"))
    a = ap.parse_args()
    eps = [e for e in load_episodes(False) if e[a.subset]]
    rois = {e["roi"] for e in eps}
    loader = make_loader(eps)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = {"subset": a.subset, "config": CONFIG, "lambda": LAM, "policies": {}}

    # ---- policies designed by Claude
    ens_cache, design_recs = {}, []
    for pp in sorted(Path(a.designs).glob("*/rep*/*/policy.py")):
        arm, rep, held = pp.parts[-4], pp.parts[-3], pp.parts[-2]
        k = tuple(pair_for(held))
        if k not in ens_cache:
            ens_cache[k] = Ensemble(CONFIG, list(k)); ens_cache[k].batched = True
        test = [e for e in eps if e["specimen"] == held]
        for r in run_design(pp, held, test, loader, ens_cache[k]):
            design_recs.append({"policy": f"claude_design_{arm}", "run": rep, **r})
    if design_recs:
        dd = pd.DataFrame(design_recs)
        dd.to_csv(out / f"design_episode_results__{a.subset}.csv", index=False)
        for pol, g in dd.groupby("policy"):
            runs = [metrics(gr) for _, gr in g.groupby("run") if gr.specimen.nunique() == len(SPECIMENS)]
            res["policies"][pol] = spread(runs) if runs else None
            res["policies"][pol + "__per_run"] = {run: metrics(gr) for run, gr in g.groupby("run")}

    # ---- already-computed references (no LLM)
    er = pd.read_csv(DS / CONFIG / "episode_results.csv")
    er = er[er.roi.isin(rois)]
    for pol in ("always_low", "always_high", "calibrated_rule@0.1", "rule_policy@0.1", "oracle_view",
                "training_mean", "random_up@0.5", "random_matched@0.1"):
        g = er[er.policy == pol]
        if g.seed.notna().any():
            res["policies"][pol] = spread([metrics(gs) for _, gs in g.groupby("seed")])
        else:
            res["policies"][pol] = metrics(g)
    ph = pd.read_csv(DS / CONFIG / "posthoc/episode_results.csv")
    ph = ph[ph.roi.isin(rois) & (ph.policy == "high_gate@0.67")]
    res["policies"]["high_gate@2/3 (designed after round 1; fixed before round 2)"] = metrics(ph)

    # ---- frozen agent (Sonnet ×3) if it exists
    adir = ROOT / "results/agent" / CONFIG / ("round2" if a.subset == "round2_subset" else "test") / \
        "claude-sonnet-5-5__lam0.1__full"
    runs = []
    for f in sorted(adir.glob("rep*.jsonl")):
        recs = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        recs = [r for r in recs if r["roi"] in rois]
        if len(recs) == len(rois):
            runs.append(metrics(pd.DataFrame([{
                "specimen": r["specimen"], "accepted": r["decision"]["action"] == "accept", "error_pp": r["error_pp"],
                "cost_proxy": r["decision"]["cost"], "utility@0.1": r["utility@0.1"]} for r in recs])))
    if runs:
        res["policies"]["agent_v1_frozen_sonnet"] = spread(runs)

    (out / f"summary__{a.subset}.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    lines = [f"# Round 2 · {a.subset} · {CONFIG} · U@0.1 macro per specimen", "",
             "| policy | U@0.1 | coverage | wrong stops | cost (C) |", "|---|---:|---:|---:|---:|"]
    for pol, m in res["policies"].items():
        if m is None or pol.endswith("__per_run"):
            continue
        g = (lambda k: m[k]["mean"] if isinstance(m.get(k), dict) else m.get(k))
        rng = f" [{m['utility@0.1']['min']:+.2f}, {m['utility@0.1']['max']:+.2f}]" if isinstance(m.get("utility@0.1"), dict) else ""
        lines.append(f"| {pol} | {g('utility@0.1'):+.2f}{rng} | {g('coverage'):.2f} | {g('wrong_stop_rate'):.0%} | {g('cost_units'):.2f} |")
    (out / f"summary__{a.subset}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
