"""Scan-or-wait decisions: Claude agent vs simple rules, on held-out programmes.

Rule parameters are tuned on programme A only (seeds 100-107). Evaluation uses held-out
programmes B, D and a new programme E with fresh seeds. Claude runs are cached in
results/04_claude_runs.json (use --llm to (re)run them; costs API credits).
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afmtwin import plotstyle as ps  # noqa: E402
from afmtwin.agent import Episode, run_claude, run_rule  # noqa: E402
from afmtwin.programme import heat_hold_cool, standard_programmes  # noqa: E402
from afmtwin.scan import ScanConfig  # noqa: E402
from afmtwin.truth import run_truth  # noqa: E402

FIG = ROOT / "figures"; RES = ROOT / "results"; DATA = ROOT / "data"
ps.apply()
FITS = pickle.load(open(DATA / "twin_fits.pkl", "rb"))
P = standard_programmes()
P["E"] = heat_hold_cool("E_mid_new", 25, 3.0, 20, 3.0, 5, 20)


class LightSession:
    def __init__(self, prog, seed):
        self.truth = run_truth(prog, seed=seed)
        self.cfg = ScanConfig()

    def input_signal(self, name):
        if name == "setpoint":
            return self.truth.programme.setpoint(self.truth.sensors["t"])
        return self.truth.sensors[name]


def episode(prog_key, seed):
    return Episode(LightSession(P[prog_key], seed), FITS["sensor"], FITS["input_model"])


RULES = {"immediate": [None], "fixed_wait": [0, 2, 4, 6, 8, 10, 12, 14, 16, 20],
         "twin_median": [2, 3, 3.5, 4, 4.5, 5, 6, 7], "twin_p90": [2.5, 3.5, 4, 4.5, 5, 6, 7, 8],
         "twin_mpc_cal": [3.9, 4.2, 4.5, 4.8, 5.2, 5.6]}   # MPC with a planning threshold tuned on A


def tune(seeds=range(100, 108)):
    best = {}
    table = {}
    for rule, params in RULES.items():
        for p in params:
            sc = [run_rule(episode("A", s), rule, p)["score"] for s in seeds]
            table[f"{rule}:{p}"] = float(np.mean(sc))
        best[rule] = max(params, key=lambda p: table[f"{rule}:{p}"])
        print(rule, "best param", best[rule], {k: round(v, 2) for k, v in table.items() if k.startswith(rule)}, flush=True)
    return best, table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="run the Claude agent (API cost)")
    ap.add_argument("--llm-seeds", type=int, default=3)
    ap.add_argument("--variants", default="basic,planner", help="Claude variants: basic (forecast tool) and/or planner (+evaluate_plan)")
    args = ap.parse_args()

    best, table = tune()
    eval_progs = ["B", "D", "E"]
    eval_seeds = list(range(200, 208))
    results = {k: {} for k in eval_progs}
    for k in eval_progs:
        for rule in list(RULES) + ["twin_mpc", "oracle"]:
            res = [run_rule(episode(k, s), rule, best.get(rule)) for s in eval_seeds]
            results[k][rule] = res
            print(k, rule, "mean score", np.mean([r["score"] for r in res]).round(2), flush=True)

    cache = RES / "04_claude_runs.json"
    claude = json.load(open(cache)) if cache.exists() else {}
    if args.llm:
        for variant in args.variants.split(","):
            for k in eval_progs:
                for s in eval_seeds[: args.llm_seeds]:
                    key = f"{variant}|{k}:{s}"
                    if key in claude:
                        continue
                    print(f"--- Claude ({variant}) on programme {k} seed {s}", flush=True)
                    score, usage, transcript = run_claude(episode(k, s), planner_tool=(variant == "planner"))
                    claude[key] = dict(score=score, usage=usage, transcript=transcript)
                    print(key, score, usage, flush=True)
                    json.dump(claude, open(cache, "w"), indent=1)

    # ---- comparison on the episodes Claude played (paired) ----
    paired = {}
    for key, v in claude.items():
        variant, ep_key = key.split("|")
        k, s = ep_key.split(":"); s = int(s)
        i = eval_seeds.index(s)
        paired.setdefault(ep_key, {rule: results[k][rule][i]["score"] for rule in results[k]})
        paired[ep_key][f"claude_{variant}"] = v["score"]["score"]
    summary = {
        "tuned_on_A": best, "tuning_table": table,
        "mean_score_rules": {k: {r: float(np.mean([x["score"] for x in v])) for r, v in d.items()} for k, d in results.items()},
        "mean_sharp_rules": {k: {r: float(np.mean([x["sharp"] for x in v])) for r, v in d.items()} for k, d in results.items()},
        "mean_wasted_rules": {k: {r: float(np.mean([x["wasted"] for x in v])) for r, v in d.items()} for k, d in results.items()},
        "paired_with_claude": paired,
        "claude_usage_total": {u: int(sum(v["usage"][u] for v in claude.values())) for u in ["input", "output", "cache_read", "cache_write", "turns"]} if claude else None,
        "claude_scores": {k: v["score"] for k, v in claude.items()},
    }
    json.dump(summary, open(RES / "04_agent_summary.json", "w"), indent=1)

    # ---- figure ----
    rules_order = ["immediate", "fixed_wait", "twin_median", "twin_p90", "twin_mpc", "twin_mpc_cal", "oracle"]
    labels = {"immediate": "scan at hold start", "fixed_wait": f"fixed wait {best['fixed_wait']} min",
              "twin_median": f"twin median < {best['twin_median']} nm", "twin_p90": f"twin p90 < {best['twin_p90']} nm",
              "twin_mpc": "twin MPC (literal 3.9 nm)", "twin_mpc_cal": f"twin MPC (plan < {best['twin_mpc_cal']} nm)",
              "oracle": "oracle (true drift)"}
    fam = {"immediate": ps.NEUTRAL, "fixed_wait": ps.NEUTRAL, "oracle": ps.TEXT2}
    fig, axs = plt.subplots(1, len(eval_progs), figsize=(11, 3.6), sharey=True)
    for ax, k in zip(axs, eval_progs):
        idx_paired = sorted({eval_seeds.index(int(key.split(":")[1])) for key in paired if key.startswith(k + ":")})
        if idx_paired:   # same episodes for every bar
            vals = [float(np.mean([results[k][r][i]["score"] for i in idx_paired])) for r in rules_order]
        else:
            vals = [summary["mean_score_rules"][k][r] for r in rules_order]
        cols = [fam.get(r, ps.SERIES[0]) for r in rules_order]
        names = [labels[r] for r in rules_order]
        for variant in ["basic", "planner"]:
            cl = [v[f"claude_{variant}"] for key, v in paired.items() if key.startswith(k + ":") and f"claude_{variant}" in v]
            if cl:
                vals.append(float(np.mean(cl))); cols.append(ps.SERIES[1])
                names.append("Claude: forecast tool" if variant == "basic" else "Claude: + plan tool")
        y = np.arange(len(vals))[::-1]
        ax.barh(y, vals, color=cols, height=0.7)
        ax.set_axisbelow(True); ax.axvline(0, color="#bdbdbd", lw=0.8)
        for yi, v in zip(y, vals):
            ax.text(v + (0.06 if v >= 0 else -0.06), yi, f"{v:.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=7)
        ax.set_yticks(y); ax.set_yticklabels(names, fontsize=7.5)
        ax.set_xlim(min(-0.4, min(vals) - 0.9), 3.9)
        ax.set_title(f"{P[k].name} (held out, n={len(idx_paired)})", fontsize=9)
        ax.set_xlabel("score", fontsize=8)
    fig.suptitle("When to scan? Score = sharp − 0.25·wasted − 0.05·min; rules tuned on programme A; same episodes for every bar", y=1.0, fontsize=9.5)
    fig.tight_layout(); fig.savefig(FIG / "fig15_agent_vs_rules.png"); plt.close(fig)
    print(json.dumps({k: v for k, v in summary.items() if k != "tuning_table"}, indent=1))


if __name__ == "__main__":
    main()
