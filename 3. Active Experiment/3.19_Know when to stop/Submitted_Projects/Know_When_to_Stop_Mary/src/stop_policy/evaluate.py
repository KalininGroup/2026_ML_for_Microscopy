"""Tables, correlations, CSV output and plots.

Scoring uses the official reliable_sem.benchmark.summarize (average within
each specimen, then across specimens). Nothing here uses torch.
"""

import numpy as np

from . import config as C
from .policy import pick_examples, policy_name, random_name


# ---------------- per-view errors and uncertainty signals ----------------
def _macro(values_by_specimen):
    return float(np.mean([np.mean(v) for v in values_by_specimen.values()]))


def view_errors(records, views=C.BSE_VIEWS + C.SE_VIEWS):
    """{view: (macro MAE pp, share within TOL)} from test records."""
    out = {}
    for v in views:
        rs = [r for r in records if r["view"] == v]
        by = {}
        for r in rs:
            by.setdefault(r["specimen"], []).append(r["err"])
        out[v] = (_macro(by), float(np.mean([r["err"] <= C.TOL for r in rs])))
    return out


def paired_table(records, group_keys=("held_out", "trained_on")):
    """One row per region (and per train/check pair for inner records) with bse_low and se_low side by side."""
    table = {}
    for r in records:
        key = tuple(r[k] for k in group_keys) + (r["roi"],)
        row = table.setdefault(key, {"specimen": r["specimen"], "roi": r["roi"], "true": r["true"],
                                     "trained_on": r["trained_on"]})
        row[r["view"]] = r["pred"]
        row[f"err_{r['view']}"] = r["err"]
        if r["view"] == "bse_low":
            row["spread"], row["amb"] = r["spread"], r["amb"]
    out = []
    for row in table.values():
        a, b = row["bse_low"] / 100, row["se_low"] / 100
        row["disagree"] = abs(a - b) * 100
        row["avg"] = (row["bse_low"] + row["se_low"]) / 2
        row["err_avg"] = abs(row["avg"] - row["true"])
        out.append(row)
    return out


def signal_correlations(paired):
    """Correlation of bse_low error with each candidate uncertainty signal."""
    err = np.array([p["err_bse_low"] for p in paired])
    sig = {"BSE-SE disagreement": [p["disagree"] for p in paired],
           "ensemble spread": [p["spread"] for p in paired],
           "ambiguous area": [p["amb"] for p in paired]}
    return {k: float(np.corrcoef(np.array(v), err)[0, 1]) for k, v in sig.items()}


def inner_summary(inner_records, thresholds=C.T_LIST):
    """Plain means over all inner (train A -> check B) region records.

    Used to justify, on training specimens only, that averaging bse_low and
    se_low and thresholding their disagreement is reasonable.
    """
    paired = paired_table(inner_records)
    s = {"n": len(paired),
         "mean_err": {k: float(np.mean([p[f"err_{k}"] for p in paired]))
                      for k in ("bse_low", "se_low", "bse_high", "se_high", "avg")},
         "corr_disagree_vs_err_bse_low": signal_correlations(paired)["BSE-SE disagreement"],
         "corr_disagree_vs_err_avg": float(np.corrcoef([p["disagree"] for p in paired],
                                                       [p["err_avg"] for p in paired])[0, 1]),
         "curve": []}
    for t in thresholds:
        acc = [p for p in paired if t is None or p["disagree"] <= t]
        s["curve"].append(dict(T=t, coverage=len(acc) / len(paired),
                               mae=float(np.mean([p["err_avg"] for p in acc])) if acc else None,
                               wrong_stops=sum(p["err_avg"] > C.TOL for p in acc)))
    return s


# ---------------- policy results ----------------
def _pct(x):
    return "n/a" if x is None else f"{x:.0%}"


def _num(x):
    return "  n/a" if x is None else f"{x:5.2f}"


def random_summary(S, fraction, n_seeds=C.N_SEEDS):
    """Distribution over seeds of the random-upgrade control at one budget."""
    ss = [S[random_name(fraction, s)] for s in range(n_seeds)]
    mae = [s["mae_pp"] for s in ss]
    ious = [s["iou"] for s in ss if s["iou"] is not None]
    return dict(mae_mean=float(np.mean(mae)), mae_min=float(np.min(mae)), mae_max=float(np.max(mae)),
                wrong_stop_all=float(np.mean([s["wrong_stop_fraction_of_all"] for s in ss])),
                iou=float(np.mean(ious)) if ious else None, cost=float(np.mean([s["cost_proxy"] for s in ss])))


def print_results(S, t_list=C.T_LIST, n_seeds=C.N_SEEDS, upgrade_fractions=C.UPGRADE_FRACTIONS):
    def line(name, s):
        print(f"{name:22s} MAE {_num(s['mae_pp'])} | IoU {_num(s['iou'])} | coverage {s['coverage']:4.0%} | "
              f"wrong-stop of accepted {_pct(s['wrong_stop_fraction_of_accepted']):>4s} | "
              f"of all {s['wrong_stop_fraction_of_all']:4.0%} | cost {s['cost_proxy']:,.0f}")

    print("=== RESULTS (official summarize: within metal, then across metals) ===")
    for p in ["training_mean", "always_low", "always_high"] + [policy_name(t) for t in t_list]:
        line(p, S[p])
    print(f"--- random upgrades to bse_high, {n_seeds} seeds per declared budget ---")
    for f in upgrade_fractions:
        r = random_summary(S, f, n_seeds)
        print(f"{'random_b' + str(round(f * 100)) + '%':22s} MAE mean {r['mae_mean']:5.2f} (min {r['mae_min']:.2f}, "
              f"max {r['mae_max']:.2f}) | IoU {_num(r['iou'])} | coverage 100% | "
              f"wrong-stop {r['wrong_stop_all']:.0%} | cost {r['cost']:,.0f}")


def print_per_specimen(S, t=C.T_HEADLINE):
    print(f"\n=== HEADLINE policy {policy_name(t)}: per metal ===")
    for m in S[policy_name(t)]["per_specimen"]:
        print(f"  {m['specimen']:11s} coverage {m['coverage']:.0%} | MAE accepted {_num(m['mae_pp'])}"
              f" | wrong stops of all {m['wrong_stop_fraction_of_all']:.0%}")


def print_trace(trace, t=C.T_HEADLINE):
    print(f"\n=== DECISION TRACE (T = {t} pp) ===")
    print(f"{'region':30s} {'bseL%':>6s} {'seL%':>6s} {'disag':>6s} {'decision':>8s} {'answer':>7s} {'true':>6s} {'err':>5s}")
    for r in trace:
        print(f"{r['roi']:30s} {r['bse_low_pct']:6.1f} {r['se_low_pct']:6.1f} {r['disagree_pp']:6.1f} "
              f"{r['decision']:>8s} {r['answer_pct']:7.1f} {r['true_pct']:6.1f} {r['error_pp']:5.1f}")


def plot_error_cost_coverage(S, t_list=C.T_LIST, t_headline=C.T_HEADLINE, n_seeds=C.N_SEEDS,
                             upgrade_fractions=C.UPGRADE_FRACTIONS, out_path=None):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for p, mk in [("training_mean", "s"), ("always_low", "o"), ("always_high", "^"), ("ours_accept_all", "*")]:
        ax[0].scatter(S[p]["cost_proxy"], S[p]["mae_pp"], marker=mk, s=90, label=p)
        ax[1].scatter(S[p]["coverage"], S[p]["mae_pp"], marker=mk, s=90, label=p)
    for k, f in enumerate(upgrade_fractions):
        mae = [S[random_name(f, s)]["mae_pp"] for s in range(n_seeds)]
        cost = S[random_name(f, 0)]["cost_proxy"]
        ax[0].scatter([cost] * n_seeds, mae, alpha=.25, c="tab:gray",
                      label=f"random upgrades, budgets {', '.join(f'{round(x * 100)}%' for x in upgrade_fractions)} "
                            f"({n_seeds} seeds each)" if k == 0 else None)
        ax[0].scatter(cost, np.mean(mae), marker="_", s=200, c="k")
    pts = [(t, S[policy_name(t)]["coverage"], S[policy_name(t)]["mae_pp"]) for t in t_list
           if S[policy_name(t)]["mae_pp"] is not None]
    ax[1].plot([p[1] for p in pts], [p[2] for p in pts], "k-o", label="ours (T = 3..15, all)")
    for t, cov, mae in pts:
        ax[1].annotate("all" if t is None else f"T={t}", (cov, mae), textcoords="offset points", xytext=(4, 4), fontsize=7)
    h = S[policy_name(t_headline)]
    ax[0].scatter(h["cost_proxy"], h["mae_pp"], marker="P", s=140, c="k", label=f"ours_T{t_headline} (accepted only)")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("mean acquisition proxy cost (log)")
    ax[0].set_ylabel("fraction MAE (pp)")
    ax[1].set_xlabel("accepted coverage")
    ax[1].set_ylabel("fraction MAE on accepted (pp)")
    for a in ax:
        a.axhline(C.TOL, ls="--", c="gray", lw=.8)
        a.legend(fontsize=7)
    fig.suptitle("Error-cost-coverage, three specimen-held-out folds")
    plt.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig


def print_examples(trace, tol=C.TOL):
    """Report-ready list of regions where the extra view helped, and where the policy failed."""
    titles = {"se_low_helped": "Extra view (se_low) HELPED: averaged answer better than bse_low alone",
              "se_low_hurt": "Extra view (se_low) HURT: averaged answer worse than bse_low alone",
              "caught_error": f"CAUGHT: bse_low alone was off by > {tol:g} pp and the policy abstained",
              "confident_wrong": f"CONFIDENT WRONG STOP: accepted but off by > {tol:g} pp",
              "needless_abstain": f"NEEDLESS ABSTAIN: abstained although within {tol:g} pp"}
    ex = pick_examples(trace, tol)
    for key, title in titles.items():
        print(f"\n--- {title} ({len(ex[key])}) ---")
        for t in ex[key]:
            print(f"  {t['roi']:30s} true {t['true_pct']:5.1f} | bse_low {t['bse_low_pct']:5.1f} "
                  f"(err {t['err_bse_low_pp']:4.1f}) | se_low {t['se_low_pct']:5.1f} (err {t['err_se_low_pp']:4.1f}) "
                  f"| answer err {t['error_pp']:4.1f} | disagree {t['disagree_pp']:4.1f} -> {t['decision']}")
    return ex
