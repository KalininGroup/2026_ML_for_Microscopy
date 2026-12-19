"""Every version against the ideal result on the 12 held-out regions (reads saved results only).

Two references per tolerance:
- ideal: all 12 regions accepted, none wrong, at the cost of one BSE-low image;
- oracle: the best a version could do with its own measurements if it knew the true error:
  it accepts a region if any view set is within tolerance, at the cheapest such view set,
  and abstains at once otherwise. The gap rule -> oracle is what the stop rule loses; the gap
  oracle -> ideal is what the measurement loses.
Stop rules: v1 and v2 use their own rules (results*/roi_results.csv); the ensembles use the
v4 decision layer at lambda = 0.01 (decision_v4.py; v3 run into results_v5/compare).
Usage: python compare_versions.py
"""
import json
from pathlib import Path

import pandas as pd

BASE = 419430.4  # mean cost of one BSE-low image over the 12 regions
TOLS = (5.0, 7.5, 10.0)
BL, SL, ALL4 = "bse_low", "bse_low+se_low", "bse_low+bse_high+se_low+se_high"
R4, R5, R6, R7, R8, R9, R10, R11, R12, R13, R14, R15 = (Path(f"results_v{i}") for i in (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15))
FINAL = "v5 pool of 25 (final)"

VERSIONS = [  # name, fixed per-view-set rows, stop-rule rows, kind
    ("v1, pre-registered", "results/heldout_viewset_table.csv", "results/roi_results.csv", "own"),
    ("v2, one run", "results_v2/heldout_viewset_table.csv", "results_v2/roi_results.csv", "own"),
    ("v2, 5-seed ensemble", R4 / "decision_v2_ensemble/fixed_viewset_rows_v2.csv", R4 / "decision_v2_ensemble/dp_policy_rows_v2.csv", "dp"),
    ("v3, 5-seed ensemble", R5 / "compare/decision_v3_ensemble/fixed_viewset_rows_v3.csv", R5 / "compare/decision_v3_ensemble/dp_policy_rows_v3.csv", "dp"),
    ("v4 A", R4 / "decision_v4A_ensemble/fixed_viewset_rows_v4A.csv", R4 / "decision_v4A_ensemble/dp_policy_rows_v4A.csv", "dp"),
    ("v4 B", R4 / "decision_v4B_ensemble/fixed_viewset_rows_v4B.csv", R4 / "decision_v4B_ensemble/dp_policy_rows_v4B.csv", "dp"),
    ("v4 C (v4's pick)", R4 / "decision_v4C_ensemble/fixed_viewset_rows_v4C.csv", R4 / "decision_v4C_ensemble/dp_policy_rows_v4C.csv", "dp"),
    ("v5 planned pick", R5 / "fixed_rows_selected.csv", R5 / "policy_rows_selected.csv", "sel"),
    ("v5 pool of 25 (final)", R5 / "pool/fixed_viewset_rows_v5pool.csv", R5 / "pool/dp_policy_rows_v5pool.csv", "dp"),
    ("v6: pool, then v4 B checked", None, R6 / "heldout_rows_v6.csv", "rule:pool -> B-check"),  # V6_PLAN.md
    ("v7: v4 B with 25 seeds", None, R7 / "heldout_rows_v7.csv", "rule:B-25"),  # V7_PLAN.md
    ("v7: pool with 25-seed B (45)", None, R7 / "heldout_rows_v7.csv", "rule:pool-45"),
    ("v7: pool, then 25-seed B checked", None, R7 / "heldout_rows_v7.csv", "rule:pool -> B25-check"),
    ("v8: pool, BatchNorm adapted (BN-16)", None, R8 / "heldout_rows_v8.csv", "rule:pool-BN-16"),  # V8_PLAN.md
    ("v9: pool, bias for 2 specimens (pool-k)", None, R9 / "heldout_rows_v9.csv", "rule:pool-k"),  # V9_PLAN.md
    ("v10: pool, soft fraction mean(p)", None, R10 / "heldout_rows_v10.csv", "rule:pool-soft"),  # V10_PLAN.md
    ("v11: v4 B, BatchNorm adapted (pick)", None, R11 / "heldout_rows_v11.csv", "rule:B-BN16"),  # V11_PLAN.md
    ("v11: pool with B shift-augmented", None, R11 / "heldout_rows_v11.csv", "rule:pool-Bshift"),
    ("v12: pool plus B shift-augmented (pick)", None, R12 / "heldout_rows_v12.csv", "rule:pool+Bshift"),  # V12_PLAN.md
    ("v13: pool, model-free RL stop rule (RL2)", None, R13 / "heldout_rows_v13.csv", "rule:pool-RL2"),  # V13_PLAN.md
    ("v14: pool+BN16, RL hybrid (not picked)", None, R14 / "heldout_rows_v14.csv", "rule:pool+BN16 | HYB"),  # V14_PLAN.md
    ("v15: RL with 10x training episodes (pick)", None, R15 / "heldout_rows_v15.csv", "rule:pool | RLx"),  # V15_PLAN.md
]
INSTRUMENTS = {"v4 B": "B", "v4 C (v4's pick)": "C", "v5 planned pick": "selected", "v5 pool of 25 (final)": "pool(B,C,D,E,F)"}


def fixed_table(path, costs):
    f = pd.read_csv(path)
    if "cost" not in f:  # v5 planned pick: same view-set costs as every ensemble
        f = f.merge(costs, on=["roi", "views"])
    f["err"] = f.error_pp.abs()
    return f[["roi", "views", "err", "cost"]]


def stop_rows(path, kind, tol):
    p = pd.read_csv(path)
    if kind == "own":
        p = p[p.policy == f"stop_abstain@{tol:g}"].rename(columns={"cost_proxy": "cost"})
    elif kind.startswith("rule:"):  # a v6-v8 rule (combine_v6/7/8.py rows)
        if "test" in p:  # v9 rows hold three tests; the table uses the v5 runs
            p = p[p.test == "main"]
        p = p[(p.rule == kind[5:]) & (p.tol == tol)].assign(cost=lambda d: d.cost_x * BASE)
    elif kind == "dp":
        p = p[(p.tol == tol) & (p.lam == 0.01)]
    else:
        p = p[p.tol == tol].assign(cost=lambda d: d.cost_x * BASE)
    assert len(p) == 12, (path, tol, len(p))
    acc = p[p.accepted.astype(bool)]
    return dict(accepted=len(acc), wrong=int((acc.error_pp.abs() > tol).sum()),
                mae_accepted_mean_over_regions=round(acc.error_pp.abs().mean(), 2) if len(acc) else None,
                cost_x=round(p.cost.mean() / BASE, 2))


def oracle(f, tol):
    ok = f[f.err <= tol].sort_values("cost").groupby("roi").head(1)
    cheapest = f[f.views == BL].set_index("roi").cost
    cost = cheapest.copy()
    cost[ok.roi.values] = ok.cost.values
    return dict(accepted=len(ok), cost_x=round(cost.mean() / BASE, 2))


def main():
    costs = pd.read_csv(R5 / "pool/fixed_viewset_rows_v5pool.csv")[["roi", "views", "cost"]]
    inst = json.loads((R5 / "combine_v5.json").read_text())["instrument_test"]
    out = {}
    for name, fx, st, kind in VERSIONS:
        if fx is None:  # v6-v8 rules: instrument test and fixed MAE from combine_v*.json; no oracle
            js = json.loads(st.with_name(st.name.replace("heldout_rows", "combine").replace(".csv", ".json")).read_text())
            js = js.get("main", js)  # v9: the v5-runs test
            rule, it = kind[5:], js["instrument_test"][kind[5:]]
            out[name] = dict(stop={f"{t:g}": stop_rows(st, kind, t) for t in TOLS},
                             other_microscopes={t: [it[t]["accepted"], it[t]["wrong_stops"]] for t in ("10", "5")})
            if rule in js.get("fixed_mae", {}):  # single ensembles have one estimate per view set
                fm = js["fixed_mae"][rule]
                out[name]["mae"] = dict(BL=fm[BL], **{"BL+SL": fm[SL]}, all4=fm[ALL4])
            continue
        f = fixed_table(fx, costs)
        assert f.roi.nunique() == 12 and len(f) == 96, (name, len(f))
        mae = f.groupby("views").err.mean()
        row = dict(mae={k: round(mae[v], 2) for k, v in (("BL", BL), ("BL+SL", SL), ("all4", ALL4))},
                   best_view_set=dict(views=mae.idxmin(), mae=round(mae.min(), 2)),
                   stop={f"{t:g}": stop_rows(st, kind, t) for t in TOLS},
                   oracle={f"{t:g}": oracle(f, t) for t in TOLS})
        if name in INSTRUMENTS:
            c = inst[INSTRUMENTS[name]]["crop"]
            row["other_microscopes"] = {t: [c[f"stop@{t}"]["accepted"], c[f"stop@{t}"]["wrong_stops"]] for t in ("10", "5")}
        out[name] = row
    (R5 / "compare").mkdir(exist_ok=True)
    (R5 / "compare/compare_versions.json").write_text(json.dumps(out, indent=1, default=float) + "\n")

    def aw(d):
        return f"{d['accepted']} / {d['wrong']}"
    lines = ["| Version | MAE: BSE low / + SE low / all four | 5 pp: accepted / wrong | 10 pp: accepted / wrong | Cost at 10 pp | Oracle accepts, 5 / 10 pp | Other microscopes, 10 / 5 pp |",
             "|---|---|---|---|---:|---|---|",
             "| **Ideal** | 0 / 0 / 0 | 12 / 0 | 12 / 0 | 1× | 12 / 12 | 125 / 0, 125 / 0 |"]
    for name, r in out.items():
        m = r.get("mae")
        om = r.get("other_microscopes")
        mtxt = f"{m['BL']:.1f} / {m['BL+SL']:.1f} / {m['all4']:.1f}" if m else "–"
        otxt = f"{r['oracle']['5']['accepted']} / {r['oracle']['10']['accepted']}" if "oracle" in r else "–"
        oms = f"{om['10'][0]} / {om['10'][1]}, {om['5'][0]} / {om['5'][1]}" if om else "not measured"
        lines.append(f"| {name} | {mtxt} | {aw(r['stop']['5'])} | {aw(r['stop']['10'])} "
                     f"| {r['stop']['10']['cost_x']:.1f}× | {otxt} | {oms} |")
    (R5 / "compare/compare_versions.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    figure(out)


def figure(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(out)[::-1]
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 6.9), sharey=True)
    for ax, t in zip(axs, ("5", "10")):
        for y, n in enumerate(names):
            st = out[n]["stop"][t]
            ok, wr = st["accepted"] - st["wrong"], st["wrong"]
            ax.barh(y, ok, color="#4a7f8c", height=0.6)
            ax.barh(y, wr, left=ok, color="#b5562f", height=0.6)
            if "oracle" in out[n]:
                ax.plot(out[n]["oracle"][t]["accepted"], y, marker="D", ms=6, mfc="white", mec="#333333", mew=1.2, ls="none")
            ax.text(12.6, y, f"{st['accepted']} / {wr}", va="center", fontsize=7.5)
        ax.axvline(12, color="#333333", ls="--", lw=1)
        ax.set_xlim(0, 15.5)
        ax.set_xticks([0, 3, 6, 9, 12])
        ax.set_title(f"tolerance {t} pp", fontsize=9)
        ax.text(12.6, len(names) - 0.4, "acc. / wrong", fontsize=6.5, color="#555555")
        ax.set_xlabel("regions accepted (of 12)", fontsize=8.5)
        ax.tick_params(labelsize=8)
        ax.grid(axis="x", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_yticks(range(len(names)), names)
    axs[0].get_yticklabels()[names.index(FINAL)].set_fontweight("bold")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#4a7f8c", label="accepted, within tolerance"), Patch(color="#b5562f", label="accepted, wrong"),
                        Line2D([], [], marker="D", ms=6, mfc="white", mec="#333333", ls="none", label="oracle (true error known)"),
                        Line2D([], [], color="#333333", ls="--", label="ideal (all 12)")],
               loc="lower center", ncol=4, fontsize=7.5, frameon=False)
    fig.suptitle("Every version against the ideal, 12 held-out regions", fontsize=9.5)
    om = {n: "{} / {}".format(*out[n]["other_microscopes"]["10"]) for n in out if "other_microscopes" in out[n]}
    fig.text(0.5, 0.085, f"Same specimen on other microscopes and voltages, 10 pp, accepted / wrong: v5 pool {om[FINAL]}; "
             f"v6 {om['v6: pool, then v4 B checked']}; v7: B-25 {om['v7: v4 B with 25 seeds']}, 45-model pool "
             f"{om['v7: pool with 25-seed B (45)']},\npool then B-25 {om['v7: pool, then 25-seed B checked']}; "
             f"v8 BN-16 {om['v8: pool, BatchNorm adapted (BN-16)']}; v9 pool-k {om['v9: pool, bias for 2 specimens (pool-k)']}; v10 soft {om['v10: pool, soft fraction mean(p)']};\nv11: B-BN16 {om['v11: v4 B, BatchNorm adapted (pick)']}, pool-Bshift {om['v11: pool with B shift-augmented']}; v12 pool+Bshift {om['v12: pool plus B shift-augmented (pick)']};\nv13 RL {om['v13: pool, model-free RL stop rule (RL2)']}; v14 BN16 hybrid {om['v14: pool+BN16, RL hybrid (not picked)']}; v15 RLx {om['v15: RL with 10x training episodes (pick)']}. v4 B: first runs; an identical rerun accepts 7 / 0 at 10 pp.",
             ha="center", va="center", fontsize=7, color="#444444")
    plt.tight_layout(rect=(0, 0.125, 1, 1))
    fig.savefig(R5 / "figures/versions_vs_ideal.png", dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
