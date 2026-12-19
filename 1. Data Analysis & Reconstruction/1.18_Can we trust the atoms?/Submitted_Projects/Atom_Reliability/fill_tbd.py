"""Fills every `TBD` of the final evaluation in SUMMARY.md, WRITEUP.md and VIDEO_SCRIPT.md from the tables of run_final.py.

    python fill_tbd.py RESULTS_DIR [DOCS_DIR]

RESULTS_DIR holds experimental_test/, ladder_test/ and wei_test/ as downloaded from results/entrega_final/.
Numbers are copied as they are, good or bad. Stops if a table is missing or a TBD is left (affiliations excepted)."""
import shutil
import sys
from pathlib import Path

import pandas as pd

RES = Path(sys.argv[1])
DOCS = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent
SETS = {"syn": "ladder_test", "exp": "experimental_test", "wei": "wei_test"}


def table(s, name):
    return pd.read_csv(RES / SETS[s] / f"table_{name}.csv")


def ours(s):
    t = table(s, "scores")
    return t[t.method == "ours"].iloc[0], t[t.method == "gaussian"].iloc[0]


def coverage(s):
    t = table(s, "coverage")
    return t[t.method == "ours"].sort_values("coverage").reset_index(drop=True)


def flags(s, flag):
    t = table(s, "flags")
    t = t[(t.checkable.astype(str) == "True") & (t.flag == flag)]
    if not len(t):
        return "none"
    return f"{t.correct.sum() / t.atoms.sum():.2%} of {int(t.atoms.sum())}"


def pct(v):
    return f"{v:.1%}"


S = {s: ours(s) for s in SETS}
C = {s: coverage(s) for s in SETS}
for s, c in C.items():
    if len(c) != 4:
        sys.exit(f"{s}: expected 4 coverage rows, found {len(c)}")

f1 = {s: f"{S[s][0].f1:.3f}" for s in SETS}
f1e = {s: f"{S[s][0].f1:.3f} / {S[s][0].error_px:.3f}" for s in SETS}
cov = {i: " | ".join(f"{pct(C[s].failure_rate[i])} / {pct(C[s].reliable_yield[i])}" for s in ("syn", "exp", "wei")) for i in range(4)}
ci = "; ".join(f"{n}: F1 {S[s][0].f1:.3f} ({S[s][0].f1_95ci}), gain over Gaussian {S[s][0].gain_vs_gaussian:+.3f} ({S[s][0].gain_95ci}), {int(S[s][0].scenes)} groups"
               for s, n in (("syn", "synthetic test"), ("exp", "experimental"), ("wei", "Wei")))

wei_dir = RES / SETS["wei"]
nm_txt = "not available"
if (wei_dir / "table_error_nm.csv").exists():
    nm = pd.read_csv(wei_dir / "table_error_nm.csv").set_index("method")
    nm_txt = "; ".join(f"{m}: median {nm.loc[m, '50%']:.4f} nm (quartiles {nm.loc[m, '25%']:.4f} to {nm.loc[m, '75%']:.4f}, {int(nm.loc[m, 'count'])} images)"
                       for m in ("raw", "gaussian", "ours") if m in nm.index)
strata_txt = "not available"
if (wei_dir / "table_strata.csv").exists():
    st = pd.read_csv(wei_dir / "table_strata.csv")
    st = st[st.method.isin(["gaussian", "ours"])]
    field = st.groupby("field").value.nunique().idxmin() if len(st) else None
    if field is not None:
        p = st[st.field == field].pivot_table(index="value", columns="method", values="f1")
        n = st[(st.field == field) & (st.method == "ours")].set_index("value").images
        strata_txt = f"by `{field}`, F1 Gaussian → ours: " + "; ".join(f"{v} ({int(n[v])} images) {r.gaussian:.3f} → {r.ours:.3f}" for v, r in p.iterrows()) + ". Full table: `table_strata.csv`"

fig = RES / SETS["exp"] / "figure.png"
if fig.exists():
    (DOCS / "figures").mkdir(exist_ok=True)
    shutil.copy(fig, DOCS / "figures" / "experimental_figure.png")
    for extra in ("figure_all.png",):
        if (RES / SETS["exp"] / extra).exists():
            shutil.copy(RES / SETS["exp"] / extra, DOCS / "figures" / "experimental_figure_all.png")

R = {
    "SUMMARY.md": [
        ("| **Final test:** synthetic, 4848 images | 0.956 | **0.993** | TBD |", f"| **Final test:** synthetic, 4848 images | 0.956 | 0.993 | {f1['syn']} |"),
        ("| **Final test:** 10 experimental images (raw image: 0.944) | 0.927 | 0.963 | TBD |", f"| **Final test:** 10 experimental images (raw image: 0.944) | 0.927 | 0.963 | {f1['exp']} |"),
        ("| **Final test:** Wei, 94 images | 0.583 | not measured | TBD |", f"| **Final test:** Wei, 94 images | 0.583 | not measured | {f1['wei']} |"),
    ],
    "WRITEUP.md": [
        ("*`TBD` marks numbers that come from the single final evaluation.*", "*Section 6 comes from the single final evaluation, run once with the method frozen.*"),
        ("| Synthetic test, 4848 images | 0.829 / 0.738 | 0.956 / 0.461 | TBD |", f"| Synthetic test, 4848 images | 0.829 / 0.738 | 0.956 / 0.461 | {f1e['syn']} |"),
        ("| 10 experimental images | 0.944 / 0.410 | 0.927 / 0.261 | TBD |", f"| 10 experimental images | 0.944 / 0.410 | 0.927 / 0.261 | {f1e['exp']} |"),
        ("| Wei, 94 images | 0.286 / 0.993 | 0.583 / 0.762 | TBD |", f"| Wei, 94 images | 0.286 / 0.993 | 0.583 / 0.762 | {f1e['wei']} |"),
        ("| 25 % | TBD | TBD | TBD |", f"| 25 % | {cov[0]} |"),
        ("| 50 % | TBD | TBD | TBD |", f"| 50 % | {cov[1]} |"),
        ("| 75 % | TBD | TBD | TBD |", f"| 75 % | {cov[2]} |"),
        ("| 100 % | TBD | TBD | TBD |", f"| 100 % | {cov[3]} |"),
        ("| Green | TBD | TBD | TBD |", "| Green | " + " | ".join(flags(s, "green") for s in ("syn", "exp", "wei")) + " |"),
        ("| Red | TBD | TBD | TBD |", "| Red | " + " | ".join(flags(s, "red") for s in ("syn", "exp", "wei")) + " |"),
        ("- Intervals by scene, and by group of repeated labels in Wei: TBD.", f"- Intervals by scene, and by group of repeated labels in Wei: {ci}."),
        ("- Wei by material, and error in nm per image (pixel sizes differ, so it is never averaged into one number): TBD.",
         f"- Wei error in nm, one value per image (pixel sizes differ, so it is never pooled): {nm_txt}. Wei {strata_txt}."),
        ("*Validation images; the version with experimental images is TBD.*",
         "*Validation images.* The same figure on the experimental images: `figures/experimental_figure.png` (all ten: `figures/experimental_figure_all.png`)."),
    ],
    "VIDEO_SCRIPT.md": [
        ("Final figure with the experimental images (`TBD`) and one line: F1 TBD", f"`figures/experimental_figure.png` and one line: F1 {f1['exp']} (Gaussian 0.927)"),
        ("On ten experimental images, the score is TBD.", f"On ten experimental images, the score is {f1['exp']}, against zero point nine two seven for the Gaussian blur."),
        ("Numbers marked `TBD` come from the final evaluation.", "Final numbers come from the single final evaluation."),
    ],
}

for name, pairs in R.items():
    p = DOCS / name
    t = p.read_text(encoding="utf8")
    for a, b in pairs:
        if a not in t:
            sys.exit(f"{name}: text not found: {a[:70]}")
        t = t.replace(a, b)
    left = [line for line in t.splitlines() if "TBD" in line and "Affiliations" not in line]
    if left:
        sys.exit(f"{name}: TBD left: {left}")
    p.write_text(t, encoding="utf8", newline="\n")
    print("filled", name)
print("F1 ours:", f1)
