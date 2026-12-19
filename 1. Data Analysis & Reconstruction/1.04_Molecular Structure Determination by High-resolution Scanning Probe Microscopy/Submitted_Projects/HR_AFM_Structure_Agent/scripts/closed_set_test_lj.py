"""Closed-set physics-only on the 30 exact TEST cases, LJ-only (v1.1). POST-HOC: the LJ-only choice was made on dev
(results/v1.1/closed_set_dev.md); this script is a one-shot report on test, nothing is tuned here. No API calls.

  python scripts/closed_set_test_lj.py

Same cases, candidates and method as the v1.0 physics-only baseline in results/final (final_report.
physics_closed_baseline): candidates = the 3 test molecules, score = match_score (NCC) at the best of the 3 tip
heights, top-1 = argmax. Only change: ppafm without electrostatics. The v1.0 (es) row is recomputed from the
cached results/final sims as a reproduction check (expected 23/30).
-> results/v1.1/closed_set_test_lj.{md,csv}
"""
from __future__ import annotations

import csv, json, sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from hrafm import evaluate as E                                    # noqa: E402
from hrafm.analysis import match_score                             # noqa: E402
from oracle_toat_dev import sims_for, OUT                          # noqa: E402  (LJ sim cache, results/v1.1/sims)
import final_report as F                                           # noqa: E402

MOLS = ["H2Pc", "TOAT", "TOAT-Cl-2Br"]


def lj_closed(cases: list[dict]) -> dict[str, dict]:
    refs = {}
    for c in cases:
        smi = c["ref_smiles"].split("|")[0]
        refs.setdefault(E.key(E.mol(smi)), smi)
    sims = {smi: sims_for(smi, "lj") for smi in refs.values()}
    dxmap, out = F._dxmap(), {}
    for c in cases:
        img, dx, radii = F._image(c, dxmap)
        sc = {smi: max(match_score(img, v, dx, sim_filter=radii)["score"] for v in st.values())
              for smi, st in sims.items()}
        order = sorted(sc, key=sc.get, reverse=True)
        out[c["case_id"]] = {"pred": order[0], "correct": F._correct(order[0], c["ref_smiles"]),
                             "margin": sc[order[0]] - sc[order[1]]}
    return out


def main():
    ex_ids = set(pd.read_csv(F.EVAL / F.TEST_RUN / "per_case.csv").query("kind == 'exact'").case_id)
    cases = [c for c in csv.DictReader(open(F.CASES)) if c["case_id"] in ex_ids]
    assert len(cases) == 30 and all(c["split"] == "test" for c in cases), len(cases)
    es = F.physics_closed_baseline(cases)          # v1.0, cached sims
    lj = lj_closed(cases)
    v10 = json.loads((F.OUT / "baselines.json").read_text())["physics_closed"]
    rows = [{"case_id": c["case_id"], "molecule": F.molecule(c["case_id"]),
             "v10_published_correct": v10[c["case_id"]]["correct"], "es_correct": es[c["case_id"]]["correct"],
             "lj_correct": lj[c["case_id"]]["correct"], "lj_margin": round(lj[c["case_id"]]["margin"], 4),
             "lj_pred": E.key(E.mol(lj[c["case_id"]]["pred"]))[:14]} for c in cases]
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "closed_set_test_lj.csv", index=False)

    def cell(g, col):
        k, n = int(g[col].sum()), len(g)
        lo, hi = E.clopper_pearson(k, n)
        return f"{k}/{n} ({lo:.0%}–{hi:.0%})"
    L = ["# Closed-set physics-only on the 30 exact TEST cases: v1.0 (electrostatics) vs v1.1 (LJ-only)", "",
         "**Label: post-hoc (v1.1).** LJ-only was chosen on dev (closed_set_dev.md) after the v1.0 test results "
         "were known; this is one evaluation of that choice on test, nothing tuned on test. No API calls.", "",
         "Same cases (night_A2_cases.csv, exact), candidates (the 3 test molecules) and method (match_score NCC, "
         "best of 3 tip heights) as the v1.0 physics-only baseline in results/final. CIs: Clopper-Pearson 95 %.", "",
         "| molecule | n | v1.0 published | v1.0 recomputed | v1.1 LJ-only | changed cases (v1.0 -> LJ) |",
         "|---|---|---|---|---|---|"]
    for m in MOLS + ["all"]:
        g = df if m == "all" else df[df.molecule == m]
        ch = g[g.es_correct != g.lj_correct]
        chs = ", ".join(f"{r.case_id} {'✗→✓' if r.lj_correct else '✓→✗'}" for r in ch.itertuples()) or "–"
        L.append(f"| {m} | {len(g)} | {cell(g, 'v10_published_correct')} | {cell(g, 'es_correct')} | "
                 f"{cell(g, 'lj_correct')} | {chs} |")
    L += ["", "Closed-set chance (expected) = 35 %. The closed-set prior is not available for unknown samples."]
    (OUT / "closed_set_test_lj.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
