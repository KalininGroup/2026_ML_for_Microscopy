"""v1.1 physics oracle on DEV TOAT cases (offline, local ppafm only, no API calls).

  python scripts/oracle_toat_dev.py [--modes lj es] [--skip-sites]

A. Rank the true structure against triphenylene, TOAT without halogens and the agent's own dev answer
   (night_A1_dev_v23), with LJ-only and with electrostatics (v1.0 default: Gasteiger point charges,
   monopole tip q = -0.05), NCC at 3 tip heights.
B. Per-site side-group table for TOAT-Cl-2Br dev: each edge site (para to N) varied over H/Cl/Br/CH3/OH with
   the other sites kept at the reference groups; best group and "wins at N of 3 heights".
Simulations are cached per (molecule, mode) in results/v1.1/sims/. Only dev cases (checked against the split).
-> results/v1.1/oracle_dev_toat.csv, sites_toat_cl_2br_dev.csv, oracle_dev_toat.md
"""
from __future__ import annotations

import argparse, csv, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from hrafm import simulate, evaluate as E                  # noqa: E402
from hrafm.analysis import match_score                     # noqa: E402
from hrafm.rank import DEFAULT_HEIGHTS                     # noqa: E402

OUT = ROOT / "results/v1.1"
DEV_CASES = ["TOAT_exp-182", "TOAT_exp-183", "TOAT-Cl-2Br-412", "TOAT-Cl-2Br-415"]
TOAT = "O=C1c2cccc3c2N2c4c1cccc4C(=O)c1cccc(C3=O)c12"
TRIPHENYLENE = "c1ccc2c(c1)c1ccccc1c1ccccc21"
SITE_TEMPLATE = "O=C1c2cc{A}cc3c2N2c4c1cc{B}cc4C(=O)c1cc{C}cc(C3=O)c12"   # A: Cl site, B/C: Br sites
SITE_REF = {"A": "Cl", "B": "Br", "C": "Br"}
GROUPS = {"H": "", "Cl": "(Cl)", "Br": "(Br)", "CH3": "(C)", "OH": "(O)"}
MODES = {"lj": {"electrostatics": False}, "es": {"electrostatics": True}}   # es = v1.0 default
ALL_MODES = list(MODES) + ["dft"]   # dft = DFT geometry + ESP charges incl. halogen extra points (scripts/dft_es.py)


def dev_cases() -> dict[str, dict]:
    rows = {r["case_id"]: r for r in csv.DictReader(open(ROOT / "references/benchmark_cases.csv"))}
    for c in DEV_CASES:
        if rows[c]["split"] != "dev":
            raise SystemExit(f"{c} is not a dev case")
    return {c: rows[c] for c in DEV_CASES}


def sims_for(smi: str, mode: str) -> dict[float, np.ndarray]:
    key = E.key(E.mol(smi))[:14]
    f = OUT / "sims" / f"{key}_{mode}.npz"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        if mode == "dft":
            import dft_es
            st = dft_es.simulate(smi, OUT / "sims" / f"work_{key}_{mode}", heights=DEFAULT_HEIGHTS)
        else:
            st = simulate.simulate_smiles(smi, OUT / "sims" / f"work_{key}_{mode}", heights=DEFAULT_HEIGHTS,
                                          **MODES[mode])
        np.savez(f, **{str(h): v for h, v in st.items()})
    with np.load(f) as z:
        return {float(h): z[h] for h in z.files}


def ncc_by_height(img, dx, radii, smi, mode) -> dict[float, float]:
    return {h: match_score(img, s, dx, sim_filter=radii)["score"] for h, s in sims_for(smi, mode).items()}


def site_smiles(groups: dict[str, str]) -> str:
    return E.Chem.MolToSmiles(E.Chem.MolFromSmiles(SITE_TEMPLATE.format(**{k: GROUPS[v] for k, v in groups.items()})))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=ALL_MODES)
    ap.add_argument("--skip-sites", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the output files (keeps the baseline outputs)")
    a = ap.parse_args()
    from final_report import _image, _dxmap
    cases, dxmap = dev_cases(), _dxmap()
    agent = {json.loads(l)["case_id"]: json.loads(l)["candidates"][0]["smiles"]
             for l in (ROOT / "results/eval/night_A1_dev_v23/predictions.jsonl").read_text().splitlines() if l}

    # ---- A. oracle ----
    rows = []
    for cid, c in cases.items():
        img, dx, radii = _image(c, dxmap)
        truth = c["ref_smiles"].split("|")[0]
        cands = {"truth": truth, "triphenylene": TRIPHENYLENE, "TOAT (no halogens)": TOAT,
                 "agent dev answer": agent.get(cid)}
        for mode in a.modes:
            scores, seen = {}, {}
            for name, smi in cands.items():
                if not smi:
                    continue
                k = E.key(E.mol(smi))
                if k in seen:                                  # same molecule as an earlier candidate
                    continue
                try:
                    per = ncc_by_height(img, dx, radii, smi, mode)
                except KeyError:                               # dft mode: no DFT charges for this candidate
                    print(f"  skip {name} in {mode}: no DFT charges")
                    continue
                seen[k] = name
                scores[name] = per
                rows.append({"case_id": cid, "mode": mode, "candidate": name, "smiles": smi,
                             **{f"ncc_{h}": round(v, 4) for h, v in per.items()}, "ncc_best": round(max(per.values()), 4)})
            best = {n: max(v.values()) for n, v in scores.items()}
            order = sorted(best, key=best.get, reverse=True)
            for r in rows:
                if r["case_id"] == cid and r["mode"] == mode:
                    r["rank"] = order.index(r["candidate"]) + 1
            print(f"{cid:16s} {mode:3s} " + "  ".join(f"{n}={best[n]:.3f}" for n in order))
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"oracle_dev_toat{a.tag}.csv", index=False)

    # ---- B. per-site side groups, TOAT-Cl-2Br dev ----
    site_rows = []
    if not a.skip_sites:
        for cid in [c for c in cases if c.startswith("TOAT-Cl-2Br")]:
            img, dx, radii = _image(cases[cid], dxmap)
            for mode in a.modes:
                for site in ("A", "B"):              # C is the mirror image of B: same molecule, same score
                    per_g = {}
                    for g in GROUPS:
                        smi = site_smiles({**SITE_REF, site: g})
                        per_g[g] = ncc_by_height(img, dx, radii, smi, mode)
                    hs = sorted(next(iter(per_g.values())))
                    best_g = max(per_g, key=lambda g: max(per_g[g].values()))
                    wins = sum(max(per_g, key=lambda g: per_g[g][h]) == best_g for h in hs)
                    site_rows.append({"case_id": cid, "mode": mode,
                                      "site": {"A": "A (ref Cl)", "B": "B/C (ref Br, mirror-equivalent)"}[site],
                                      "reference": SITE_REF[site], "best_group": best_g,
                                      "wins_heights": f"{wins}/{len(hs)}",
                                      "correct": best_g == SITE_REF[site],
                                      **{f"ncc_{g}": round(max(v.values()), 4) for g, v in per_g.items()}})
                    print(f"{cid} {mode} site {site}: best {best_g} ({wins}/{len(hs)} heights), ref {SITE_REF[site]}")
        pd.DataFrame(site_rows).to_csv(OUT / f"sites_toat_cl_2br_dev{a.tag}.csv", index=False)

    # ---- markdown ----
    L = ["# v1.1 physics oracle on dev TOAT cases (no API calls, dev only)", "",
         "NCC = best normalised cross-correlation over rotation/mirror, matched Å scale; best of 3 tip heights "
         "(6.9/7.2/7.6 Å). `es` = v1.0 default (Gasteiger point charges, monopole tip q = -0.05 e); `lj` = LJ only. `dft` = DFT geometry + "
         "B3LYP/def2-SVP ESP charges incl. halogen sigma-hole extra points (charge-only), same tip.", "",
         "| case | mode | truth | triphenylene | TOAT (no halogens) | agent dev answer | truth rank |", "|---|---|---|---|---|---|---|"]
    for (cid, mode), g in df.groupby(["case_id", "mode"], sort=False):
        b = dict(zip(g.candidate, g.ncc_best)); r = int(g[g.candidate == "truth"]["rank"].iloc[0])
        f = lambda n: f"{b[n]:.3f}" if n in b else "(duplicate or no DFT)"
        L.append(f"| {cid} | {mode} | {b['truth']:.3f} | {f('triphenylene')} | {f('TOAT (no halogens)')} | "
                 f"{f('agent dev answer')} | {r} of {len(g)} |")
    if site_rows:
        L += ["", "## Per-site side groups, TOAT-Cl-2Br dev (other sites at the reference groups)", "",
              "| case | mode | site | ref | best | wins at heights | " + " | ".join(f"NCC {g}" for g in GROUPS) + " |",
              "|---|---|---|---|---|---|" + "---|" * len(GROUPS)]
        for r in site_rows:
            L.append(f"| {r['case_id']} | {r['mode']} | {r['site']} | {r['reference']} | {r['best_group']} | "
                     f"{r['wins_heights']} | " + " | ".join(f"{r[f'ncc_{g}']:.3f}" for g in GROUPS) + " |")
    (OUT / f"oracle_dev_toat{a.tag}.md").write_text("\n".join(L) + "\n")
    print(f"-> {OUT.relative_to(ROOT)}/oracle_dev_toat{a.tag}.md")


if __name__ == "__main__":
    main()
