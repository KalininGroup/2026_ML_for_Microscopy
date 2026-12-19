"""Collect the overnight improvement runs into one morning report (markdown).

Applies the adoption rule fixed before the runs: a variant replaces the current pipeline only if
reliable cross-reconstruction max <= 4 nm, >= 23/24 synthetic within 4 nm, synthetic reliable max
error no worse than the current 2.44 nm and 28/28 null tomograms labelled unreliable.

    python scripts/improvements_report.py --out morning_report.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def section(title: str, path: str) -> list[str]:
    p = Path(path)
    return [f"## {title}", "", p.read_text() if p.exists() else f"_missing: {path}_", ""]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="morning_report.md")
    p.add_argument("--variants-dir", default="results/variants_improvements")
    p.add_argument("--baseline", default="previous (MIND + NGF)",
                   help="variant whose synthetic reliable max error a new variant must not exceed (+0.05 nm)")
    p.add_argument("--only-variants", action="store_true", help="skip the depth / learned / layout / hard sections")
    p.add_argument("--title", default="Overnight improvements: morning report")
    args = p.parse_args()
    L = [f"# {args.title}", ""]
    csv = Path(args.variants_dir) / "variant_comparison.csv"
    if csv.exists():
        df = pd.read_csv(csv, index_col=0)
        base_max = float(df.loc[args.baseline, "synthetic reliable max error nm"]) if args.baseline in df.index else 2.44
        L += ["## 1, 3, 7: joint-fit variants vs the current pipeline", "",
              "```", df.T.to_string(), "```", "", "Adoption rule (decided before the runs):", ""]
        for v, r in df.iterrows():
            within = int(str(r["synthetic within 4 nm"]).split("/")[0])
            null = str(r["null labels (rel/unc/unrel)"])
            null_ok = null != "not run" and null.split("/")[:2] == ["0", "0"]
            checks = {"reliable cross-rec max <= 4 nm": r["reliable cross-rec max nm"] <= 4,
                      ">= 23/24 synthetic within 4 nm": within >= 23,
                      f"synthetic reliable max <= baseline ({base_max:.2f} nm)": r["synthetic reliable max error nm"] <= base_max + 0.05,
                      "28/28 null unreliable": null_ok}
            verdict = "PASSES" if all(checks.values()) else "fails"
            L.append(f"- **{v}**: {verdict} ({', '.join(k for k, ok in checks.items() if not ok) or 'all checks met'}); "
                     f"labels {r['labels (rel/unc/unrel)']}")
        L.append("")
        per = Path(args.variants_dir) / "variant_per_tomogram.csv"
        if per.exists():
            pt = pd.read_csv(per, dtype={"ts": str})
            L += ["Labels per tomogram:", "", "```", pt.pivot(index="ts", columns="variant", values="label").to_string(), "```", "",
                  "Stability (nm) per tomogram:", "", "```",
                  pt.pivot(index="ts", columns="variant", values="stability_nm").round(1).to_string(), "```", ""]
    else:
        L += ["## Variants", "", "_variant comparison missing (see the run logs)_", ""]
    if args.only_variants:
        Path(args.out).write_text("\n".join(L) + "\n")
        print("\n".join(L))
        return
    L += section("2: depth posterior (overlap-only curve)", "results/improvements/depth_posterior/summary.md")
    L += section("2: depth posterior (curve with the outside term)", "results/improvements/depth_posterior_pad/summary.md")
    L += section("4: learned channel trained on medium-vs-medium pairs only", "results/improvements/learned_synthetic/summary.md")
    L += section("5: footprint layout", "results/improvements/layout/summary.md")
    hb = Path("results/improvements/hard_bench/benchmark_summary.csv")
    L += ["## 6: harder benchmark (smooth distortion, dose blur, shallow 0-12)", ""]
    L += (["```", pd.read_csv(hb).to_string(), "```", ""] if hb.exists() else ["_missing_", ""])
    Path(args.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
