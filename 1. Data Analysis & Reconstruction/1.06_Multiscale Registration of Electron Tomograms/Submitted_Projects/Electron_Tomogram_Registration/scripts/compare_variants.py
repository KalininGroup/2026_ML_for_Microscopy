"""Compare joint-fit variants on the real data and on the synthetic benchmark.

For each variant: labels on IsoNet, restart spread, worst cross-reconstruction disagreement
(the variant's own IsoNet vs raw / deconvolved placements), true error on the synthetic
tomograms with known pose, and run time.

    python scripts/compare_variants.py --out results/variants
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from hackathon_alignment.align import corner_distance

HIGH_SHAPE = (68, 552, 552)
NM = 4.0  # medium-mag voxel
VARIANTS = {  # name: (folder pattern with {set}, benchmark folder(s))
    "previous (MIND + NGF)": ("results/joint_mind_ngf_{set}", "results/benchmark/shard*"),
    "+ wedge": ("results/v2_wedge_{set}", "results/v2_wedge_bench"),
    "+ multistart": ("results/v2_multistart_{set}", "results/v2_multistart_bench"),
    "+ wedge + multistart": ("results/v2_wedge_multistart_{set}", "results/v2_wedge_multistart_bench"),
    "+ outside penalty": ("results/v3_outside_{set}", "results/v3_outside_bench/shard*"),
    "+ depth profile 0.5": ("results/improvements/profile_{set}", "results/improvements/profile_bench/shard*"),
    "+ partial outside 0.25": ("results/improvements/partial25_{set}", "results/improvements/partial25_bench/shard*"),
    "+ partial outside 0.5 (final before patch NCC)": ("results/joint_prepatch_{set}", "results/improvements/partial50_bench/shard*"),
    "+ affine polish 2%": ("results/improvements/affine_{set}", "results/improvements/affine_bench/shard*"),
    "+ learned channel (on outside 0.5)": ("results/learned_fusion_{set}", "results/learned_fusion_bench/shard*"),
    # depth-bottleneck variants, each on top of the final pipeline (workflow depth-ideas.yml)
    "+ multi-slab 2.5D": ("results/depth_ideas/slab_{set}", "results/depth_ideas/slab_bench/shard*"),
    "+ physics transfer": ("results/depth_ideas/physics_{set}", "results/depth_ideas/physics_bench/shard*"),
    "+ 3D MIND": ("results/depth_ideas/mind3d_{set}", "results/depth_ideas/mind3d_bench/shard*"),
    "+ specimen mask": ("results/depth_ideas/specimen_{set}", "results/depth_ideas/specimen_bench/shard*"),
    "final: + patch-robust NCC": ("results/joint_final_{set}", "results/depth_ideas/patch_bench/shard*"),
}


def ts(name: str) -> str:
    m = re.search(r"ts_(\d+)", name)
    return m.group(1) if m else name


def load(path: str) -> dict:
    return {ts(k): v for k, v in json.loads((Path(path) / "results.json").read_text()).items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--only", nargs="+", help="compare only these variants (names as in VARIANTS)")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows, per_tomo = [], []
    for vname, (pat, bench) in VARIANTS.items():
        if args.only and vname not in args.only:
            continue
        if not all((Path(pat.format(set=s)) / "results.json").exists() for s in ("isonet", "raw", "deconv")):
            print(f"skipping {vname}: results missing")
            continue
        iso, raw, dec = (load(pat.format(set=s)) for s in ("isonet", "raw", "deconv"))
        labels = pd.Series({k: v["reliability"] for k, v in iso.items()})
        cross, stab = {}, {}
        for k, r in iso.items():
            M = np.asarray(r["matrix"])
            cross[k] = NM * max(corner_distance(M, np.asarray(o[k]["matrix"]), HIGH_SHAPE) for o in (raw, dec) if k in o)
            stab[k] = r["stability_median_nm"]
            per_tomo.append({"variant": vname, "ts": k, "label": r["reliability"], "ncc": r["ncc"],
                             "margin_z": r["extra"]["candidate_margin"], "stability_nm": stab[k],
                             "cross_rec_nm": cross[k], "seconds": r.get("seconds")})
        cross, stab = pd.Series(cross), pd.Series(stab)
        b = {}
        for d in sorted(Path().glob(bench)):
            b |= json.loads((d / "results.json").read_text())
        nul = {k: v for k, v in b.items() if k.startswith("null_")}
        b = {k: v for k, v in b.items() if k.startswith("bench_")}
        err = pd.Series({k: v["vs_reference_nm"] for k, v in b.items()})
        blab = pd.Series({k: v["reliability"] for k, v in b.items()})
        row = {
            "variant": vname,
            "labels (rel/unc/unrel)": "/".join(str(int((labels == x).sum())) for x in ("reliable", "uncertain", "unreliable")),
            "reliable cross-rec median nm": cross[labels == "reliable"].median(),
            "reliable cross-rec max nm": cross[labels == "reliable"].max(),
            "placed 12 cross-rec median nm": cross.drop(["006", "008"], errors="ignore").median(),
            "uncertain-4 stability median nm": stab[["001", "002", "005", "010"]].median(),
            "raw labels": "/".join(str(int(sum(v["reliability"] == x for v in raw.values()))) for x in ("reliable", "uncertain", "unreliable")),
            "deconv labels": "/".join(str(int(sum(v["reliability"] == x for v in dec.values()))) for x in ("reliable", "uncertain", "unreliable")),
            "synthetic within 4 nm": f"{int((err <= NM).sum())}/{len(err)}",
            "synthetic median error nm": err.median(),
            "synthetic reliable max error nm": err[blab == "reliable"].max(),
            "synthetic labels (rel/unc/unrel)": "/".join(str(int((blab == x).sum())) for x in ("reliable", "uncertain", "unreliable")),
            "null labels (rel/unc/unrel)": ("/".join(str(int(sum(v["reliability"] == x for v in nul.values())))
                                                     for x in ("reliable", "uncertain", "unreliable")) if nul else "not run"),
            "minutes per tomogram": np.mean([v.get("seconds", np.nan) for v in iso.values()]) / 60,
        }
        rows.append(row)
    df = pd.DataFrame(rows).set_index("variant")
    pt = pd.DataFrame(per_tomo)
    df.to_csv(out / "variant_comparison.csv", float_format="%.2f")
    pt.to_csv(out / "variant_per_tomogram.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 250)
    print(df.T.to_string(float_format=lambda v: f"{v:.2f}"))
    print()
    print(pt.pivot(index="ts", columns="variant", values="cross_rec_nm").round(1).to_string())
    print()
    print(pt.pivot(index="ts", columns="variant", values="label").to_string())
    print()
    print(pt.pivot(index="ts", columns="variant", values="stability_nm").round(1).to_string())


if __name__ == "__main__":
    main()
