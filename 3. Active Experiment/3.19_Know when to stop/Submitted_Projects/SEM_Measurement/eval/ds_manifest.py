"""Domain-shift split (extension, pre-registered). Contains NO labels.

Episode = (region, instrument condition = SEM × kV, 512 tile of the central 1024 crop).
- The central 1024 crop is the same as the starter's (same registered frame → same position).
- 4 tiles per crop: t0 top-left, t1 top-right, t2 bottom-left, t3 bottom-right.
- Available views = the registered acquisitions of that condition: {bse,se,inlens}_{low,high}
  (ABS excluded: only 2 images). Cost = actual dwell of each image (µs) × 512².
- Only conditions with bse_low (mandatory initial view, as in the starter): 136 of 143.
- Strata: in_domain = Helios NanoLab @ 10 kV (the starter's conditions); shifted = the rest.
- llm_subset: for each (region, tile), ONE shifted condition chosen at random with seed 0
  → 48 episodes for the LLM agent (and to compare all policies on the same set).

Usage: python eval/ds_manifest.py  →  results/domain_shift/manifest.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TILE = 512
CROP = 1024
SEM_KEY = {"Helios NanoLab": "HeliosNL", "Helios G4 PFIB CXe": "HeliosPFIB", "VEGA3 XMH": "VEGA3",
           "Zeiss Gemini": "Zeiss"}
IN_DOMAIN = ("Helios NanoLab", 10000)


def build():
    idx = pd.read_csv(ROOT / "data/full/index.csv")
    idx = idx[idx.Detector != "ABS"]
    episodes = []
    for (region, sem, kv), g in idx.groupby(["region", "SEM", "Voltage"]):
        views = {f"{det.lower()}_{cat}": {"file_id": int(fid), "dwell_s": float(dw)}
                 for det, cat, fid, dw in zip(g["Detector"], g["Dwell Time cat"], g["file_id"], g["Dwell Time"])}
        if "bse_low" not in views:
            continue
        h, w = int(g.height.iloc[0]), int(g.width.iloc[0])
        top, left = (h - CROP) // 2, (w - CROP) // 2
        for k, (dy, dx) in enumerate([(0, 0), (0, TILE), (TILE, 0), (TILE, TILE)]):
            episodes.append({
                "roi": f"{region}__{SEM_KEY[sem]}__{kv // 1000}kV__t{k}",
                "region": region, "specimen": g.Sample.iloc[0], "kind": g.Kind.iloc[0],
                "etching": g.Etching.iloc[0], "sem": sem, "kv": int(kv), "tile": k,
                "stratum": "in_domain" if (sem, kv) == IN_DOMAIN else "shifted",
                "crop_yxhw": [top + dy, left + dx, TILE, TILE],
                "views": views,
            })
    rng = np.random.default_rng(0)
    df = pd.DataFrame(episodes)
    llm = set()
    for (region, tile), g in df[df.stratum == "shifted"].groupby(["region", "tile"]):
        conds = sorted(set(zip(g["sem"], g["kv"])))
        sem, kv = conds[int(rng.integers(len(conds)))]
        llm.add(g[(g["sem"] == sem) & (g["kv"] == kv)]["roi"].item())
    for e in episodes:
        e["llm_subset"] = e["roi"] in llm
    # Round 2 (pre-registered on 2026-12-16, PREREG §8): for each (region, tile), ONE shifted condition
    # different from the llm_subset one, at random with seed 2. Added afterwards; does not alter llm_subset.
    rng2 = np.random.default_rng(2)
    r2 = set()
    for (region, tile), g in df[(df.stratum == "shifted") & (~df["roi"].isin(llm))].groupby(["region", "tile"]):
        conds = sorted(set(zip(g["sem"], g["kv"])))
        sem, kv = conds[int(rng2.integers(len(conds)))]
        r2.add(g[(g["sem"] == sem) & (g["kv"] == kv)]["roi"].item())
    for e in episodes:
        e["round2_subset"] = e["roi"] in r2
    return episodes


if __name__ == "__main__":
    eps = build()
    out = ROOT / "results/domain_shift"
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps({"tile": TILE, "crop": CROP, "episodes": eps}, indent=1))
    df = pd.DataFrame(eps)
    print(len(df), "episodes;", df.groupby("stratum").size().to_dict(), "; llm_subset", int(df.llm_subset.sum()))
    print(df[df["llm_subset"]].groupby(["sem", "kv"]).size())
    print("round2_subset", int(df.round2_subset.sum()), "; overlap with llm_subset",
          int((df.round2_subset & df.llm_subset).sum()))
    print(df[df["round2_subset"]].groupby(["sem", "kv"]).size())
    print(df.groupby(["specimen", "stratum"]).size().unstack())
