"""Equalize the RFI shortlist budget on an eligible slab and an a priori different slab."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import numpy as np
from register import ROOT, et, evaluate, FIRST, SLABS, ENTRIES, G


def run(case):
    d = json.loads((ROOT / f"results/texture/{case}.json").read_text())
    target = d["poses"]["candidate"]["slab"]
    allowed = {v["slab"] for v in G["entries"] if v["case"] == case}
    negative = next(
        s
        for s in SLABS[SLABS.index(target) + 1 :] + SLABS[: SLABS.index(target) + 1]
        if s not in allowed
    )
    high = et(case)
    pools = [
        [v for v in d["search_peaks"] if v["slab"] == s and v["seed"] == "3D search"]
        for s in (target, negative)
    ]
    n = min(3, *map(len, pools))
    rows = []
    for group in pools:
        group = group[:n]
        for v in group:
            if "rfi_pooled" not in v:
                v["rfi_pooled"] = evaluate(high, v)
        rows.append(group)
    wins = [max(group, key=lambda v: v["rfi_pooled"]["ssim"]) for group in rows]
    out = dict(
        case=case,
        slabs=[target, negative],
        budget_each=n,
        shortlists=rows,
        winners=wins,
        ssim_delta=wins[0]["rfi_pooled"]["ssim"] - wins[1]["rfi_pooled"]["ssim"],
        abs_difference_delta=wins[0]["rfi_pooled"]["difference"]
        - wins[1]["rfi_pooled"]["difference"],
    )
    (ROOT / f"results/equal_budget/{case}.json").write_text(
        json.dumps(out, indent=2, allow_nan=False)
    )
    return case


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--ready", action="store_true")
    p.add_argument("--redo", action="store_true")
    a = p.parse_args()
    (ROOT / "results/equal_budget").mkdir(exist_ok=True)
    cases = sorted(
        k
        for k in ENTRIES
        if (a.redo or not (ROOT / f"results/equal_budget/{k}.json").exists())
        and (not a.ready or (ROOT / f"results/texture/{k}.json").exists())
    )
    with ProcessPoolExecutor(a.jobs) as pool:
        for case in pool.map(run, cases):
            print(case, flush=True)
