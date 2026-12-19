"""Audit matched exposure and the two independent synthetic panels."""
from pathlib import Path
import json
from statistics import mean

root = Path(__file__).resolve().parent / "review"
summary = {}
seen = set()
for panel in ("970000", "980000"):
    signature = None
    for arm in ("time", "noise", "reference"):
        rows = json.loads((root / panel / (arm + ".json")).read_text())["rows"]
        matched = [(r["seed"], r["digest"], r["truth"], r["object_frames"], r["reference_frames"]) for r in rows]
        if signature is None:
            signature = matched
            seeds = {row[0] for row in matched}
            assert len(seeds) == 96 and not seen.intersection(seeds)
            seen.update(seeds)
        assert matched == signature and len(matched) == 96
        assert all(obj == ref == 16 for *_, obj, ref in matched)
        accepted = [r for r in rows if r["decision"] == "accept"]
        assert len(accepted) == 48
        summary.setdefault(arm, []).extend(accepted)
        print(panel, arm, sum(abs(r["truth"] - r["estimate_rad"]) > .03 for r in accepted), "wrong of 48")
wrong = {k:sum(abs(r["truth"] - r["estimate_rad"]) > .03 for r in rows) for k, rows in summary.items()}
assert wrong == {"time":52, "noise":44, "reference":39}
invisible = [r for r in summary["reference"] if r["mode"] == "invisible"]
assert len(invisible) == 22 and all(abs(r["truth"] - r["estimate_rad"]) > .03 for r in invisible)
gradient = {k:mean(r["gradient_rmse_rad_per_pixel"] for r in rows) for k, rows in summary.items()}
ratio = gradient["reference"] / gradient["noise"]
print("Pooled wrong accepts", wrong, "reference/noise gradient error ratio", ratio)
assert round(ratio, 3) == 1.536
