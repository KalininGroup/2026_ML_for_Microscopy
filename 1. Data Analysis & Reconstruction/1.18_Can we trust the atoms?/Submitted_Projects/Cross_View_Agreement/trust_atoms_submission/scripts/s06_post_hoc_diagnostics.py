"""POST-HOC diagnostics (after freeze; evaluation-only; changes no method or protocol).

1. Border location of false positives (within 2 px of the image edge).
2. Saturation of the official confidence (noise estimate collapsing) and the rank the
   single synthetic failure receives under each image-level score.
3. Run record: runtimes from logs, output file hashes, starter tree cleanliness.
"""
import hashlib
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
out = {}
for ds in ("experimental", "synthetic_test"):
    c = pd.read_csv(ROOT / f"outputs/{ds}/column_level.csv")
    W = 128  # all prepared images are 128x128 (logs/dataset_integrity.json)
    edge = lambda d: (d.x < 2) | (d.y < 2) | (d.x > W - 3) | (d.y > W - 3)
    res = {}
    for view in ("gaussian", "raw"):
        v = c[c.view == view]
        fp, tp = v[~v.is_tp], v[v.is_tp]
        res[view] = {"fp": len(fp), "fp_within_2px_of_border": int(edge(fp).sum()),
                     "tp": len(tp), "tp_within_2px_of_border": int(edge(tp).sum())}
    if ds == "experimental":
        g = c[(c.view == "gaussian") & (~c.is_tp)]
        res["gaussian_fp_by_image(total,border)"] = {k[-14:-9]: [len(d), int(edge(d).sum())] for k, d in g.groupby("image_id")}
    out[f"{ds}_border_fp"] = res
p = pd.read_csv(ROOT / "outputs/synthetic_test/per_image_final.csv")
fail = p[p.final_failure]
out["synthetic_failures"] = fail[["image_id", "final_f1", "official_gaussian", "official_raw", "agreement", "combined"]].to_dict("records")
out["failure_rank_1_is_most_confident"] = {
    s: [int((p[s] > r[s]).sum()) + 1 for _, r in fail.iterrows()] for s in ("official_gaussian", "official_raw", "agreement", "combined")}
out["n_images_official_gaussian_ge_0.999999"] = int((p.official_gaussian >= 0.999999).sum())
logs = {n: json.loads((ROOT / f"logs/{n}.json").read_text()) for n in ("regression_experimental", "validation_freeze", "final_evaluation")}
conv = {n: json.loads((ROOT / f"logs/convert_{n}.json").read_text())["total_seconds"] for n in ("experimental", "ladder30")}
out["runtimes_s"] = {"convert": conv, "regression": logs["regression_experimental"]["runtime_s"],
                     "validation_and_freeze": logs["validation_freeze"]["runtime_s"],
                     "final_evaluation": logs["final_evaluation"]["runtime_s"]}
out["starter_git_status_porcelain_ignored"] = subprocess.check_output(
    ["git", "-C", str(ROOT / "starter"), "status", "--porcelain", "--ignored"], text=True).splitlines()
out["output_sha256"] = {str(f.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(f.read_bytes()).hexdigest()
                        for d in ("config", "outputs/figures", "outputs/tables") for f in sorted((ROOT / d).glob("*")) if f.is_file()}
for f in ("outputs/final_results.json", "outputs/validation/validation_results.json", "outputs/summary_tables.md"):
    out["output_sha256"][f] = hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
(ROOT / "outputs/post_hoc_diagnostics.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps({k: v for k, v in out.items() if k != "output_sha256"}, indent=2))
