"""Select parameters on SYNTHETIC DEVELOPMENT results only and freeze them (configs/label_free/phase5_frozen.json) before any held-out run.
Rules (written before held-out evaluation):
  S1_k, S2_k, S3_k  pre-registered (4, 4, 6); not tuned (sensitivity reported)
  S4_w              argmax mean bf_tol2 over grid {0.25, 0.5, 1, 2, 4}; ties -> bf_tol1
  v1 (TTA)          retained in later versions only if it does not lower development bf_tol2 (forward selection)
  v3_f              argmax bf_tol2 over {0.1, 0.2, 0.3, 0.5}; ties (within 1e-4) -> higher bf_tol1 -> smaller f
  S5_mode           argmax bf_tol2 over {point, point_box} on the 20 mid-level development images
  S6                argmax bf_tol2 over candidates a/b/c x reconstruction {R2, R4, R5}
  S7_t              argmax bf_tol2 over marker thresholds {0.2, 0.3, 0.4, 0.5}
Refuses to overwrite an existing frozen file."""
import hashlib, json, sys, glob
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs" / "label_free" / "phase5_frozen.json"
if OUT.exists():
    sys.exit("frozen file exists")
dev = pd.concat([pd.read_csv(f) for f in glob.glob(str(ROOT / "results/phase5/syn_seg/development/*.csv"))])


def best(method, key, tie_small=None):
    d = dev[dev.method == method].groupby("params")[["bf_tol2", "bf_tol1"]].mean().reset_index()
    d["p"] = d.params.map(json.loads)
    d = d.assign(v=d.p.map(lambda x: x.get(key)))
    d = d.sort_values(["bf_tol2", "bf_tol1"], ascending=False)
    top = d[(d.bf_tol2 - d.bf_tol2.max()).abs() < 1e-4]
    if tie_small:
        top = top.sort_values(["bf_tol1", "v"], ascending=[False, True])
    return top.iloc[0].v, d[["v", "bf_tol2", "bf_tol1"]].to_dict("records")


m = dev.groupby("method")[["bf_tol2"]].mean().bf_tol2
params = {"S1_k": 4, "S2_k": 4, "S3_k": 6}
evidence = {}
params["S4_w"], evidence["S4_w"] = best("S4", "S4_w")
keep_tta = bool(m.get("v1", -1) >= m["S0"])
params["keep_tta"] = keep_tta
evidence["v1_vs_S0_bf_tol2"] = [float(m.get("v1", float("nan"))), float(m["S0"])]
params["v3_f"], evidence["v3_f"] = best("v3", "v3_f", tie_small=True)
if "S5" in m:
    params["S5_mode"], evidence["S5_mode"] = best("S5", "S5_mode")
else:
    params["S5_mode"] = "point"; evidence["S5_mode"] = "pre-registered centroid point prompts (segmentation_track.yaml); mode search not run (CPU time)"
if "S6" in m:
    d = dev[dev.method == "S6"].groupby("params")[["bf_tol2", "bf_tol1", "ari"]].mean().sort_values(["bf_tol2", "bf_tol1"], ascending=False)
    params.update(json.loads(d.index[0])); evidence["S6"] = d.reset_index().to_dict("records")
if "S7" in m:
    params["S7_t"], evidence["S7_t"] = best("S7", "S7_t")
else:
    params["S7_t"] = 0.3; evidence["S7_t"] = "fixed a priori (not tuned; CPU time)"
files = sorted(glob.glob(str(ROOT / "results/phase5/syn_seg/development/*.csv")))
rec = dict(frozen_at=pd.Timestamp.now().isoformat(), rule="development-only selection; see docstring of scripts/freeze_phase5.py",
           params={k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}, evidence=evidence,
           development_result_sha256={Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files})
OUT.write_text(json.dumps(rec, indent=1, default=str))
print(json.dumps(rec["params"], indent=1))
