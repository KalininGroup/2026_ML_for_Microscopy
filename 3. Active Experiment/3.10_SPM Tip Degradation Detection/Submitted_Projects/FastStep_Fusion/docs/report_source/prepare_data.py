# -*- coding: utf-8 -*-
"""Collect and verify the numbers used in the Challenge 3.10 research brief.

Reads frozen run outputs (read-only), the official scoring JSON and the public
validation manifest; writes everything the figures and the cross-check need:

    data/report_data.json      recomputed per-system aggregates (official metrics)
    data/official_results.json exact copy of the official scoring JSON (MD5-checked)
    data/examples_small.npz    arrays for the four figures
    data/figure_facts.json     derived facts that the figures must show (asserted)

Run from Report_Source:  python prepare_data.py
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "data"
OUT.mkdir(exist_ok=True)

WS = Path(r"D:\Microscopy Hackathon 3\work\afm_3.10")
OFFICIAL = WS / "attack/v7/cache/v7_2_official_results.json"

EX = WS / "data/extracted"
sys.path.insert(0, str(EX / "code"))
from evaluation import metrics  # noqa: E402

TAUS = {
    "baseline": 0.5000257179162494,
    "earlier": 0.9752239588496892,
    "ours": 0.19943460553660383,
}
RUNS = {
    "baseline": EX / "runs" / "pred_val",
    "earlier": WS / "runs" / "v6_val",
    "ours": WS / "runs" / "v7_2_val",
}
man = json.loads((EX / "data/release/val/manifest_val.json").read_text(encoding="utf-8"))
truth_dir = WS / "cache/truth_val"


def first_trigger(p, tau):
    h = np.flatnonzero(np.asarray(p, dtype=np.float64) >= tau)
    return int(h[0]) if h.size else -1


# ------------------------------------------------------------------ aggregates
def build(system):
    tau = TAUS[system]
    recs, extra = [], []
    for e in man:
        sid = e["scan_id"]
        with np.load(RUNS[system] / f"{sid}.npz") as ar:
            p = np.asarray(ar["p_deg"], dtype=np.float64)
            cp = np.asarray(ar["class_probs"], dtype=np.float64)
            rad = np.asarray(ar["tip_radius_per_line"], dtype=np.float64)
            sur = np.asarray(ar["surface"], dtype=np.float64)
        rec = {
            "scan_id": sid,
            "degradation_class": int(e["degradation_class"]),
            "onset_line": int(e["onset_line"]),
            "n_lines": int(p.size),
            "p_deg": p,
            "final_class_probs": cp[-1],
        }
        onset = int(e["onset_line"])
        tf = truth_dir / e["file"]
        if onset >= 0 and tf.exists():
            with np.load(tf) as t:
                if "surface" in t.files:
                    rec["surface_rmse"] = metrics.surface_rmse(sur, t["surface"], onset)
                if int(e["degradation_class"]) in metrics.RADIUS_CLASSES and "R_true" in t.files:
                    rec["radius_rmse"] = metrics.radius_rmse(rad, t["R_true"], onset)
        recs.append(rec)
        trig = metrics.predicted_onset(p, tau)
        pk = int(np.argmax(p))
        extra.append({
            "scan_id": sid,
            "cls": int(e["degradation_class"]),
            "onset": onset,
            "n_lines": 1024,
            "trigger": trig,
            "p_max": float(p[pk]),
            "p_max_line": pk,
            "pred_cls": metrics.predicted_class(trig, cp[-1]),
            "pixel_size_nm": float(e["pixel_size_nm"]),
            "source": e.get("sample_source", ""),
            "first_observable_line": int(e.get("first_observable_line", -1)),
            "radius_rmse": float(rec["radius_rmse"]) if "radius_rmse" in rec else None,
            "surface_rmse": float(rec["surface_rmse"]) if "surface_rmse" in rec else None,
        })
    clean_peaks = [float(r["p_deg"].max()) for r in recs if r["degradation_class"] == 0]
    agg = metrics.score_scans(recs, tau)
    for ex in extra:
        if ex["cls"] == 0:
            ex["outcome"] = "clean"
            ex["latency"] = None
        else:
            lat, out = metrics.latency(ex["trigger"], ex["onset"], ex["n_lines"])
            ex["latency"] = int(lat)
            ex["outcome"] = out
    return agg, extra, clean_peaks


out = {"tau": TAUS, "systems": {}}
for sysname in ("baseline", "earlier", "ours"):
    agg, extra, peaks = build(sysname)
    out["systems"][sysname] = {"agg": agg, "per_scan": extra}
    print("=" * 12, sysname)
    for k in ("trigger_outcomes_degraded", "latency_lines", "latency_lines_valid_triggers_only",
              "macro_f1", "f1_by_class", "false_alarm_rate_clean",
              "radius_rmse_nm_classes_1_2", "surface_rmse_nm_degraded"):
        print("  ", k, agg.get(k))

# ------------------------------------------------------------------ official JSON snapshot
shutil.copyfile(OFFICIAL, OUT / "official_results.json")
md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()
assert md5(OFFICIAL) == md5(OUT / "official_results.json")
o = json.loads((OUT / "official_results.json").read_text(encoding="utf-8"))
print("official md5:", md5(OUT / "official_results.json"))

# cross-check the recomputed val aggregate against the official scoring JSON
ours = out["systems"]["ours"]["agg"]
ov = o["val"]
for k in ("valid", "premature", "missed"):
    assert ours["trigger_outcomes_degraded"][k] == ov[k], (k, ours["trigger_outcomes_degraded"][k], ov[k])
for k in ("mean", "median"):
    assert abs(float(ours["latency_lines"][k]) - float(ov[f"latency_{k}"])) < 1e-9
assert abs(float(ours["macro_f1"]) - float(ov["macro_f1"])) < 1e-9
assert abs(float(ours["false_alarm_rate_clean"]) - float(ov["false_alarm_rate_clean"])) < 1e-12
assert np.allclose(ours["f1_by_class"], ov["f1_by_class"], atol=1e-12)
assert abs(ours["radius_rmse_nm_classes_1_2"]["mean"] - ov["radius"]["mean"]) < 1e-9
assert abs(ours["surface_rmse_nm_degraded"]["mean"] - ov["surface"]["mean"]) < 1e-9
assert len(ov["f1_by_class"]) == 5 and len(ov["per_class"]) == 4
# official JSON self-consistency: F1 must follow from its own confusion matrix
for split in ("val", "train", "holdout"):
    C = np.asarray(o[split]["confusion_true_by_predicted"], dtype=float)
    assert C.shape == (5, 5)
    f1 = []
    for k in range(5):
        tp = C[k, k]
        fp = C[:, k].sum() - tp
        fn = C[k, :].sum() - tp
        f1.append(2 * tp / (2 * tp + fp + fn))
    assert np.allclose(f1, o[split]["f1_by_class"], atol=1e-12), split
    assert [c["cls"] for c in o[split]["per_class"]] == [1, 2, 3, 4]
    per_n = {"val": 10, "train": 30, "holdout": 16}[split]
    assert all(c["n"] == per_n for c in o[split]["per_class"])
    assert sum(c["valid"] for c in o[split]["per_class"]) == o[split]["valid"]
print("official self-consistency OK; val f1_by_class =", [round(x, 4) for x in ov["f1_by_class"]])

# ------------------------------------------------------------------ compact example arrays
EXAMPLES = ["scan_val_029", "scan_val_001", "scan_val_024", "scan_val_021", "scan_val_042"]
meta = {sid: next(e for e in man if e["scan_id"] == sid) for sid in EXAMPLES}
arr = {}
for sid in EXAMPLES:
    with np.load(RUNS["ours"] / f"{sid}.npz") as ar:
        arr[f"{sid}__p_ours"] = np.asarray(ar["p_deg"], dtype=np.float32)
        if sid in ("scan_val_021", "scan_val_042"):
            arr[f"{sid}__rad_ours"] = np.asarray(ar["tip_radius_per_line"], dtype=np.float32)
    with np.load(RUNS["baseline"] / f"{sid}.npz") as ar:
        arr[f"{sid}__p_baseline"] = np.asarray(ar["p_deg"], dtype=np.float32)
        if sid in ("scan_val_021", "scan_val_042"):
            arr[f"{sid}__rad_baseline"] = np.asarray(ar["tip_radius_per_line"], dtype=np.float32)
    with np.load(truth_dir / f"{sid}.npz") as t:
        if "R_true" in t.files:
            arr[f"{sid}__truth_R"] = np.asarray(t["R_true"], dtype=np.float32)

# hero: raw trace rows 130..319 of val_029
with np.load(WS / "cache/raw/val_scan_val_029.npz") as r:
    arr["scan_val_029__trace_130_320"] = np.asarray(r["trace"][130:320], dtype=np.float32)

# surface example val_040 (rows onset..1023, columns 128..895, half resolution)
e40 = next(e for e in man if e["scan_id"] == "scan_val_040")
o40 = int(e40["onset_line"])
with np.load(RUNS["ours"] / "scan_val_040.npz") as ar:
    sp = np.asarray(ar["surface"], dtype=np.float64)
with np.load(truth_dir / "scan_val_040.npz") as t:
    st = np.asarray(t["surface"], dtype=np.float64)
d40 = sp[o40:] - st[o40:]
surf_facts = {
    "scan_id": "scan_val_040",
    "onset": o40,
    "rmse_nm": float(np.sqrt(np.mean((d40 - d40.mean()) ** 2))),
    "pearson_r": float(np.corrcoef(sp[o40:].ravel(), st[o40:].ravel())[0, 1]),
}
arr["scan_val_040__surf_truth_sub"] = st[o40:1024, 128:896][::2, ::2].astype(np.float32)
arr["scan_val_040__surf_ours_sub"] = sp[o40:1024, 128:896][::2, ::2].astype(np.float32)
arr["scan_val_040__surf_range"] = np.asarray([0.0, 99.5], dtype=np.float32)

np.savez_compressed(OUT / "examples_small.npz", **arr)
print("examples_small.npz:", (OUT / "examples_small.npz").stat().st_size, "bytes;", len(arr), "arrays")

# ------------------------------------------------------------------ derived figure facts (asserted by figure scripts)
z = np.load(OUT / "examples_small.npz")
def trig(sid, sysn):
    return first_trigger(z[f"{sid}__p_{sysn}"], TAUS[sysn])

facts = {
    "hero": {
        "scan_id": "scan_val_029",
        "class": int(meta["scan_val_029"]["degradation_class"]),
        "onset": int(meta["scan_val_029"]["onset_line"]),
        "pixel_size_nm": float(meta["scan_val_029"]["pixel_size_nm"]),
        "ours_trigger": trig("scan_val_029", "ours"),
        "baseline_trigger": trig("scan_val_029", "baseline"),
    },
    "clean_fa": {
        "val_001_trigger": trig("scan_val_001", "ours"),
        "val_024_trigger": trig("scan_val_024", "ours"),
    },
}
hz = facts["hero"]
hz["ours_latency"] = hz["ours_trigger"] - hz["onset"]
hz["baseline_latency"] = hz["baseline_trigger"] - hz["onset"]
hz["p_ours_at_trigger"] = float(z["scan_val_029__p_ours"][hz["ours_trigger"]])
hz["p_baseline_at_trigger"] = float(z["scan_val_029__p_baseline"][hz["baseline_trigger"]])
hz["row_mean_step_nm"] = float(z["scan_val_029__trace_130_320"][185 - 130].mean()
                               - z["scan_val_029__trace_130_320"][184 - 130].mean())
assert (hz["ours_trigger"], hz["baseline_trigger"], hz["onset"]) == (185, 256, 185)
assert (hz["ours_latency"], hz["baseline_latency"]) == (0, 71)
assert facts["clean_fa"]["val_001_trigger"] == 168 and facts["clean_fa"]["val_024_trigger"] == 273

rad_facts = {}
for sid in ("scan_val_021", "scan_val_042"):
    on = int(meta[sid]["onset_line"])
    t = z[f"{sid}__truth_R"].astype(float)
    rad_facts[sid] = {
        "onset": on,
        "rmse_ours_nm": float(np.sqrt(np.mean((z[f"{sid}__rad_ours"].astype(float)[on:] - t[on:]) ** 2))),
        "rmse_baseline_nm": float(np.sqrt(np.mean((z[f"{sid}__rad_baseline"].astype(float)[on:] - t[on:]) ** 2))),
    }
facts["radius"] = rad_facts
facts["surface"] = surf_facts
assert abs(rad_facts["scan_val_021"]["rmse_ours_nm"] - 0.885) < 0.01
assert abs(rad_facts["scan_val_021"]["rmse_baseline_nm"] - 1.46) < 0.01
assert abs(rad_facts["scan_val_042"]["rmse_ours_nm"] - 5.03) < 0.01
assert abs(rad_facts["scan_val_042"]["rmse_baseline_nm"] - 11.50) < 0.01
assert abs(surf_facts["rmse_nm"] - 1.48) < 0.01
assert abs(surf_facts["pearson_r"] - 0.998) < 0.001

# per-class table for the corrected results figure (order: clean, blunting, fracture, double tip, debris)
per_class = ov["per_class"]
assert [c["cls"] for c in per_class] == [1, 2, 3, 4]
facts["per_class"] = {
    "names": ["Clean", "Blunting", "Fracture", "Double tip", "Debris"],
    "f1": [float(x) for x in ov["f1_by_class"]],
    "valid": [None] + [int(c["valid"]) for c in per_class],
    "premature": [None] + [int(c["premature"]) for c in per_class],
    "missed": [None] + [int(c["missed"]) for c in per_class],
    "median_latency": [None] + [float(c["median"]) for c in per_class],
}
assert [round(x, 3) for x in facts["per_class"]["f1"]] == [0.667, 0.737, 0.667, 0.421, 0.706]
assert facts["per_class"]["valid"] == [None, 7, 9, 7, 8]
(OUT / "figure_facts.json").write_text(json.dumps(facts, indent=1), encoding="utf-8")

# example metadata used by the figures
out["example_meta"] = {
    sid: {"cls": int(meta[sid]["degradation_class"]), "onset": int(meta[sid]["onset_line"]),
          "pixel_size_nm": float(meta[sid]["pixel_size_nm"]),
          "source": meta[sid].get("sample_source", "")}
    for sid in EXAMPLES
}
out["example_meta"]["scan_val_040"] = {"cls": int(e40["degradation_class"]), "onset": o40,
                                       "pixel_size_nm": float(e40["pixel_size_nm"]),
                                       "source": e40.get("sample_source", "")}
(OUT / "report_data.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
print("wrote report_data.json and figure_facts.json")
print(json.dumps(facts, indent=1))
