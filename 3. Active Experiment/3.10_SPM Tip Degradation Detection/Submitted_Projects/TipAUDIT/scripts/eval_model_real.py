"""Fast offline check of a trained network on the real public scans (whole-image mode).

    .\\py.cmd scripts\\eval_model_real.py cnn_v2

Uses the same squashing, cumulative maximum and first-possible-onset gate as CnnDetector,
then the official scoring. The streamed numbers from evaluate.py are the ones we report;
this script exists because it takes seconds instead of minutes.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tipdet import paths
from tipdet.detectors import first_possible_onset, squash
from tipdet.evaluation import calibrate_tau, score
from tipdet.io import CLASS_NAMES, load_manifest, load_scan
from tipdet.model import batch_outputs, load_net


def records_for(net, entries, device):
    records = []
    for entry in entries:
        trace, retrace = load_scan(entry)
        out = batch_outputs(net, trace, retrace, entry["pixel_size_nm"], device)
        p = squash(out[:, 0].astype(np.float64))
        p[:first_possible_onset(entry["n_lines"])] = 0.0
        p = np.maximum.accumulate(p)
        damaged = np.exp(out[-1, 2:6] - out[-1, 2:6].max())
        probs = np.concatenate([[1 - p[-1]], p[-1] * damaged / damaged.sum()])
        records.append({"scan_id": entry["scan_id"], "degradation_class": entry["label"]["degradation_class"],
                        "onset_line": entry["label"]["onset_line"], "n_lines": entry["n_lines"],
                        "p_deg": p, "final_class_probs": probs, "raw": out})
    return records


def show(title, report):
    lat, out = report["latency_lines"], report["trigger_outcomes_degraded"]
    classes = "  ".join(f"{CLASS_NAMES[c][:8]} {v['valid']}/{v['n']} med {v['latency_median']:.0f}"
                        for c, v in ((c, report["by_class"][CLASS_NAMES[c]]) for c in range(1, 5)))
    print(f"{title}: tau {report['tau']:.4f}  FAR {report['false_alarm_rate_clean']:.2f}  "
          f"valid/premature/missed {out['valid']}/{out['premature']}/{out['missed']}  "
          f"latency mean {lat['mean']:.1f} median {lat['median']:.1f}  macro-F1 {report['macro_f1']:.2f}\n    {classes}")


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "cnn_v2"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_net(name, device)
    manifests = {split: load_manifest(split) for split in ("train", "val")}
    records = {split: records_for(net, entries, device) for split, entries in manifests.items()}
    tau = calibrate_tau(records["train"])
    reports = {split: score(records[split], tau) for split in records}
    show("real train (tau from train)", reports["train"])
    show("real val   (tau from train)", reports["val"])
    by_id = {e["scan_id"]: e for split in manifests for e in manifests[split]}
    for split in ("train", "val"):
        print(f"--- {split}: scans not caught within 30 lines")
        for row in reports[split]["per_scan"]:
            if row["degradation_class"] > 0 and (row["outcome"] != "valid" or row["latency_lines"] > 30):
                label = by_id[row["scan_id"]]["label"]
                visible = label["first_observable_line"] - label["onset_line"] if label["first_observable_line"] >= 0 else -1
                print(f"    {row['scan_id']} {CLASS_NAMES[row['degradation_class']][:8]:8s} {label['sample_category'][:14]:14s} "
                      f"px{label['pixel_size_nm']:g} onset {row['onset_line']:4d} flagged {row['predicted_onset']:4d} "
                      f"{row['outcome']:9s} first-visible +{visible} D {label['max_abs_D_nm']:.1f}")
    np.savez_compressed(paths.RESULTS / "runs" / f"{name}_offline.npz",
                        **{f"{split}_p": np.array([r["p_deg"] for r in records[split]]) for split in records})


if __name__ == "__main__":
    main()
