"""Run ground-truth-free analysis; optionally validate on ROIs that have permitted GT."""
import argparse, json, sys
sys.path.insert(0, ".")
from src.config import load_config
from src.data_loader import scan_folder_layout, load_manifest
from src.pipeline import analyse_dataset
from src.reporting import write_outputs, pdf_report
from src import evaluation as ev

ap = argparse.ArgumentParser()
ap.add_argument("--root", help="folder layout root (see README)")
ap.add_argument("--manifest", help="manifest CSV (roi_id,image,variant,prediction[,gt])")
ap.add_argument("--out", default="outputs/run")
ap.add_argument("--config", default="configs/default.yaml")
ap.add_argument("--validate", action="store_true", help="evaluate against GT (evaluation only)")
ap.add_argument("--synthetic", action="store_true", help="label outputs as synthetic")
a = ap.parse_args()
cfg = load_config(a.config)
specs = load_manifest(a.manifest) if a.manifest else scan_folder_layout(a.root)
res = analyse_dataset(specs, cfg, progress=lambda i, n: print(f"\r{i}/{n} ROIs", end="", flush=True))
print()
paths = write_outputs(res, cfg, specs, a.out)
val = None
if a.validate:
    gt = ev.gt_table(specs, cfg)
    if gt.empty:
        print("No ground truth available - validation skipped")
    else:
        gt.to_csv(f"{a.out}/gt_metrics.csv", index=False)
        val = ev.run_validation(res["scores"], gt, cfg)
        val.to_csv(f"{a.out}/validation.csv", index=False)
        extra = {"weight_sensitivity": ev.weight_sensitivity(res["scores"], gt),
                 "calibrated_leave_one_roi_out": ev.calibrated_cv(res["scores"], gt, cfg)}
        ev.uncertainty_error_auroc(specs, cfg).to_csv(f"{a.out}/uncertainty_auroc.csv", index=False)
        ev.compare_anomaly_detectors(specs, cfg).to_csv(f"{a.out}/anomaly_detector_comparison.csv", index=False)
        json.dump(extra, open(f"{a.out}/validation_extra.json", "w"), indent=2, default=str)
        print(val[["method", "spearman", "pairwise_acc", "regret", "top1_is_best"]].round(3).to_string(index=False))
        print(extra)
paths["pdf"] = pdf_report(res, cfg, f"{a.out}/report.pdf", val, a.synthetic)
print(json.dumps(paths, indent=2))
