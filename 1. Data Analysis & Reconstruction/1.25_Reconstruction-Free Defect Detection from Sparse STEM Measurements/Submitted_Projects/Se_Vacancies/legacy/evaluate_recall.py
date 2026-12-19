"""Apply a frozen additive sparse rescue rule; compare current direct and harmonic baselines."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

root=Path(__file__).resolve().parent
calibration_bytes=(root/"recall_calibration.json").read_bytes()
calibration=json.loads(calibration_bytes)
config_bytes=(root/"recall_config.json").read_bytes(); config=json.loads(config_bytes)
assert calibration["config_sha256"]==hashlib.sha256(config_bytes).hexdigest()
rule=calibration["selected"]
assert rule is not None, "No rescue met the development precision constraint. Preserve the current detector."
rows=[]
out=root/"results"/"recall_comparison"; out.mkdir(parents=True,exist_ok=True)
for role,ids in [("development",config["development_frames"]),("expanded",config["previous_diagnostic_frames"]),("fresh",config["fresh_diagnostic_frames"])]:
    feature_root=root/"results"/f"recall_{role}"
    if role!="development":
        run=json.loads((feature_root/"run.json").read_text())
        assert run["recall_calibration_sha256"]==hashlib.sha256(calibration_bytes).hexdigest()
    for image_id in ids:
        features=np.load(feature_root/f"features_image{image_id}.npz")
        source_role="precision_development" if role=="development" else "precision_expanded"
        core_path=root/"results"/source_role/f"candidates_image{image_id}_lattice_site_direct_k13.npz"
        harmonic_path=root/"results"/source_role/f"candidates_image{image_id}_harmonic_lattice_sites_k13.npz"
        if role=="fresh" or not core_path.exists():
            core_path=feature_root/f"candidates_image{image_id}_lattice_site_direct_k13.npz"
            harmonic_path=feature_root/f"candidates_image{image_id}_harmonic_lattice_sites_k13.npz"
        previous=np.load(core_path)
        core=previous["coordinates_yx"][previous["scores"]>=calibration["core_threshold"]]
        harmonic_saved=np.load(harmonic_path)
        harmonic=harmonic_saved["coordinates_yx"][harmonic_saved["scores"]>=3.0]
        points=features["coordinates_yx"]; z=features["scores"]
        eligible=(cKDTree(core).query(points)[0]>8)&(z[:,2]>=rule["base_floor"])&(z[:,3]>=rule["lower_threshold"])&(z[:,4]>=rule["upper_threshold"])
        candidates=points[eligible]; scores=z[eligible,3]+z[eligible,4]
        order=np.argsort(-scores,kind="stable")
        selected=[]
        for i in order:
            if selected and np.min(np.linalg.norm(np.array(selected)-candidates[i],axis=1))<=8: continue
            selected.append(candidates[i])
        rescued=np.array(selected).reshape(-1,2)
        augmented=np.concatenate([core,rescued])
        assert np.array_equal(augmented[:len(core)],core)
        boxes=np.loadtxt(root/"data"/f"atomic_defects__WSe2__bbox__{image_id}.txt",ndmin=2)
        truth=boxes[:,[2,1]]*1024-.5
        for method,predictions in [("current_direct",core),("sparse_consensus_rescue",augmented),("harmonic_baseline",harmonic)]:
            errors=np.array([]); matched_pi=np.array([],dtype=int); matched_ti=np.array([],dtype=int)
            if len(predictions):
                distances=np.linalg.norm(predictions[:,None]-truth[None,:],axis=2)
                pi,ti=linear_sum_assignment(np.where(distances<=5,distances,1e9))
                good=distances[pi,ti]<=5
                errors=distances[pi,ti][good]; matched_pi,matched_ti=pi[good],ti[good]
            tp=len(errors); fp=len(predictions)-tp; fn=len(truth)-tp
            row=dict(role=role,image_id=image_id,method=method,measured_fraction=13/64,
                tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn),
                matched_error_sum_px=float(errors.sum()),localization_error_px=float(errors.mean()) if tp else None,
                added_predictions=len(rescued) if method=="sparse_consensus_rescue" else 0,
                observation_sha256=str(features["observation_sha256"]),calibration_sha256=hashlib.sha256(calibration_bytes).hexdigest())
            rows.append(row)
            np.savez_compressed(out/f"predictions_{role}_image{image_id}_{method}.npz",coordinates_yx=predictions,
                matched_prediction_indices=matched_pi,matched_truth_indices=matched_ti,errors_px=errors)
with (out/"metrics.csv").open("w",newline="") as handle:
    writer=csv.DictWriter(handle,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
summary=[]
for role in ["development","expanded","fresh"]:
    for method in ["current_direct","sparse_consensus_rescue","harmonic_baseline"]:
        group=[r for r in rows if r["role"]==role and r["method"]==method]
        tp=sum(r["tp"] for r in group); fp=sum(r["fp"] for r in group); fn=sum(r["fn"] for r in group)
        summary.append(dict(role=role,method=method,frames=len(group),tp=tp,fp=fp,fn=fn,
            precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),
            localization_error_px=sum(r["matched_error_sum_px"] for r in group)/tp if tp else None))
for role in ["development","expanded","fresh"]:
    base=[r for r in summary if r["role"]==role and r["method"]=="current_direct"][0]
    new=[r for r in summary if r["role"]==role and r["method"]=="sparse_consensus_rescue"][0]
    new["precision_not_lower_than_current"]=new["precision"]>=base["precision"]
    new["recall_gain_percentage_points"]=100*(new["recall"]-base["recall"])
(out/"summary.json").write_text(json.dumps(summary,indent=2))
with (out/"summary.csv").open("w",newline="") as handle:
    writer=csv.DictWriter(handle,fieldnames=["role","method","frames","tp","fp","fn","precision","recall","f1","localization_error_px","precision_not_lower_than_current","recall_gain_percentage_points"]); writer.writeheader(); writer.writerows(summary)
for row in summary: print(json.dumps(row))
