"""Development-only additive rescue search under a strict precision constraint."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

root=Path(__file__).resolve().parent
config_bytes=(root/"recall_config.json").read_bytes(); config=json.loads(config_bytes)
old=json.loads((root/"precision_calibration.json").read_text()) if (root/"precision_calibration.json").exists() else {"choices":[{"method":"lattice_site_direct","pixels_per_8x8":13,"threshold":3.5}]}
core_threshold=[c["threshold"] for c in old["choices"] if c["method"]=="lattice_site_direct" and c["pixels_per_8x8"]==13][0]
development=[]
baseline_tp=baseline_fp=baseline_fn=0
for image_id in config["development_frames"]:
    data=np.load(root/"results"/"recall_development"/f"features_image{image_id}.npz")
    previous_path=root/"results"/"precision_development"/f"candidates_image{image_id}_lattice_site_direct_k13.npz"
    if not previous_path.exists(): previous_path=root/"results"/"recall_development"/previous_path.name
    previous=np.load(previous_path)
    core=previous["coordinates_yx"][previous["scores"]>=core_threshold]
    boxes=np.loadtxt(root/"data"/f"atomic_defects__WSe2__bbox__{image_id}.txt",ndmin=2)
    truth=boxes[:,[2,1]]*1024-.5
    distances=np.linalg.norm(core[:,None]-truth[None,:],axis=2)
    pi,ti=linear_sum_assignment(np.where(distances<=5,distances,1e9))
    matched=int(np.sum(distances[pi,ti]<=5))
    baseline_tp+=matched; baseline_fp+=len(core)-matched; baseline_fn+=len(truth)-matched
    points=data["coordinates_yx"]; features=data["scores"]
    separated=cKDTree(core).query(points)[0]>8
    development.append(dict(points=points,features=features,core=core,truth=truth,separated=separated))
baseline_precision=baseline_tp/(baseline_tp+baseline_fp)
search=[]
for lower_threshold in config["consensus_lower_thresholds"]:
    for base_floor in config["base_score_floors"]:
        for upper_threshold in config["consensus_upper_thresholds"]:
            tp=fp=fn=added=0
            for frame in development:
                eligible=frame["separated"] & (frame["features"][:,2]>=base_floor) & (frame["features"][:,3]>=lower_threshold) & (frame["features"][:,4]>=upper_threshold)
                points=frame["points"][eligible]; scores=frame["features"][eligible,3]+frame["features"][eligible,4]
                ranked=np.argsort(-scores,kind="stable")
                selected=[]
                for i in ranked:
                    if selected and np.min(np.linalg.norm(np.array(selected)-points[i],axis=1))<=8: continue
                    selected.append(points[i])
                rescued=np.array(selected).reshape(-1,2)
                combined=np.concatenate([frame["core"],rescued])
                distances=np.linalg.norm(combined[:,None]-frame["truth"][None,:],axis=2)
                pi,ti=linear_sum_assignment(np.where(distances<=5,distances,1e9))
                matched=int(np.sum(distances[pi,ti]<=5))
                tp+=matched; fp+=len(combined)-matched; fn+=len(frame["truth"])-matched; added+=len(rescued)
            precision=tp/(tp+fp)
            added_tp=tp-baseline_tp
            rescue_precision=added_tp/added if added else None
            accepted=added_tp>=config["minimum_rescue_tp"] and rescue_precision is not None and rescue_precision>=config["minimum_rescue_precision"] and precision>=baseline_precision
            search.append(dict(lower_threshold=lower_threshold,upper_threshold=upper_threshold,base_floor=base_floor,tp=tp,fp=fp,fn=fn,precision=precision,recall=tp/(tp+fn),added_predictions=added,added_tp=added_tp,rescue_precision=rescue_precision,accepted=accepted))
valid=[c for c in search if c["accepted"]]
if valid:
    ranked_rules=[]
    for i,rule in enumerate(valid):
        ranked_rules.append((-rule["tp"],-rule["precision"],rule["lower_threshold"],rule["upper_threshold"],i))
    ranked_rules.sort()
    selected=valid[ranked_rules[0][-1]]
else:
    selected=None
calibration=dict(status="FROZEN_DEVELOPMENT_ONLY",config_sha256=hashlib.sha256(config_bytes).hexdigest(),
    source_precision_calibration_sha256=hashlib.sha256((root/"precision_calibration.json").read_bytes()).hexdigest() if (root/"precision_calibration.json").exists() else None,
    development_frames=config["development_frames"],core_threshold=core_threshold,
    baseline=dict(tp=baseline_tp,fp=baseline_fp,fn=baseline_fn,precision=baseline_precision,recall=baseline_tp/(baseline_tp+baseline_fn)),
    selected=selected,search_trials=len(search),diagnostic_labels_used=False,
    objective="Maximum additive TP while retaining development baseline precision and >=95% marginal rescue precision; keep all original core detections.")
(root/"recall_calibration.json").write_text(json.dumps(calibration,indent=2))
with (root/"results"/"recall_development"/"calibration_search.csv").open("w",newline="") as handle:
    writer=csv.DictWriter(handle,fieldnames=search[0].keys()); writer.writeheader(); writer.writerows(search)
print(json.dumps(calibration,indent=2))
