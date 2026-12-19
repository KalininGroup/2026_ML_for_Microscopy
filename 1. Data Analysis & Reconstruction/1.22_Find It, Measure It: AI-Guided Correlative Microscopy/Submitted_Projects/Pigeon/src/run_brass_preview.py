#!/usr/bin/env python3
"""Run the explicitly provisional Pigeon brass demonstration from a checkpoint or raw package."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
from afmflow.brass_preview import match_candidates, plot_decision_map

REPO = Path(__file__).resolve().parents[1]
NOTEBOOKS = REPO / "EDS"
CHECKPOINT = {
    "EDS_brass_native": ["eds_features.npz","eds_features_metadata.json"],
    "Brass_multimodal_provisional": ["multimodal_features.npz","multimodal_metadata.json"],
    "Brass_registration_03B": ["multimodal_features_03B.npz","multimodal_metadata_03B.json"],
}
NAMES = ["01_FusionScope_EDS_Dataset_Exploration.ipynb", "02_EDS_Peak_Analysis_and_Phase_Segmentation.ipynb",
         "03_Multimodal_Registration_and_Validation.ipynb", "03B_Landmark_Based_Registration.ipynb",
         "04_Correlative_ML_and_Team_Integration.ipynb", "05_Intelligent_Measurement_Planning_Executed.ipynb"]

AFM_CELL = r'''
# Provisional evidence only: the EDS/SEM predictors and review gates are unchanged.
TEAM = Path(os.environ["PIGEON_PREVIEW_RUN"]) / "afm_on_eds_offset"
with np.load(TEAM / "afm_on_eds_grid.npz", allow_pickle=False) as z:
    ta = {k: z[k] for k in z.files}
tm = json.loads((TEAM / "afm_on_eds_grid.json").read_text())
assert tm["field"] == "brass" and tm["height_unit"] == "um"
assert "provisional" in tm["registration_status"].lower()
assert Path(tm["eds_grid_source"]).resolve() == (SEM_DIR / "multimodal_features_03B.npz").resolve()
for k in ("x_pixel", "y_pixel", "x_stage_sem_frame", "y_stage_sem_frame"):
    assert np.array_equal(ta[k], sem[k]), k
assert ta["height"].shape == ta["valid"].shape == ta["coverage"].shape == shape
afm_valid = ta["valid"].astype(bool) & np.isfinite(ta["height"])
assert afm_valid.any() and np.all(ta["coverage"][afm_valid] >= tm["min_coverage"] - 1e-10)
afm = np.where(afm_valid, ta["height"], np.nan)
afm_evidence = "PROVISIONAL OFFSET PREVIEW: " + tm["alignment_evidence"]
print("AFM evidence:", afm_evidence, "covered cells:", int(afm_valid.sum()))
rows = []
for k in ("roi_cu", "roi_zn", "roi_inclusion"):
    mask = eds[k].astype(bool) & afm_valid
    rows.append(dict(region=k, valid_cells=int(mask.sum()),
                     mean_height_nm=float(1000*afm[mask].mean()) if mask.any() else np.nan))
display(pd.DataFrame(rows))
'''

def replace_once(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f"Notebook source changed: expected exactly one occurrence of {old!r}")
    return s.replace(old,new,1)

def preview_notebook(src, dest, mode):
    """Create a clean copy. Fail on notebook contract drift, leave originals intact."""
    nb = json.loads(src.read_text())
    hits = {"root":0,"afm":0,"manifest":0,"path":0,"method":0}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        s = "".join(cell["source"])
        if mode == "05":
            if "ROOT=Path.cwd()" in s:
                s = replace_once(s,"ROOT=Path.cwd()",'import os\nROOT=Path(os.environ["PIGEON_PREVIEW_EDS_ROOT"])')
                s = replace_once(s,"IN=ROOT/'results'/'Brass_ML_04'; OUT=ROOT/'results'/'Brass_measurement_planning_05'",
                                 'IN=Path(os.environ["PIGEON_PREVIEW_RUN"])/"ml04"; OUT=Path(os.environ["PIGEON_PREVIEW_RUN"])/"plan05"')
                hits["root"] += 1
            if "method='Review aligned AFM; targeted EDS spectrum'" in s:
                s = replace_once(s,"method='Review aligned AFM; targeted EDS spectrum' if rr.any() and af.sum()>=.8*rr.sum() else 'Targeted AFM topography + EDS spectrum'",
                                 "method='Targeted AFM topography + EDS spectrum'")
                hits["method"] += 1
            s = s.replace("reviewed_afm_pixels","preview_afm_pixels").replace("reviewed_mean_afm_um","preview_mean_afm_um")
            if "manifest=dict(sample='Brass'" in s:
                s += '\nmanifest["afm_reviewed"] = False\nmanifest["afm_preview"] = True\n(OUT/"measurement_plan_metadata.json").write_text(json.dumps(manifest,indent=2))\n'
                hits["manifest"] += 1
        else:
            if "ROOT = Path.cwd()" in s:
                s = replace_once(s,"ROOT = Path.cwd()", 'import os\nROOT = Path(os.environ["PIGEON_PREVIEW_EDS_ROOT"])')
                hits["root"] += 1
            if mode == "04":
                if 'OUT = ROOT / "results" / "Brass_ML_04"' in s:
                    s = replace_once(s,'OUT = ROOT / "results" / "Brass_ML_04"','OUT = Path(os.environ["PIGEON_PREVIEW_RUN"]) / "ml04"')
                    hits["path"] += 1
                if "TEAM=ROOT/" in s and "afm_on_eds_grid" in s:
                    s = AFM_CELL
                    hits["afm"] += 1
                if "afm_reviewed=bool(afm_valid.any())" in s:
                    s = replace_once(s,"afm_reviewed=bool(afm_valid.any())","afm_reviewed=False,afm_preview=True")
                    hits["manifest"] += 1
        cell["source"] = s.splitlines(keepends=True)
        cell["outputs"] = []
        cell["execution_count"] = None
    required = ["root"] + (["afm","manifest","path"] if mode=="04" else ["method","manifest"] if mode=="05" else [])
    if any(hits[k] != 1 for k in required):
        raise ValueError(f"{src.name}: unexpected notebook contract {hits}; review before running")
    dest.write_text(json.dumps(nb,indent=1))

def run(cmd, env):
    print("+", " ".join(map(str,cmd)),flush=True)
    subprocess.run([str(x) for x in cmd],cwd=REPO,env=env,check=True)

def execute_notebook(name, mode, run_dir, env, timeout):
    path = run_dir / "notebooks" / name
    preview_notebook(NOTEBOOKS/name,path,mode)
    run([sys.executable,"-m","nbconvert","--to","notebook","--execute","--inplace",
         f"--ExecutePreprocessor.timeout={timeout}",path],env)

def sha256(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def validate_checkpoint(root):
    missing = [root/"results"/folder/f for folder,files in CHECKPOINT.items() for f in files
               if not (root/"results"/folder/f).is_file()]
    if missing:
        raise FileNotFoundError("Missing EDS checkpoint files:\n" + "\n".join(map(str,missing)) +
                                "\nUse --prepare-eds to regenerate an isolated provisional checkpoint.")

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",default=os.environ.get("PIGEON_DATA"),help="Parent containing all raw packages")
    ap.add_argument("--eds-root",default=os.environ.get("EDS_ROOT"),help="Brass package root containing data/Brass")
    ap.add_argument("--afm-field",type=Path,help="Reuse a prior brass AFM field folder; otherwise run brass AFM")
    ap.add_argument("--prepare-eds",action="store_true",help="Run 01-03B into an isolated checkpoint (inclusion-only preview)")
    ap.add_argument("--out",type=Path,required=True,help="New run directory; will not overwrite existing output")
    ap.add_argument("--timeout",type=int,default=600,help="Notebook timeout per cell in seconds")
    ap.add_argument("--historical-offset-um", nargs=2, type=float, metavar=("DX", "DY"),
                    help="Historical offset for sensitivity analysis only")
    a = ap.parse_args()
    if a.historical_offset_um is not None and not np.isfinite(a.historical_offset_um).all():
        ap.error("Historical offset must be finite.")
    if not a.eds_root or (not a.root and not a.afm_field): ap.error("Set --eds-root and --root (or --afm-field).")
    raw = Path(a.eds_root).expanduser().resolve()
    if not (raw/"data"/"Brass").is_dir(): ap.error("--eds-root must contain data/Brass")
    if not a.prepare_eds: validate_checkpoint(raw)
    out = a.out.expanduser().resolve()
    if out.exists(): ap.error("Output already exists. Choose a new --out directory.")
    out.mkdir(parents=True)
    (out/"notebooks").mkdir()
    env = os.environ.copy()
    env["PIGEON_PREVIEW_RUN"] = str(out)
    start = time.time()
    checkpoint = raw
    if a.prepare_eds:
        checkpoint = out/"eds_checkpoint"
        checkpoint.mkdir()
        (checkpoint/"data").symlink_to(raw/"data",target_is_directory=True)
        if (raw/"metadata").is_dir(): (checkpoint/"metadata").symlink_to(raw/"metadata",target_is_directory=True)
    env["PIGEON_PREVIEW_EDS_ROOT"] = str(checkpoint)
    if a.prepare_eds:
        for name in NAMES[:4]: execute_notebook(name,"prepare",out,env,a.timeout)
        validate_checkpoint(checkpoint)
    field = a.afm_field.expanduser().resolve() if a.afm_field else out/"afm"/"brass"
    if not a.afm_field:
        run([sys.executable,REPO/"src/run_afm.py","--root",a.root,"--fields","brass","--out",out/"afm"],env)
    if field.name != "brass" or not (field/"decision_table.csv").is_file(): raise ValueError("Expected a brass AFM output field directory")
    reg = json.loads((field/"exports"/"registration.json").read_text())
    if reg["field"] != "brass": raise ValueError("AFM export is not brass")
    summary = pd.read_csv(field.parent/"summary_all_fields.csv")
    brass = summary.loc[summary.field.eq("brass")]
    if len(brass)!=1: raise ValueError("Expected one brass summary row")
    if "applied" in str(brass.iloc[0].get("registration","")).lower() or "check offset" in str(brass.iloc[0].get("registration","")).lower():
        raise ValueError("Offset may already be applied; stop to avoid double shift.")
    source_flag = str(brass.iloc[0].get("registration_flag", ""))
    if reg.get("final") != "registration":
        raise ValueError("Expected unchanged saved registration.")

    if a.historical_offset_um is not None:
        offset_args = ["--hypothesis-offset-um", *map(str, a.historical_offset_um)]
        offset_provenance = "Historical hypothesis; retrospective sensitivity analysis only"
    else:
        if source_flag != "OFFSET":
            raise ValueError("No eligible consensus. Supply an explicit historical offset for sensitivity analysis.")
        offset_args = ["--apply-check-offset"]
        offset_provenance = "Reported consensus hypothesis; not validated"
    npz = checkpoint/"results/Brass_registration_03B/multimodal_features_03B.npz"
    for variant, flag in [("saved",[]),("offset",offset_args)]:
        run([sys.executable,REPO/"src/export_afm_to_eds.py","--afm-field",field,"--eds-03b",npz,
             "--team-dir",out/f"afm_on_eds_{variant}","--unit-scale","1.0","--min-coverage","0.8",*flag],env)
    for name,mode in zip(NAMES[4:],["04","05"]): execute_notebook(name,mode,out,env,a.timeout)

    afm = pd.read_csv(field/"decision_table.csv")
    e = pd.read_csv(out/"plan05/eds_informed_recommendations.csv")
    offset_m = json.loads((out/"afm_on_eds_offset/afm_on_eds_grid.json").read_text())
    ml_m = json.loads((out/"ml04/ml_metadata_04.json").read_text())
    plan_m = json.loads((out/"plan05/measurement_plan_metadata.json").read_text())
    if ml_m.get("afm_reviewed") is not False or ml_m.get("afm_preview") is not True:
        raise RuntimeError("Preview review status not preserved")
    if plan_m.get("afm_reviewed") is not False or plan_m.get("afm_preview") is not True:
        raise RuntimeError("Planning preview review status not preserved")
    with np.load(npz,allow_pickle=False) as z: eds = {k:z[k] for k in z.files}
    x,y = eds["x_stage_sem_frame"],eds["y_stage_sem_frame"]
    dx,dy = np.diff(x),np.diff(y)
    if not (np.all(dx>0) and np.all(dy>0) and np.allclose(dx,dx[0]) and np.allclose(dy,dy[0]) and np.isclose(dx[0],dy[0])):
        raise ValueError("Brass preview expects ascending uniform square EDS cells")
    table,audit = match_candidates(afm,e,float(dx[0]),offset_m["afm_offset_um"])
    table.to_csv(out/"unified_candidates_preview.csv",index=False)
    audit.to_csv(out/"candidate_match_sensitivity.csv",index=False)
    with np.load(out/"afm_on_eds_offset/afm_on_eds_grid.npz",allow_pickle=False) as z: shifted = {k:z[k] for k in z.files}
    with np.load(out/"afm_on_eds_saved/afm_on_eds_grid.npz",allow_pickle=False) as z: saved = {k:z[k] for k in z.files}
    common = shifted["valid"] & saved["valid"]
    if not common.any(): raise RuntimeError("Registration variants have no common coverage")
    with Image.open(raw/"data/Brass/SEM_BSD_AFM/sem_secondary_electron.tif") as img: se = np.asarray(img).copy()
    plot_decision_map(afm,e,eds,shifted,reg["ref_grid"],se,out/"unified_decision_map_preview.png",len(table))
    with np.load(out/"ml04/ml_features_04.npz",allow_pickle=False) as z:
        if not np.array_equal(z["afm_measured_valid"],shifted["valid"]): raise RuntimeError("Notebook 04 did not retain the AFM mask")
    if len(table) != len(afm)+len(e)-int((table.match_status=="Match under both variants").sum()):
        raise RuntimeError("Candidate count inconsistency")
    survey = pd.read_csv(out/"plan05/survey_recommendations.csv")
    comparison = []
    for name, new in [("eds_informed_recommendations.csv",e),("survey_recommendations.csv",survey)]:
        old_path = raw/"results/Brass_measurement_planning_05"/name
        if old_path.is_file():
            old = pd.read_csv(old_path)
            keys = ["x_eds_pixel","y_eds_pixel"]
            comparison.append(dict(plan=name,baseline_available=True,baseline_count=len(old),preview_count=len(new),
                                   same_roi_positions=old[keys].equals(new[keys])))
        else:
            comparison.append(dict(plan=name,baseline_available=False,preview_count=len(new)))
    pd.DataFrame(comparison).to_csv(out/"baseline_comparison.csv",index=False)
    input_files = [checkpoint/"results"/folder/f for folder,files in CHECKPOINT.items() for f in files]
    input_files += [field/"decision_table.csv",field/"exports/registration.json",field/"exports/afm_on_ref_grid_um.npy",
                    field/"exports/afm_valid_mask_on_ref.npy",field.parent/"summary_all_fields.csv"]
    input_files += [NOTEBOOKS/n for n in NAMES]
    input_files += [raw/"data/Brass/SEM_BSD_AFM/sem_secondary_electron.tif",
                    REPO/"src/run_brass_preview.py", REPO/"src/afmflow/brass_preview.py",REPO/"src/export_afm_to_eds.py",
                    REPO/"src/afmflow/eds_bridge.py",REPO/"src/run_afm.py"]
    input_files += sorted((REPO/"src/afmflow").glob("*.py"))
    artifacts = sorted(p for p in out.rglob("*") if p.is_file() and not p.is_symlink() and "data" not in p.relative_to(out).parts and "metadata" not in p.relative_to(out).parts)
    versions = {}
    for name in ["numpy","pandas","scipy","scikit-learn","matplotlib","Pillow","nbconvert","ipykernel","tifffile"]:
        try: versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name]="not installed"
    manifest = dict(status="completed PROVISIONAL brass preview",registration_validated=False,afm_reviewed=False,
                    stage_unit="unverified; assumed um",input_mode="raw inclusion preview" if a.prepare_eds else "existing EDS checkpoint",
                    eds_root=str(raw),afm_field=str(field),offset_um=offset_m["afm_offset_um"],
                    offset_mode=offset_m.get("offset_mode"),
                    offset_provenance=offset_provenance,
                    source_registration_flag=source_flag,
                    registration_policy=offset_m.get("registration_policy"),
                    saved_cells=int(saved["valid"].sum()),offset_cells=int(shifted["valid"].sum()),
                    common_cells=int(common.sum()),median_absolute_height_difference_nm=float(1000*np.median(np.abs(saved["height"][common]-shifted["height"][common]))),
                    afm_candidates=len(afm),eds_informed_candidates=len(e),survey_candidates=len(survey),unified_candidate_records=len(table),
                    matched_both_variants=int((table.match_status=="Match under both variants").sum()),
                    possible_overlaps=int((table.match_status=="Possible registration-dependent overlap").sum()),
                    python=sys.version,versions=versions,elapsed_s=round(time.time()-start,2),
                    input_sha256={str(p):sha256(p) for p in sorted(set(input_files))},
                    output_sha256={str(p.relative_to(out)):sha256(p) for p in artifacts if p.is_file()})
    (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in manifest.items() if k not in ("input_sha256","output_sha256")},indent=2))
    print("Completed:", out)

if __name__ == "__main__":
    main()
