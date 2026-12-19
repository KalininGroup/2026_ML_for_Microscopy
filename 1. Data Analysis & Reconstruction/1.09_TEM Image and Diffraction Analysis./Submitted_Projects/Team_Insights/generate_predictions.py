"""Regenerate challenge predictions from original saved baseline fits + optional public patterns.

Never overwrites the original submission. CTF regeneration uses historical clipping
explicitly. This does not regenerate the original raw TEM fits or verify hidden truth.
"""
import argparse
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from ctf_analysis import correct_ctf, FIT_SCORE_MIN

HERE = Path(__file__).resolve().parent
COLS = ["case","defocus_nm","astigmatism_nm","astigmatism_deg","specimen","a_A"]

def fingerprint(blob):
    return hashlib.sha256(blob).hexdigest()

def fmt(value):
    value=float(value)
    if not np.isfinite(value): raise ValueError("Nonfinite prediction")
    return f"{value:.8f}"

def ctf_part(baseline):
    df=pd.read_csv(baseline)
    required={"case","defocus_nm","astigmatism_nm","astigmatism_deg","score"}
    if not required.issubset(df): raise ValueError(f"Missing baseline fields: {required-set(df)}")
    if df.case.duplicated().any(): raise ValueError("Duplicate baseline case IDs")
    preds=[]; audit=[]
    for row in df.sort_values("case").to_dict("records"):
        score = None if pd.isna(row["score"]) else row["score"]
        out=correct_ctf(row["defocus_nm"],row["astigmatism_nm"],row["astigmatism_deg"],clip=True,fit_score=score)
        preds.append(dict(case=row["case"], defocus_nm=fmt(out["defocus_nm"]),
            astigmatism_nm=fmt(out["astigmatism_nm"]), astigmatism_deg=fmt(out["astigmatism_deg"]), specimen="", a_A=""))
        audit.append({"case":row["case"],**out})
    return preds,audit

def pattern_bytes(row, data_root, archive):
    rel=Path(str(row["file"]))
    if rel.is_absolute() or ".." in rel.parts: raise ValueError("Unsafe metadata path")
    if archive:
        suffix="/challenges/03-analysis-ground-truth/data/"+rel.as_posix()
        names=[n for n in archive.namelist() if ("/"+n).endswith(suffix)]
        if len(names)!=1: raise ValueError(f"Expected one matching archive entry for {rel}")
        info=archive.getinfo(names[0])
        if info.file_size>16*1024*1024: raise ValueError("Pattern exceeds limit")
        return archive.read(info)
    root=Path(data_root)
    paths=[root/rel,root/"data"/rel]
    path=next((p for p in paths if p.is_file()),None)
    if path is None: raise FileNotFoundError(rel)
    return path.read_bytes()

def diffraction_part(metadata, data_root, archive, au_method):
    import diffraction  # CTF-only mode does not require scikit-image
    meta=pd.read_csv(metadata)
    if meta.case.duplicated().any(): raise ValueError("Duplicate diffraction cases")
    preds=[]; audit=[]; hashes={}
    for row in meta.sort_values("case").to_dict("records"):
        raw=pattern_bytes(row,data_root,archive)
        hashes[row["case"]]=fingerprint(raw)
        with np.load(io.BytesIO(raw),allow_pickle=False) as npz:
            p=np.asarray(npz["pattern"],dtype=float)
        cal=float(row["k_per_px_invA"])
        if p.ndim!=2 or not np.isfinite(p).all() or p.mean()<=0 or not np.isfinite(cal) or cal<=0:
            raise ValueError(f"Invalid pattern/calibration: {row['case']}")
        result=diffraction.analyse_diffraction(p,cal)
        a=float(result["a_A"]); source="geometric-centre classifier"
        if au_method=="radial111" and result["specimen"]=="au":
            alternative=diffraction.refine_gold_lattice(p,cal)
            # Explicit alternative hypothesis; do not tune against hidden/nominal truth.
            if np.isfinite(alternative):
                a=float(alternative); source="experimental radial111"
        preds.append(dict(case=row["case"],defocus_nm="",astigmatism_nm="",astigmatism_deg="",specimen=result["specimen"],a_A=fmt(a)))
        audit.append(dict(case=row["case"],a_source=source,pattern_shape="x".join(map(str,p.shape)),**result))
    return preds,audit,hashes

def compare(new,saved_path):
    saved=pd.read_csv(saved_path,dtype=str,keep_default_na=False)
    if saved.case.duplicated().any(): raise ValueError("Duplicate saved case IDs")
    old=saved.set_index("case"); new=new.set_index("case")
    differences=[]
    for case in new.index:
        if case not in old.index:
            differences.append(dict(case=case,field="case",saved="",regenerated=case));continue
        for col in COLS[1:]:
            a,b=old.at[case,col],new.at[case,col]
            match=(a==b) if col=="specimen" or "" in (a,b) else abs(float(a)-float(b))<=1e-7
            if not match: differences.append(dict(case=case,field=col,saved=a,regenerated=b))
    return differences, sorted(set(old.index)-set(new.index))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",type=Path,default=HERE/"baseline_ctf_results.csv")
    p.add_argument("--metadata",type=Path,default=HERE/"diffraction_metadata.csv")
    src=p.add_mutually_exclusive_group()
    src.add_argument("--data-root",type=Path)
    src.add_argument("--challenge-zip",type=Path)
    p.add_argument("--au-method",choices=("classifier","radial111"),default="classifier")
    p.add_argument("--compare",type=Path,default=HERE/"predictions.csv")
    p.add_argument("--out-dir",type=Path,default=HERE/"regenerated")
    args=p.parse_args()
    out=args.out_dir.resolve()
    if out==HERE or (out/"predictions.csv").resolve()==args.compare.resolve():
        p.error("Output must be separate from the original saved predictions.")
    preds,audit=ctf_part(args.baseline); hashes={}
    if args.challenge_zip or args.data_root:
        if args.challenge_zip:
            with zipfile.ZipFile(args.challenge_zip) as archive:
                dp,da,hashes=diffraction_part(args.metadata,None,archive,args.au_method)
        else:
            dp,da,hashes=diffraction_part(args.metadata,args.data_root,None,args.au_method)
        preds+=dp;audit+=da
    table=pd.DataFrame(preds,columns=COLS)
    differences,skipped=compare(table,args.compare)
    out.mkdir(parents=True,exist_ok=True)
    table.to_csv(out/"predictions.csv",index=False)
    pd.DataFrame(audit).to_csv(out/"predictions_audit.csv",index=False)
    pd.DataFrame(differences,columns=["case","field","saved","regenerated"]).to_csv(out/"differences.csv",index=False)
    inputs = {"baseline":fingerprint(args.baseline.read_bytes()),"compare":fingerprint(args.compare.read_bytes())}
    for name in ("bias_model.json","ctf_analysis.py","diffraction.py","generate_predictions.py"):
        inputs[name]=fingerprint((HERE/name).read_bytes())
    if hashes: inputs["diffraction_metadata.csv"]=fingerprint(args.metadata.read_bytes())
    versions={}
    for package in ("numpy","pandas","scipy","scikit-image"):
        try:versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: versions[package]=None
    report=dict(rows_regenerated=len(table),field_differences=len(differences),not_regenerated=skipped,
        fit_score_threshold=FIT_SCORE_MIN,legacy_clipping=True,au_method=args.au_method,
        center_refinement=False,inputs_sha256=inputs,pattern_sha256=hashes,versions=versions,
        scope="Reproduction from stored baseline fits; not original acquisition or ground-truth validation.")
    (out/"predictions_manifest.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(f"Regenerated {len(table)} rows; {len(differences)} field differences; {len(skipped)} saved cases not regenerated.")
    print("Saved output:",out)
    print("Original baseline low scores:",[r["case"] for r in audit if r.get("fit_score") is not None and r["fit_score"]<FIT_SCORE_MIN])
    return int(bool(differences))

if __name__=="__main__":
    raise SystemExit(main())
