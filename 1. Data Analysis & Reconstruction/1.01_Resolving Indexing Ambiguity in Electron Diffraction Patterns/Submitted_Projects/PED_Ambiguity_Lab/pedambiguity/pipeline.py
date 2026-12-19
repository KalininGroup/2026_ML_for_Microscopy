"""Common synchronous batch engine used by CLI and local browser UI."""
from pathlib import Path
import hashlib,json,csv,time,traceback
import numpy as np
from PIL import Image,ImageDraw
from .io import patterns
from .crystal import Crystal,T
from .peaks import detect
from .index import index
from .ambiguity import resolve
DEFAULTS=dict(calibration=.00583,voltage_kv=200,precession_deg=1.,tolerance_px=2.,snr=5.,limit=0,max_spots=80,seed_limit=1100,mode="kinematic",exchange=True,center_x=None,center_y=None,beam_exclusion_px=10.)
def validated(cfg):
    p={**DEFAULTS,**cfg}
    for k in ("calibration","voltage_kv","precession_deg","tolerance_px","snr","beam_exclusion_px"):
        p[k]=float(p[k])
        if not np.isfinite(p[k]):raise ValueError(f"Invalid {k}")
    if not 0<p["calibration"]<=.2 or not 10<=p["voltage_kv"]<=1000 or not 0<=p["precession_deg"]<=5 or not .3<=p["tolerance_px"]<=8 or not 2<=p["snr"]<=100 or not 2<=p["beam_exclusion_px"]<=100:raise ValueError("Calibration, voltage, angle or thresholds outside supported range")
    for k in ("limit","max_spots","seed_limit"):p[k]=int(p[k])
    if not 0<=p["limit"]<=1000000 or not 8<=p["max_spots"]<=150 or not 100<=p["seed_limit"]<=5000:raise ValueError("Invalid run limits")
    if p["mode"] not in ("geometry","kinematic","dynamic"):raise ValueError("Unknown evidence mode")
    if not isinstance(p["exchange"],bool):raise ValueError("exchange must be boolean")
    if (p["center_x"] is None)!=(p["center_y"] is None):raise ValueError("Supply both beam center coordinates or neither")
    if p["center_x"] is not None:
        for k in ["center_x","center_y"]:
            p[k]=float(p[k])
            if not np.isfinite(p[k]):raise ValueError("Invalid center")
    return p
def sha256(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write_csv(path,rows,columns=None):
    cols=columns or list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction="ignore");w.writeheader();w.writerows(rows)
def clean_image(im):
    lo,hi=np.percentile(im,[5,99.8]);a=np.log1p(np.maximum(im-lo,0));upper=max(1e-8,np.log1p(max(hi-lo,0)))
    return Image.fromarray(np.uint8(np.clip(a/upper,0,1)*255)).convert("RGB")
def display(im,peaks,center,selected,path):
    img=clean_image(im);d=ImageDraw.Draw(img)
    for i,p in enumerate(peaks):
        x,y=p["x"],p["y"];r=4
        d.ellipse((x-r,y-r,x+r,y+r),outline="#55e6b4" if i in selected else "#f3b963",width=1)
    x,y=center;d.line((x-6,y,x+6,y),fill="#7ed8fa");d.line((x,y-6,x,y+6),fill="#7ed8fa")
    img.thumbnail((768,768));img.save(path)
def analyze_peaks(cr,pk,center,p,number,name,spot_ids=None):
    row=dict(frame=number,source=name,detected=len(pk),paired=0,status="not_evaluable",branch="",reason="",geom_rms_A=None,geom_rms_B=None,intensity_rms_A=None,intensity_rms_B=None,inequivalent=0,preview="",center_x=center[0],center_y=center[1])
    fit=index(cr,pk,center,p["calibration"],p["voltage_kv"],p["precession_deg"],p["tolerance_px"],p["seed_limit"]);sel={};detail=None
    if fit is not None:
        row.update(paired=len(fit["ix"]),geom_rms_A=float(fit["rms"][0]),geom_rms_B=float(fit["rms"][1]),proposal_count=fit["proposal_count"])
        a=resolve(cr,fit,pk,p["mode"],p["voltage_kv"],p["precession_deg"],p["calibration"],p["exchange"])
        detail=dict(frame=number,orientation_A=fit["R"][0].tolist(),orientation_B=fit["R"][1].tolist(),offsets=fit["offset"].tolist(),**a)
        row.update({k:v for k,v in a.items() if k!="scenarios"})
        sel={int(j):h for j,h in zip(fit["ix"],fit["h"])}
    else:row["reason"]="No adequate initial rotation/assignment; no HKL forced"
    spots=[]
    for j,spot in enumerate(pk):
        rec=dict(frame=number,spot=j+1 if spot_ids is None else spot_ids[j],**spot,h_A="",k_A="",l_A="",h_B="",k_B="",l_B="")
        if j in sel:
            h=sel[j];hb=h@T.T
            rec.update(dict(zip(["h_A","k_A","l_A","h_B","k_B","l_B"],[int(x) for x in np.r_[h,hb]])))
        spots.append(rec)
    return row,spots,detail,sel
def run(files,cif,output,config,progress=lambda x:None):
    p=validated(config);out=Path(output);out.mkdir(parents=True,exist_ok=True);(out/"previews").mkdir(exist_ok=True)
    cr=Crystal(cif);frames=[];spots=[];details=[];t=time.monotonic()
    inputs=[*map(Path,files),Path(cif)]
    manifest=dict(version="0.1.2",parameters=p,cell_basis_A=cr.D.tolist(),reciprocal_basis_Ainv=cr.B.tolist(),intensity_model=cr.intensity_note,input_files=[dict(name=f.name,size=f.stat().st_size,sha256=sha256(f)) for f in inputs],warning="Candidate assignments only. No quantitative intensity or independent indexing certification. A/C is a local hypothesis pair, not absolute A/C axis classification.")
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    for number,(name,im) in enumerate(patterns(files),1):
        if p["limit"] and number>p["limit"]:break
        row=dict(frame=number,source=name,detected=0,paired=0,status="not_evaluable",branch="",reason="",geom_rms_A=None,geom_rms_B=None,intensity_rms_A=None,intensity_rms_B=None,inequivalent=0,preview="")
        try:
            center=None if p["center_x"] is None else (p["center_x"],p["center_y"])
            if center is not None and not (0<=center[0]<im.shape[1] and 0<=center[1]<im.shape[0]):raise ValueError("Beam center outside image")
            center,pk=detect(im,center,p["max_spots"],p["snr"],p["beam_exclusion_px"])
            row,recs,detail,sel=analyze_peaks(cr,pk,center,p,number,name)
            spots.extend(recs)
            if detail is not None:details.append(detail)
            prev=f"previews/{number:06d}.png";display(im,pk,center,sel,out/prev);row["preview"]=prev
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as e:
            row.update(status="error",branch="",reason=str(e))
        frames.append(row)
        # Checkpoint outputs after each frame, so interrupted work is inspectable.
        write_csv(out/"frames.csv",frames);write_csv(out/"observed_spots.csv",spots)
        (out/"branch_evidence.json").write_text(json.dumps(details,indent=2))
        progress(dict(processed=number,elapsed_s=round(time.monotonic()-t,1),row=row))
    if not frames:raise ValueError("Input yielded no frames")
    summary=dict(processed=len(frames),candidate_indexed=sum(r["paired"]>=6 for r in frames),conditional_preferences=sum(r["status"]=="conditional_preference" for r in frames),unresolved=sum(r["status"] in ("unresolved","not_evaluable") for r in frames),errors=sum(r["status"]=="error" for r in frames),observed_spots=len(spots),certified=0,output=str(out))
    (out/"summary.json").write_text(json.dumps(summary,indent=2));return summary
