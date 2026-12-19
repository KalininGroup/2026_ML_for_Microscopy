"""Manual, measured-pixel spot review, with immutable automatic baseline."""
from pathlib import Path
import csv,json,uuid
from itertools import islice
from functools import lru_cache
from datetime import datetime,timezone
import numpy as np
from .io import patterns
from .crystal import Crystal
from .peaks import filtered,manual_peak
from .pipeline import analyze_peaks,clean_image,write_csv,display
from .visual import validate_view,view_png

FIELDS=("x","y","integer_x","integer_y","sigma_px","intensity","model_intensity","snr","sigma_x","sigma_y")
@lru_cache(maxsize=1)
def cached_pixels(signature,number):
    paths=[Path(x[0]) for x in signature]
    it=patterns(paths)
    try:name,im=next(islice(it,number-1,number))
    except StopIteration:raise ValueError("Original frame not found")
    finally:it.close()
    im.setflags(write=False)
    return name,im

def original_pixels(job,number):
    baseline=next((r for r in job["rows"] if r["frame"]==number),None)
    if baseline is None or baseline.get("status")=="error" or baseline.get("center_x") is None or baseline.get("center_y") is None:
        raise ValueError("Frame is not available for spot review")
    signature=tuple((str(x),x.stat().st_size,x.stat().st_mtime_ns) for x in map(Path,job["files"]))
    name,im=cached_pixels(signature,number)
    if name!=baseline["source"]:raise ValueError("Original frame order changed")
    return baseline,im

def frame_view(job,number,settings):
    settings=validate_view(settings)
    _,im=original_pixels(job,number)
    return view_png(im,settings)

def frame_inputs(job,number):
    baseline,im=original_pixels(job,number)
    out=job["dir"]/"output";original=[]
    with (out/"observed_spots.csv").open(encoding="utf-8",newline="") as f:
        for r in csv.DictReader(f):
            if int(r["frame"])==number:
                original.append(dict(spot=int(r["spot"]),matched=r["h_A"]!="",**{k:float(r[k]) for k in FIELDS}))
    path=out/"manual"/f"{number:06d}";path.mkdir(parents=True,exist_ok=True)
    return baseline,im,original,path

def editor(job,number):
    base,im,spots,path=frame_inputs(job,number)
    clean=path/"raw.png"
    if not clean.exists():clean_image(im).save(clean)
    latest=None
    if (path/"latest.json").exists():latest=json.loads((path/"latest.json").read_text(encoding="utf-8"))
    return dict(baseline=base,width=int(im.shape[1]),height=int(im.shape[0]),center=[base["center_x"],base["center_y"]],spots=spots,raw=f"manual/{number}/raw.png",latest=latest)

def revise(job,number,body):
    base,im,original,path=frame_inputs(job,number)
    excluded=body.get("excluded",[]);clicks=body.get("clicks",[]);view=validate_view(body.get("view"))
    if not isinstance(excluded,list) or not all(type(x) is int for x in excluded):raise ValueError("Invalid excluded spot IDs")
    if not set(excluded)<={r["spot"] for r in original}:raise ValueError("Unknown original spot ID")
    if not isinstance(clicks,list) or len(clicks)>100:raise ValueError("At most 100 manual proposals")
    if any(not isinstance(v,list) or len(v)!=2 or any(type(x) not in (float,int) or not np.isfinite(x) for x in v) for v in clicks):raise ValueError("Invalid manual click coordinates")
    p=job["config"];center=(base["center_x"],base["center_y"]);im,f,noise=filtered(im)
    excluded=set(excluded);used=[r for r in original if r["spot"] not in excluded]
    pk=[{k:r[k] for k in FIELDS} for r in used];ids=[r["spot"] for r in used];origin={r["spot"]:"automatic" for r in used}
    accepted=[];rejected=[];next_id=max((r["spot"] for r in original),default=0)+1
    # Explicit manual floor; manual selection cannot override a failed centroid fit.
    manual_snr=3.0
    for click in clicks:
        peak,reason=manual_peak(im,f,noise,*click,center,p["beam_exclusion_px"],snr=manual_snr)
        if peak is not None and any(np.hypot(peak["x"]-r["x"],peak["y"]-r["y"])<3 for r in original+accepted):
            peak=None;reason="Duplicates an original or previously added spot; use toggle to restore original"
        if peak is not None and len(pk)>=150:peak=None;reason="150 active spot cap"
        if peak is None:rejected.append(dict(click=click,reason=reason));continue
        ident=next_id;next_id+=1;pk.append(peak);ids.append(ident);origin[ident]="manual"
        accepted.append(dict(spot=ident,click=click,**peak))
    cr=Crystal(job["cif"])
    row,spots,detail,sel=analyze_peaks(cr,pk,center,p,number,base["source"],spot_ids=ids)
    for rec in spots:rec["origin"]=origin[rec["spot"]]
    for rec in accepted:rec["matched"]=any(s["spot"]==rec["spot"] and s["h_A"]!="" for s in spots)
    rev=uuid.uuid4().hex
    dest=path/rev;dest.mkdir()
    display(im,pk,center,sel,dest/"preview.png")
    write_csv(dest/"spots.csv",spots,columns=["frame","spot",*FIELDS,"h_A","k_A","l_A","h_B","k_B","l_B","origin"])
    # All clicks and reasons are retained, even failed fits. Baseline CSV is untouched.
    result=dict(revision=rev,frame=number,created_utc=datetime.now(timezone.utc).isoformat(),automatic=base,revised=row,excluded=sorted(excluded),clicks=clicks,accepted=accepted,rejected=rejected,manual_snr=manual_snr,display_settings_at_submission=view,match_ids=[s["spot"] for s in spots if s["h_A"]!=""],branch_evidence=detail,warning="Manual exploration; new orientation may relabel A/B. Not independent validation or certified HKL.")
    (dest/"audit.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    temp=path/"latest.tmp";temp.write_text(json.dumps(result,indent=2),encoding="utf-8");temp.replace(path/"latest.json")
    return result
