"""Task 1.17 v4 analysis. Results are candidate statistics, not labeled grains."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.segmentation import find_boundaries
from park import load_park
from scramble_test import (METHODS, count_method, segmentation, phase_surrogate,
                           iaaft_surrogate, empirical_test, bh_q, by_q, scramble_test)

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "organiser"
MATERIALS = ("HZO", "HfO2", "ZrO2")
SETTINGS = [(m,s) for m, settings in METHODS.items() for s in settings]
SOURCE_FILES = ("PLAN.md", "park.py", "scramble_test.py", "analysis.py")


def file_for(material, position, mode="SDM", channel="Z Height", direction="Forward"):
    found = sorted((DATA/material/f"Position {position}"/mode).glob(f"*{channel}_{direction}*.tiff"))
    if len(found) != 1: raise RuntimeError(f"expected 1 file for {material}/{position}/{mode}/{channel}/{direction}, got {len(found)}")
    return found[0]


def load_image(material, position, mode="SDM", channel="Z Height", direction="Forward"):
    return load_park(str(file_for(material,position,mode,channel,direction)))[0]


def source_hashes():
    return {f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in SOURCE_FILES}


def freeze():
    manifest={"sources":source_hashes(),"development":"Position 1, each material, SDM forward height","held_out":"Positions 2 and 3","methods":{k:list(v) for k,v in METHODS.items()},"surrogates_per_family":40,"seed":117400}
    (HERE/"freeze.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("frozen", hashlib.sha256((HERE/"freeze.json").read_bytes()).hexdigest())


def check_freeze():
    manifest=json.loads((HERE/"freeze.json").read_text())
    if manifest["sources"] != source_hashes(): raise RuntimeError("source hash changed after freeze; held-out run refused")
    return manifest


def all_counts(a):
    return np.array([count_method(a,m,s) for m,s in SETTINGS],float)


def boundary_stats(a, labels):
    """Area and gradient contrast for each non-edge candidate region."""
    grad=np.hypot(ndi.sobel(a.astype(float),axis=0),ndi.sobel(a.astype(float),axis=1))
    norm=float(np.median(grad))+1e-12
    edge_ids=np.unique(np.r_[labels[0],labels[-1],labels[:,0],labels[:,-1]])
    ids, areas=np.unique(labels,return_counts=True)
    rows=[]
    for id_,area in zip(ids,areas):
        if id_<=0 or id_ in edge_ids or area<10: continue
        mask=labels==id_
        ring=ndi.binary_dilation(mask)&(~mask)
        if not ring.any(): continue
        rows.append((int(id_),int(area),float(np.median(grad[ring])/norm)))
    return rows


def grain_test(a, twin_images, real_labels):
    real=boundary_stats(a,real_labels)
    null={}
    for family, images in twin_images.items():
        pool=[]
        for twin in images:
            labels=segmentation(twin,"spacing",12)
            pool.extend(boundary_stats(twin,labels))
        null[family]=np.asarray([(area,contrast) for _,area,contrast in pool],float)
    output=[]
    for id_,area,contrast in real:
        row={"id":id_,"area_px":area,"boundary_contrast":contrast}
        for family in ("phase","iaaft"):
            x=null[family]
            match=x[(x[:,0]>=area/2)&(x[:,0]<=area*2),1] if len(x) else np.array([])
            if len(match)<100: match=x[:,1] if len(x) else np.array([])
            row[f"p_{family}"]=float((1+(match>=contrast).sum())/(1+len(match)))
        output.append(row)
    for family in ("phase","iaaft"):
        if output:
            q=by_q([r[f"p_{family}"] for r in output])
            for row,qi in zip(output,q): row[f"q_{family}"]=float(qi)
    for row in output:
        row["survives"]=(row["q_phase"]<=.05 and row["q_iaaft"]<=.05)
    return output,{k:int(len(v)) for k,v in null.items()}


def process_field(material,position,n=40):
    a=load_image(material,position)
    seed=117400+1000*position+MATERIALS.index(material)*100
    rng=np.random.default_rng(seed)
    real=all_counts(a)
    twins={}; matrix={}; errors=[]
    for family in ("phase","iaaft"):
        images=[]; vals=np.empty((n+1,len(SETTINGS)),float); vals[0]=real
        for i in range(n):
            if family=="phase": b=phase_surrogate(a,rng)
            else:
                b,e=iaaft_surrogate(a,rng)
                errors.append(e)
            images.append(b)
            vals[i+1]=all_counts(b)
        twins[family]=images
        matrix[family]=vals
    tests={family:empirical_test(vals) for family,vals in matrix.items()}
    labels=segmentation(a,"spacing",12)
    grains,pools=grain_test(a,twins,labels)
    result={"material":material,"position":position,"real_count":real.tolist(),"family_tests":tests,
            "iaaft_median_spectrum_relative_error":float(np.median(errors)),"candidate_grains":len(grains),
            "surviving_grains":int(sum(r["survives"] for r in grains)),"null_boundary_pool_sizes":pools}
    return result,matrix,grains,labels


def write_csv(path,rows):
    if not rows:return
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def corroborate(material,position,labels,grains):
    survivors=[r for r in grains if r["survives"]]
    if not survivors:return []
    height_back=load_image(material,position,direction="Backward")
    pfm_amp=load_image(material,position,mode="PFM",channel="Aux2 In")
    pfm_phase=load_image(material,position,mode="PFM",channel="Aux3 In")
    channels={"backward_height":height_back,"PFM_amplitude":pfm_amp,"PFM_phase":pfm_phase}
    rng=np.random.default_rng(117900+position+MATERIALS.index(material)*100)
    out=[]
    for row in survivors:
        ring=ndi.binary_dilation(labels==row["id"]) & (labels!=row["id"])
        for name,a in channels.items():
            grad=np.hypot(ndi.sobel(a.astype(float),0),ndi.sobel(a.astype(float),1))
            grad/=np.median(grad)+1e-12
            target=float(np.median(grad[ring]))
            shifts=[]
            for _ in range(100):
                dy=int(rng.integers(32,a.shape[0]-32));dx=int(rng.integers(32,a.shape[1]-32))
                shifted=np.roll(ring,(dy,dx),axis=(0,1))
                shifts.append(float(np.median(grad[shifted])))
            out.append({"material":material,"position":position,"grain_id":row["id"],"channel":name,
                        "actual":target,"shift_mean":float(np.mean(shifts)),"gain":target-float(np.mean(shifts)),
                        "shift_p":float((1+np.sum(np.array(shifts)>=target))/101)})
    return out


def run_fields(stage):
    if stage=="final":check_freeze()
    positions=(1,) if stage=="development" else (2,3)
    results=[]; grain_rows=[]; count_rows=[]; corroboration=[]
    for material in MATERIALS:
        for position in positions:
            result,matrix,grains,labels=process_field(material,position)
            results.append(result)
            for g in grains: grain_rows.append({"material":material,"position":position,**g})
            for family,vals in matrix.items():
                for i,row in enumerate(vals):
                    for (method,setting),value in zip(SETTINGS,row):
                        count_rows.append({"material":material,"position":position,"family":family,
                                           "image":"real" if i==0 else f"twin_{i:02d}","method":method,"setting":setting,"count_or_proxy":value})
            corroboration.extend(corroborate(material,position,labels,grains))
            print(stage,material,position,"p",result["family_tests"]["phase"]["p"],result["family_tests"]["iaaft"]["p"],
                  "candidates",len(grains),"survive",result["surviving_grains"],flush=True)
    if stage=="final":
        for family in ("phase","iaaft"):
            q=bh_q([r["family_tests"][family]["p"] for r in results])
            for r,qi in zip(results,q):r["family_tests"][family]["q_across_fields"]=float(qi)
    (HERE/f"{stage}_summary.json").write_text(json.dumps(results,indent=2)+"\n")
    write_csv(HERE/f"{stage}_counts.csv",count_rows)
    write_csv(HERE/f"{stage}_boundaries.csv",grain_rows)
    write_csv(HERE/f"{stage}_corroboration.csv",corroboration)
    return results


def synthetic_image(size,contrast,seed,background,noise):
    """Jittered known Voronoi cells, peak-at-center signal, measured-texture noise."""
    rng=np.random.default_rng(seed)
    gy=np.arange(size/2,256,size);gx=np.arange(size/2,256,size)
    points=np.array([(y+rng.uniform(-.12,.12)*size,x+rng.uniform(-.12,.12)*size) for y in gy for x in gx])
    yy,xx=np.mgrid[:256,:256]
    distance,index=cKDTree(points).query(np.c_[yy.ravel(),xx.ravel()],k=1,workers=1)
    labels=(index.reshape(256,256)+1).astype(np.int32)
    d=distance.reshape(256,256)
    grain_signal=np.exp(-.5*(d/(size*.34))**2)
    grain_signal=(grain_signal-grain_signal.mean())/grain_signal.std()
    boundary=ndi.gaussian_filter(find_boundaries(labels,mode="thick").astype(float),.8)
    boundary=(boundary-boundary.mean())/(boundary.std()+1e-12)
    signal=.8*grain_signal-.2*boundary
    bg=phase_surrogate(background,rng);bg=(bg-bg.mean())/(bg.std()+1e-12)
    nt=phase_surrogate(noise,rng);nt=(nt-nt.mean())/(nt.std()+1e-12)
    noise_ratio=float(noise.std()/max(background.std(),1e-12))
    image=bg+contrast*signal+noise_ratio*nt
    edge=np.unique(np.r_[labels[0],labels[-1],labels[:,0],labels[:,-1]])
    truth=int(np.sum(~np.isin(np.arange(1,labels.max()+1),edge)))
    return image,labels,truth


def run_synthetic():
    # Position 1 only: no held-out data or tuning information is read here.
    a=load_image("HZO",1)
    b=load_image("HZO",1,direction="Backward")
    background=(a+b)/2
    noise=(a-b)/2
    results=[]; examples=[]
    checkpoint=HERE/"synthetic_trials.jsonl"
    if checkpoint.exists():
        for line in checkpoint.read_text().splitlines():
            if line:results.append(json.loads(line))
    done={(r["size"],r["contrast"],r["trial"]) for r in results}
    with checkpoint.open("a") as f:
        for size in (12,20,32):
            for contrast in (0,.5,1,2):
                for trial in range(20):
                    if (size,contrast,trial) in done:continue
                    image,labels,truth=synthetic_image(size,contrast,117000+size*1000+int(contrast*100)*20+trial,background,noise)
                    count=count_method(image,"spacing",12)
                    test=scramble_test(image,lambda x:count_method(x,"spacing",12),n=40,seed=900000+size*1000+int(contrast*100)*20+trial)
                    positive=test["verdict"]=="distinguishable from both controls"
                    row={"size":size,"contrast":contrast,"trial":trial,"truth":truth,"count":count,
                         "relative_error":float(abs(count-truth)/max(truth,1)),"positive":positive,
                         "near_truth":bool(abs(count-truth)/max(truth,1)<=.2),
                         "phase_p":test["surrogates"]["phase"]["p"],"iaaft_p":test["surrogates"]["iaaft"]["p"]}
                    f.write(json.dumps(row)+"\n");f.flush();results.append(row)
                    if trial%5==4: print("synthetic",size,contrast,trial+1,"/20",flush=True)
    for size in (12,20,32):
        for contrast in (0,.5,1,2):
            image,_,truth=synthetic_image(size,contrast,117000+size*1000+int(contrast*100)*20,background,noise)
            all_methods=[{"method":m,"setting":s,"value":count_method(image,m,s)} for m,s in SETTINGS]
            examples.append({"size":size,"contrast":contrast,"truth":truth,"counts":all_methods})
    (HERE/"synthetic_examples.json").write_text(json.dumps(examples,indent=2)+"\n")
    summary=[]
    for size in (12,20,32):
        for contrast in (0,.5,1,2):
            x=[r for r in results if r["size"]==size and r["contrast"]==contrast]
            summary.append({"size_px":size,"contrast_x_background_sd":contrast,"n":len(x),
                            "scramble_positive_rate":float(np.mean([r["positive"] for r in x])),
                            "count_near_truth_rate":float(np.mean([r["near_truth"] for r in x])),
                            "joint_rate":float(np.mean([r["positive"] and r["near_truth"] for r in x])),
                            "median_count_error":float(np.median([r["relative_error"] for r in x]))})
    write_csv(HERE/"synthetic_summary.csv",summary)
    return summary


def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("development","freeze","final","synthetic"));args=p.parse_args()
    if args.stage=="freeze":freeze()
    elif args.stage=="synthetic":run_synthetic()
    else:run_fields(args.stage)
if __name__=="__main__":main()
