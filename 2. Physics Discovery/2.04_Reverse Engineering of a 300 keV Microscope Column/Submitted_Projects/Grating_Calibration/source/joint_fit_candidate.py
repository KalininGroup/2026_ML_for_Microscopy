"""Prototype L1 calibration: paired beam-centre response plus camera grid scale/rotation.
One capped robust fit; forward surrogate uses public NominalModel only.
Results are frozen before independent scoring. The 90-degree ambiguity is explicit.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from tem_twin3.column_oracle.identifiability import NominalModel
from tem_twin3.column_oracle.score import prior_sigma

def wrap90(x):
    return (x + np.pi / 4) % (np.pi / 2) - np.pi / 4

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--paired",type=Path,required=True)
    ap.add_argument("--grid",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--submission",type=Path,required=True)
    ap.add_argument("--tilt",type=Path)
    ap.add_argument("--tilt-sigma-m",type=float,default=2e-6)
    ap.add_argument("--acquisitions-total",type=int)
    args=ap.parse_args()
    paired=json.loads(args.paired.read_text())
    grid=json.loads(args.grid.read_text())
    assert paired["seed"]==grid["seed"]
    tilt=json.loads(args.tilt.read_text()) if args.tilt else None
    tc=np.array([r["symmetric_shift_m"] for r in tilt["results"]]) if tilt else np.empty((0,2))
    tt=np.array([r["axis"]!="x_half" for r in tilt["results"]]) if tilt else np.zeros(0,dtype=bool)
    ts=np.maximum(args.tilt_sigma_m,2*np.abs(np.array([r["even_m"] for r in tilt["results"]]))) if tilt else np.empty((0,2))
    start=time.monotonic()
    model=NominalModel("L1")
    keys=sorted(model.base)
    v0=np.array([model.base[k] for k in keys])
    prior=np.array([prior_sigma(k,model.public_nominal[n]) for n,k in keys])
    a=paired["context"]["delta_unit"]
    cp=np.array([r["odd_mm_per_unit"][0] for r in paired["results"]])
    even=np.array([r["even_mm"][0] for r in paired["results"]])
    g=np.array([[np.log(r["mag"]),r["rotation_rad_mod90"]] for r in grid["results"]])
    ps=np.maximum(.03,2*np.abs(even)/a)
    gs=np.array([.02,.035]) # conservative, fixed before observing heldout fit
    pt=np.array([r["intermediate_lens"]<1.03 for r in paired["results"]])
    gt=np.array([r["setting_id"] not in {0,4,8,11} for r in grid["results"]])

    def configure(s, c3):
        model.reset()
        model.set_lens("c3_lens",c3)
        for k,v in s["lens"].items():
            model.set_lens(k,v)
        for k,xy in s["deflector"].items():
            model.set_deflector(k,*xy)
    calls=0
    def forward(x):
        nonlocal calls
        calls+=1
        model.set_params(dict(zip(keys,v0+prior*x,strict=True)))
        pv=[]
        gv=[]
        for p in paired["results"]:
            cam=[]
            for sign in (1,-1):
                delta=sign*a
                xy=(delta,0) if p["axis"]=="x" else (0,delta)
                configure({"lens":{"intermediate_lens":p["intermediate_lens"]},
                           "deflector":{p["deflector"]:xy}}, paired["context"]["c3"])
                v,_=model.observables()
                cam.append(v[4:6]*1000)
            pv.append((cam[0]-cam[1])/(2*a))
        for q in grid["results"]:
            configure(q["settings"],grid["c3"])
            v,_=model.observables()
            gv.append(v[9:11])
        tv=[];cache={}
        if tilt:
            for row in tilt["results"]:
                key=(row["intermediate_lens"],row["axis"])
                if key not in cache:
                    axis="x" if row["axis"]=="x_half" else row["axis"]
                    command=np.array(tilt["commands"][axis])*(.5 if row["axis"]=="x_half" else 1.)
                    cam=[]
                    for sign in (1,-1):
                        configure({"lens":{"intermediate_lens":row["intermediate_lens"]},"deflector":{}},1.)
                        model.set_specimen(False)
                        model.set_deflector("beam_deflector_upper",*(command[:2]*sign))
                        model.set_deflector("beam_deflector_lower",*(command[2:]*sign))
                        value,_=model.observables();cam.append(value[4:6])
                    cache[key]=(cam[0]-cam[1])/2
                tv.append(cache[key])
        return np.array(pv),np.array(gv),np.array(tv).reshape(-1,2)
    def difference(p,v):
        # Use the same explicitly measured nominal camera frame for both branches.
        # Cancels an unknown common log-scale and common rotation offset.
        griderr=(v-v[0])-(g-g[0])
        griderr[:,1]=wrap90(griderr[:,1])
        return p-cp,griderr
    def residual(x):
        p,v,t=forward(x)
        e1,e2=difference(p,v)
        ang=e2[gt,1]
        # Two periodic coordinates: the loss stays continuous across the 90° cut.
        return np.r_[(e1[pt]/ps[pt]).ravel(),e2[gt,0]/gs[0],
                     np.sin(4*ang)/(4*gs[1]),(1-np.cos(4*ang))/(4*gs[1]),((t-tc)[tt]/ts[tt]).ravel(),x]

    def jacobian(x):
        columns=[]
        h=.025 # absolute step in units of the public prior, not relative to near-zero x
        for i in range(len(x)):
            u=x.copy()
            v=x.copy()
            u[i]+=h
            v[i]-=h
            columns.append((residual(u)-residual(v))/(2*h))
        return np.column_stack(columns)
    def norm(y):
        return float(np.sqrt(np.mean(y*y)))
    def metrics(p,v,t=None):
        ep,eg=difference(p,v)
        metrics={"beam_train_rmse_mm_unit":norm(ep[pt]),
                "beam_heldout_rmse_mm_unit":norm(ep[~pt]),
                "grid_train_log_mag_rmse":norm(eg[gt,0]),
                "grid_heldout_log_mag_rmse":norm(eg[[4,8,11],0]),
                "grid_train_rot_rmse_deg":float(np.rad2deg(norm(eg[gt,1]))),
                "grid_heldout_rot_rmse_deg":float(np.rad2deg(norm(eg[[4,8,11],1])))}
        test_grid=eg[[4,8,11]]
        metrics["heldout_beam_noise_interval_coverage"]=float(np.mean(np.abs(ep[~pt])<=1.96*ps[~pt]))
        metrics["heldout_grid_noise_interval_coverage"]=float(np.mean(np.abs(test_grid)<=1.96*gs))
        metrics["coverage_note"]="Declared-noise-only predictive coverage, not parameter coverage; no hidden labels used."
        if tilt:
            err=t-tc
            metrics["tilt_train_rmse_m"]=norm(err[tt])
            metrics["tilt_half_heldout_rmse_m"]=norm(err[~tt])
            metrics["tilt_half_noise_interval_coverage"]=float(np.mean(np.abs(err[~tt])<=1.96*ts[~tt]))
        return metrics
    z=np.zeros(len(keys))
    baseline=metrics(*forward(z))
    result=least_squares(residual,z,bounds=(-2.5,2.5),jac=jacobian,
                         loss="soft_l1",f_scale=2,max_nfev=10,verbose=2)
    fitted=metrics(*forward(result.x))
    dJ=result.jac[:-(len(keys))]
    _,singular,vt=np.linalg.svd(dJ,full_matrices=False)
    post=np.sqrt(np.diag(np.linalg.inv(dJ.T@dJ+np.eye(len(keys)))))
    # Deliberately conservative, as this approximation does not include transfer-map bias.
    # It is not calibrated coverage. The heldout camera usage is not used to choose intervals.
    uncertainty=np.maximum(post,.85)
    estimates={}
    identifying={}
    for i,(n,k) in enumerate(keys):
        estimates.setdefault(n,{})[k]=[float(v0[i]+prior[i]*result.x[i]),float(prior[i]*uncertainty[i])]
        identifying[n+"."+k]="coarse" if post[i] < .50 else "not"
    report={"seed":paired["seed"],"baseline":baseline,"joint":fitted,"beam_test_lens":1.03,
            "grid_test_settings":[4,8,11], "grid_anchor_setting":0, "bias_handling":"subtract nominal-setting observation","n_fit_exposures":(19+int(np.sum(gt))),
            "n_acquisitions":paired["n_exposures"]+grid["n_exposures"],
            "singular_values":singular.tolist(),"effective_directions_gt1":int(np.sum(singular>1)),
            "solver_status":int(result.status),"solver_message":result.message,"calls":calls,
            "elapsed_s":time.monotonic()-start,
            "variant":"baseline_plus_known_tilt" if tilt else "baseline_metadata_corrected",
            "tilt_training_frames":20 if tilt else 0,"tilt_holdout_frames":8 if tilt else 0,
            "tilt_sigma_floor_m":args.tilt_sigma_m if tilt else None,
            "weak_directions":[{"singular_value":float(singular[j]),"loadings":[{"parameter":".".join(keys[i]),"coefficient":float(vt[j,i])} for i in np.argsort(abs(vt[j]))[-5:][::-1]]} for j in range(-min(3,len(keys)),0)],"model_bias_note":"unchecked transfer error; interval minimum 0.85 prior. No fitted hidden values read."}
    report["n_acquisitions"]=(paired["n_exposures"]+grid["n_exposures"]+(tilt["n_exposures"] if tilt else 0))
    if args.acquisitions_total is not None:
        if args.acquisitions_total<report["n_acquisitions"]:raise ValueError("Acquisitions cannot exclude measured frames")
        report["n_acquisitions"]=args.acquisitions_total
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    args.submission.write_text(json.dumps({"level":"L1","seed":paired["seed"],"team":"L1 differential camera calibration",
        "estimates":estimates,"identifiability":identifying,"acquisitions":report["n_acquisitions"]},indent=2,sort_keys=True)+"\n")
    print(json.dumps(report,indent=2),flush=True)
if __name__=="__main__":
    main()
