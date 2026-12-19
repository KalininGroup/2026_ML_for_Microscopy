"""First development MAP fit of 12 projection-lens parameters.
Public model + recorded camera observations only; never imports the oracle.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from datetime import datetime

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(os.environ["EDMORE"])
sys.path.insert(0, str(ROOT / "vendor" / "emtwin"))
from emtwin.MicroscopeBuilder import build
from emtwin.RaySim import RaySim

LENSES = ["diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2"]
PARAMS = ["gain", "half_width_mm", "z_mm"]
# Pilot discrepancy floors, not empirically calibrated uncertainties.
SIG_LOG_M = 0.015
SIG_ANGLE = 0.25
STEP = 0.003

def angle_diff(a, b):
    return (a - b + 45.0) % 90.0 - 45.0

def features(A):
    mag = float(np.sqrt(abs(np.linalg.det(A))))
    rot = float(np.degrees(np.arctan2(A[1,0]-A[0,1], A[0,0]+A[1,1])) % 90)
    if not np.isfinite(mag) or mag <= 0:
        raise ValueError("Invalid model magnification")
    return mag, rot

class Model:
    def __init__(self, nominal):
        self.nom = nominal
        self.scope = build(str(ROOT/"vendor"/"talos-twin"/"nexus"/"titan_3217_tem.yaml"))
        self.sim = RaySim(self.scope)
        self.sim.solve_design(verbose=False)
        # Check public solved strengths against the public nominal API, not hidden data.
        for name, p in nominal.items():
            if p.get("kind") == "lens":
                e = self.scope.element(name)
                np.testing.assert_allclose(e.params["peak_field"], p["peak_field_T_at_1"], rtol=1e-6, atol=1e-10)
        self.scope.element("c3_lens").params["peak_field"] *= 0.5
        self.sim.refresh()
        self.zs = self.scope.sample.z
        self.zd = self.scope.detector("bm_ceta").z
        source = self.sim.transfer(self.scope.source.z, self.zs)["M_kin"]
        X = source[:2,2:]
        if np.linalg.cond(X) > 1e8:
            raise ValueError("Ill-conditioned illumination map")
        self.K = np.linalg.solve(X.T, source[2:,2:].T).T
        self.mu = np.array([[1.,nominal[n]["half_width_mm"],nominal[n]["z_mm"]] for n in LENSES]).ravel()
        self.sd = np.array([[.05,.15*nominal[n]["half_width_mm"],2.] for n in LENSES]).ravel()
        self.calls=0

    def set_lenses(self, q, lens=None, excitation=1.):
        theta = (self.mu + self.sd*np.asarray(q)).reshape(4,3)
        for name,(gain,width,z) in zip(LENSES,theta):
            e=self.scope.element(name)
            e.params["peak_field"]=self.nom[name]["peak_field_T_at_1"]*gain*(excitation if name==lens else 1.)
            e.params["half_width"]=width*1e-3
            e.z=z*1e-3
            e.center[2]=e.z
        self.sim.refresh()

    def predict(self,q,row,mapping):
        self.set_lenses(q,row["lens"],float(row["excitation"]))
        tr=self.sim.transfer(self.zs,self.zd)
        A=tr["M_kin"][:2,:2]
        if mapping=="correlated":
            A=A+tr["M_kin"][:2,2:]@self.K
        self.calls+=1
        return features(A)

    def responses(self,q):
        # Nominal deflector geometry/gains, conditional on the estimated lenses.
        self.set_lenses(q)
        res={}
        for short in ["upper","lower"]:
            e=self.scope.element("image_deflector_"+short)
            cols=[]
            try:
                for axis in [0,1]:
                    pos=[]
                    for sign in [-1,1]:
                        e.params["field_x"]=sign*0.5e-4 if axis==0 else 0.
                        e.params["field_y"]=sign*0.5e-4 if axis==1 else 0.
                        self.sim.refresh()
                        tr=self.sim.transfer(self.zs,self.zd)
                        pos.append(np.asarray(tr["offset"])[:2]*1e3)
                    cols.append(pos[1]-pos[0])
                res[short]=np.column_stack(cols).tolist()
            finally:
                e.params["field_x"]=e.params["field_y"]=0.
                self.sim.refresh()
        return res

def data_residual(model,q,rows,mapping):
    r=[]
    for row in rows:
        m,a=model.predict(q,row,mapping)
        r.extend([np.log(m/row["magnification"])/SIG_LOG_M,angle_diff(a,row["rotation_mod90_deg"])/SIG_ANGLE])
    return np.asarray(r)

def diagnostics(model,q,rows,mapping):
    results=[]
    for row in rows:
        m,a=model.predict(q,row,mapping)
        results.append({"lens":row["lens"],"excitation":row["excitation"],"observed_magnification":row["magnification"],
                        "predicted_magnification":m,"relative_error":m/row["magnification"]-1.,
                        "observed_rotation_mod90_deg":row["rotation_mod90_deg"],"predicted_rotation_mod90_deg":a,
                        "angle_error_deg":angle_diff(a,row["rotation_mod90_deg"])})
    return {"observations":results,
            "magnification_relative_rmse":float(np.sqrt(np.mean([r["relative_error"]**2 for r in results]))),
            "angle_rmse_deg":float(np.sqrt(np.mean([r["angle_error_deg"]**2 for r in results])))}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("run",type=Path)
    ap.add_argument("--mapping",choices=["fixed","correlated","both"],default="both")
    ap.add_argument("--max-nfev",type=int,default=45)
    args=ap.parse_args()
    nominal=json.loads((args.run/"public_nominal.json").read_text(encoding="utf-8"))
    rows=[json.loads(l) for l in (args.run/"features.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows)==17
    # Exploratory quality gate selected after inspection of development outputs.
    keep=[r for r in rows if r.get("peak_to_median_power",0)>=1000 and r.get("crop_fraction",0)>=.99 and r.get("magnification",0)>0]
    excluded=[{"lens":r["lens"],"excitation":r["excitation"],"peak_to_median_power":r.get("peak_to_median_power")} for r in rows if r not in keep]
    # Development holdout only: same seed; settings were already observed.
    train=[r for r in keep if abs(r["excitation"]-.97)>1e-8]
    valid=[r for r in keep if abs(r["excitation"]-.97)<=1e-8]
    assert len(train)==11 and len(valid)==4
    out=Path.home()/"REVEAL-EM-results"/datetime.now().strftime("G3_lens_MAP_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    report={"source_run":str(args.run),"seed":3,"fit_settings":len(train),"development_holdout_settings":len(valid),
            "excluded":excluded,"assumed_noise_floors":{"log_magnification":SIG_LOG_M,"rotation_deg":SIG_ANGLE},
            "new_acquisitions":0,"fits":{},"limitations":"Exploratory 12-lens-parameter MAP only; same-seed holdout; no official score or calibrated posterior."}
    print("SAVING:",out,flush=True)
    for mapping in (["fixed","correlated"] if args.mapping=="both" else [args.mapping]):
        model=Model(nominal)
        q0=np.zeros(12)
        pre=diagnostics(model,q0,valid,mapping)
        evals=0
        t=time.perf_counter()
        def residual(q):
            nonlocal evals
            dr=data_residual(model,q,train,mapping)
            evals+=1
            if evals%10==1:
                print(mapping,"evaluation",evals,"data_RMS",float(np.sqrt(np.mean(dr*dr))),flush=True)
            return np.r_[dr,q]
        def jac(q):
            base=residual(q)
            J=np.empty((len(base),12))
            for i in range(12):
                qq=q.copy(); qq[i]+=STEP
                J[:,i]=(residual(qq)-base)/STEP
            return J
        fit=least_squares(residual,q0,jac=jac,bounds=(-2.5,2.5),method="trf",max_nfev=args.max_nfev,ftol=1e-6,xtol=1e-6,gtol=1e-6)
        Jd=fit.jac[:2*len(train)]
        sv=np.linalg.svd(Jd,compute_uv=False)
        cov=np.linalg.solve(np.eye(12)+Jd.T@Jd,np.eye(12))
        theta=model.mu+model.sd*fit.x
        # Local linearized conditional uncertainties; NOT calibrated.
        unc=model.sd*np.sqrt(np.maximum(np.diag(cov),0))
        estimates={n:{p:{"estimate":float(theta[3*i+j]),"local_sd":float(unc[3*i+j]),"prior_sd":float(model.sd[3*i+j])} for j,p in enumerate(PARAMS)} for i,n in enumerate(LENSES)}
        result={"optimizer_success":bool(fit.success),"termination":fit.message,"nfev":fit.nfev,"seconds":time.perf_counter()-t,
                "q":fit.x.tolist(),"estimates":estimates,"data_jacobian_singular_values":sv.tolist(),
                "nominal_holdout":pre,"fit_train":diagnostics(model,fit.x,train,mapping),
                "fit_holdout":diagnostics(model,fit.x,valid,mapping),"conditional_nominal_deflector_responses":model.responses(fit.x)}
        report["fits"][mapping]=result
        (out/"fit.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
        print(json.dumps({"mapping":mapping,"success":result["optimizer_success"],"seconds":result["seconds"],
                          "estimates":estimates,"singular_values":sv.tolist(),
                          "nominal_holdout_rmse":pre["magnification_relative_rmse"],
                          "fit_holdout_rmse":result["fit_holdout"]["magnification_relative_rmse"],
                          "fit_holdout_angle_rmse":result["fit_holdout"]["angle_rmse_deg"],
                          "conditional_nominal_deflector_responses":result["conditional_nominal_deflector_responses"]},indent=2),flush=True)
    print("SAVED:",out/"fit.json")
if __name__=="__main__":
    main()
