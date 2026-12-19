"""Spatially split joint validation of classical candidates on one CoPc field."""
import csv
import numpy as np
from scipy.sparse import kron
from compare_interp import interpolate
from confidence_study import calibrate, evaluate
from dwell_sweep import BUDGETS, get_rows
from full_reference import build
from joint_scan import collect
from matrix_inverse import invert as matrix
from physics import invert
from run_experiment import ROOT, MEV
from score1024 import basis
from separation_study import separate
from tail_study import invert_tail

OUT = ROOT/"reports"/"joint"


def split(idx):
    y,x = np.meshgrid(idx,idx,indexing="ij")
    far = np.min(abs(idx[:,None]-np.linspace(0,199,8)),axis=1)>1
    block = (y//25)*8+x//25
    ids = np.random.default_rng(42).permutation(64)
    return tuple(np.isin(block,b)&np.outer(far,far) for b in np.split(ids,[24,44]))


def rms(array):
    return float(np.sqrt(np.mean(array**2)))


def save(name,rows):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/name).open("w",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def curves(rows,z,method):
    order = np.lexsort(rows[:,[2,1,0]].T)
    coords = rows[order,:3].reshape(64,-1,3)
    heights = coords[0,:,2]
    if not np.all(coords[:,:,2]==heights) or not np.all(np.diff(heights)>0):
        raise ValueError("Each lateral position requires the same distinct heights")
    return interpolate(heights,rows[order,3].reshape(64,-1),z,method)


def main():
    cache,native,params = build()
    idx = np.arange(2,200,5)
    val,cal,test = split(idx)
    print("validation/calibration/test",val.sum(),cal.sum(),test.sum(),flush=True)
    def reference(key):
        data = np.load(cache/(key+".npy"),mmap_mode="r")
        return data[idx[:,None],idx[None,:]].astype(float)
    truth = reference("energy_J")/MEV
    ref_df = reference("FrequencyShift")
    z = native[2]
    zm = z*1e-10
    near = z<=5
    candidates,results,sensitivity = [],[],[]
    signals = {}
    for budget,nz,sample,dwell,rows in get_rows(cache,native):
        xy = kron(*(basis(a,t[idx]) for a,t in zip(sample[:2],native[:2])),format="csr")
        for policy,data in (("quadratic",rows),("adaptive",collect(cache,native,budget,nz))):
            for method in ("pchip","akima"):
                df = curves(data,z,method)
                u = invert(zm,df,*params)[1]/MEV
                err = xy[val.ravel()]@u-truth[val]
                row = dict(budget_s=budget,nz=nz,points=len(rows),dwell_ms=dwell*1000,
                           policy=policy,method=method,validation_meV=rms(err))
                candidates.append(row)
                signals[budget,nz,policy,method] = df
    save("selection.csv",candidates)
    for budget in BUDGETS:
        group = [r for r in candidates if r["budget_s"]==budget]
        base = next(r for r in group if (r["nz"],r["policy"],r["method"])==(16,"quadratic","pchip"))
        winner = min(group,key=lambda r:r["validation_meV"])
        preset = next(r for r in group if (r["nz"],r["policy"],r["method"])==
                      ({12.8:8,25.6:16,51.2:32}[budget],"quadratic","akima"))
        for label,r in [("baseline",base),("prior_modules",preset),("selected",winner)]:
            df = signals[budget,r["nz"],r["policy"],r["method"]]
            def project(u):
                return (xy@u).reshape(truth.shape)/MEV
            u = project(invert(zm,df,*params)[1])
            radius = calibrate(u[cal],truth[cal])
            coverage = evaluate(u[test],truth[test],radius)
            delta = xy[test.ravel()]@df[:,near]-ref_df[test][:,near]
            results.append(dict(role=label,**r,test_meV=rms(u[test]-truth[test]),
                                near_Hz=rms(delta),**coverage))
            print(results[-1],flush=True)
            sep_method = "corner" if label=="baseline" else "perimeter"
            local,bg = separate(u,sep_method)
            target,_ = separate(truth,sep_method)
            band = calibrate(local[cal],target[cal])
            stats = evaluate(local[test],target[test],band)
            results[-1].update(local_meV=rms(local[test]-target[test]),
                               local_coverage=stats["profile_coverage"],local_width=2*band)
            if label!="baseline":
                folder = ROOT/"results"/"joint"
                folder.mkdir(exist_ok=True,parents=True)
                np.savez(folder/f"{budget}_{label}.npz",x_A=native[1][idx],y_A=native[0][idx],
                         z_A=z,energy_meV=u,background_meV=bg,local_meV=local,
                         radius_meV=radius,local_radius_meV=band,validation=val,calibration=cal,test=test)
                for model in ("truncate","exponential","power","ridge"):
                    if model=="ridge":
                        field = project(matrix(zm,df,*params,ridge=.001)[1])
                    else:
                        field = project(invert_tail(zm,df,*params,method=model)[1])
                    for sep in ("corner","perimeter"):
                        apex,bulk = separate(field,sep)
                        ref_apex,_ = separate(truth,sep)
                        if not np.allclose(apex+bulk,field):
                            raise ValueError("Component mismatch")
                        sensitivity.append(dict(role=label,budget_s=budget,model=model,separation=sep,
                             shift_meV=rms(field[test]-u[test]),
                             residual_vs_dense_proxy_meV=rms(apex[test]-ref_apex[test])))
    save("test.csv",results)
    save("sensitivity.csv",sensitivity)


if __name__=="__main__":
    main()
