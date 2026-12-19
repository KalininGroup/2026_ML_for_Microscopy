"""P0/P1 replay. No adaptive acquisition."""
import csv
import time
import numpy as np
from scipy.interpolate import PchipInterpolator, LinearNDInterpolator
from scipy.sparse import kron
from acquisition import acquire
from confidence_study import calibrate, evaluate
from fixed_routes import build, records, DATA, ROOT
from gp_xy import predict
from joint_validation import split, rms
from physics import invert
from run_experiment import MEV
from score1024 import basis

OUT = ROOT/"reports"/"gp_replay"


def write(name,rows):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def ordered(rows):
    return rows[np.lexsort(rows[:,[2,1,0]].T)]


def main():
    cache,native,params = build()
    idx = np.arange(2,200,5)
    val,cal,test = (m.ravel() for m in split(idx))
    y,x = (v[idx] for v in native[:2])
    z = native[2]
    query = np.stack(np.meshgrid(y,x,indexing="ij"),axis=-1).reshape(-1,2)
    def ref(k):
        arr=np.load(cache/(k+".npy"),mmap_mode="r")
        return arr[idx[:,None],idx[None,:]].reshape(len(query),-1).astype(float)
    truth,energy = ref("FrequencyShift"),ref("energy_J")/MEV
    with (ROOT/"reports/joint/test.csv").open() as f:
        previous = {float(r["budget_s"]):float(r["test_meV"]) for r in csv.DictReader(f)
                    if r["role"]=="baseline"}
    paths,report,hyper = [],[],[]
    fixed = None
    for budget,name,axes,rows in records(cache,native):
        if fixed is None:
            fixed=ordered(acquire(DATA,axes,.025,"equilibrium",signal_cache=cache))
        data=ordered(rows)
        np.testing.assert_array_equal(fixed[:,:3],data[:,:3])
        coords = data[::16,:2]
        obs = data[:,3].reshape(64,16)
        W = kron(basis(axes[0],y),basis(axes[1],x),format="csr")
        def dense(v):
            return PchipInterpolator(axes[2],v,axis=-1)(z)
        original = W@dense(obs)
        u0 = invert(z*1e-10,original,*params)[1]/MEV
        rmse = rms(u0[test]-energy[test])
        start = np.arange(0,len(rows),64 if name=="planes" else 16)
        lookup = {tuple(r[:3]):r[3] for r in fixed}
        first = [rows[i,3]-lookup[tuple(rows[i,:3])] for i in start[1:]]
        paths.append(dict(budget_s=budget,route=name,points=len(rows),z_travel_A=np.abs(np.diff(rows[:,2])).sum(),
                          first_after_turn_Hz=rms(np.asarray(first)),readout_Hz=rms(data[:,3]-fixed[:,3]),test_meV=rmse))
        if name!="planes":
            continue
        np.testing.assert_allclose(rmse,previous[budget],atol=1e-7,rtol=0)
        for method in ("legacy","bilinear","triangle","iso","ard","plane"):
            start_time=time.perf_counter()
            raw_coverage=""
            if method=="legacy":
                df=original
            elif method=="bilinear":
                df=dense(W@obs)
            elif method=="triangle":
                df=dense(LinearNDInterpolator(coords,obs)(query))
            else:
                mean,sd,fit=predict(coords,obs,query,method)
                df=dense(mean)
                for height,(ly,lx,noise,variance) in zip(axes[2],fit):
                    hyper.append(dict(budget_s=budget,method=method,z_A=height,ly_A=ly,lx_A=lx,
                                      noise_ratio=noise,signal_variance=variance))
                target = np.stack([np.interp(axes[2],z,t) for t in truth[test]])
                raw_coverage=float((abs(target-mean[test])<=1.96*sd[test]).mean())
            if not np.isfinite(df).all():
                raise ValueError(method)
            u=invert(z*1e-10,df,*params)[1]/MEV
            width=calibrate(u[cal],energy[cal])
            stats=evaluate(u[test],energy[test],width)
            report.append(dict(budget_s=budget,method=method,validation_meV=rms(u[val]-energy[val]),
                               test_meV=rms(u[test]-energy[test]),near_Hz=rms((df[test]-truth[test])[:,z<=5]),
                               raw_df_coverage=raw_coverage,**stats))
            print(budget,method,report[-1]["test_meV"],round(time.perf_counter()-start_time,2),flush=True)
    write("routes.csv",paths)
    write("replay.csv",report)
    write("kernels.csv",hyper)


if __name__=="__main__":
    main()
