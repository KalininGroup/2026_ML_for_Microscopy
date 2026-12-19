"""Reproducible CoPc acquisition and scoring. Evaluation data never enter the policy."""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
from scipy.constants import electron_volt
from matplotlib.figure import Figure

import physics
from acquisition import acquire
from reconstruction import reconstruct, metrics

ROOT = Path(__file__).resolve().parents[1]   # repository root; code lives in src/
DATA = ROOT / "TipVoxel/CoPc_Current_FrequencyShift_clean.h5"
MEV = electron_volt / 1000


def reference(file, index):
    # Load complete z profiles at selected native XY pixels, one HDF5 slab at a time.
    for key in ("FrequencyShift", "Current"):
        yield file[key][index, :, :][:, index, :].astype(float)


def grid_sd(sample, target, sigma, params):
    """Propagate independent sample noise through trilinear interpolation and inversion."""
    from scipy.interpolate import interp1d
    def weights(a,b):
        return interp1d(a,np.eye(len(a)),axis=0)(b)
    y,x,z = (weights(a,b) for a,b in zip(sample,target))
    lateral = np.outer(np.linalg.norm(y,axis=1),np.linalg.norm(x,axis=1))
    responses = physics.invert(target[2]*1e-10, sigma[:,None]*z.T, *params)
    return tuple(lateral[...,None]*np.linalg.norm(v,axis=0) for v in responses)


def experiment(args):
    start = time.perf_counter()
    with h5py.File(DATA) as f:
        a = f.attrs
        params = (float(a["resonance_frequency"]), float(a["oscillation_amplitude"])*1e-12,
                  float(a["spring_constant"]))
        axes = tuple(f[k][:].astype(float) for k in "yxz")
    sample = tuple(np.linspace(v[0], v[-1], n) for v,n in zip(axes,args.grid))
    if getattr(args,"z_power",1)==2:
        sample = (*sample[:2],axes[2][0]+np.ptp(axes[2])*np.linspace(0,1,args.grid[2])**2)
    idx = np.linspace(0,len(axes[0])-1,args.eval_xy).round().astype(int)
    target = y,x,z = (axes[0][idx],axes[1][idx],axes[2])
    zm = z*1e-10
    rows = acquire(DATA, sample, args.dwell, args.mode, args.strategy, args.seed,
                   budget_s=args.budget)
    out = ROOT / "results" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    np.savetxt(out/"measurements.csv", rows, delimiter=",",
               header="y_A,x_A,z_A,df_Hz,current_nA,time_s",comments="")
    df,current = reconstruct(rows,target,args.method)
    force,u = physics.invert(zm,df,*params)
    apex,bulk = physics.separate(u)
    algorithm_s = time.perf_counter()-start
    with h5py.File(DATA) as f:
        truth,amps = reference(f,idx)
        noise = f["Noise/FrequencyShift"]
        sd = np.interp(z,noise["zMeasured"][:],noise["sigmaMeasured"][:])
    rf,ru = physics.invert(zm,truth,*params)
    extra = {}
    if args.strategy=="grid" and args.method=="linear":
        sf,su = grid_sd(sample,target,np.interp(sample[2],z,sd),params)
        extra = dict(grid_noise_sd_N=sf,grid_noise_sd_J=su)
    result = dict(config=vars(args), f0_Hz=params[0], amplitude_m=params[1], stiffness_N_m=params[2],
                  samples=len(rows), dwell_total_s=rows[-1,-1], algorithm_wall_s=algorithm_s,
                  synthetic=physics.validate(), df_Hz=metrics(df,truth), current_nA=metrics(current,amps),
                  force_pN=metrics(force*1e12,rf*1e12), energy_meV=metrics(u/MEV,ru/MEV),
                  near_df_Hz=metrics(df[...,z<=5],truth[...,z<=5]),
                  forward_Hz=metrics(physics.forward(zm,force,*params),df))
    with h5py.File(out/"fields.h5","w") as f:
        for key,val in dict(y_A=y,x_A=x,z_A=z,df_Hz=df,current_nA=current,force_N=force,
                            energy_J=u,apex_proxy_J=apex,bulk_proxy_J=bulk[0,0],
                            reference_df_Hz=truth,reference_current_nA=amps,reference_force_N=rf,
                            reference_energy_J=ru,**extra).items():
            f.create_dataset(key,data=val,dtype="f4",compression="lzf")
    report = json.dumps(result,indent=2,allow_nan=False)
    (out/"metrics.json").write_text(report,encoding="utf8")
    fig = Figure(figsize=(12,7),layout="constrained")
    axs = fig.subplots(2,3)
    fig.suptitle(f"CoPc | {args.mode} | {args.strategy} + {args.method} | {len(rows)} samples | {rows[-1,-1]:.2f} s dwell")
    for ax,v,title in zip(axs[0],[truth,df,df-truth],["Equilibrium","Reconstruction","Error"]):
        opts = {} if title=="Error" else dict(vmin=truth[...,0].min(),vmax=truth[...,0].max())
        image = ax.pcolormesh(x,y,v[...,0],shading="nearest",**opts)
        ax.set(aspect="equal",xlabel="X (Å)",ylabel="Y (Å)",title=title+" Δf (Hz) at Z = 0 Å")
        fig.colorbar(image,ax=ax,shrink=.8)
    i = len(y)//2
    for ax,v,r,label in zip(axs[1,:2],[force*1e12,u/MEV],[rf*1e12,ru/MEV],["F (pN)","U (meV)"]):
        ax.plot(z,r[i,i],label="Dense reference")
        ax.plot(z,v[i,i],"--",label="Estimate")
        ax.set(xlabel="Relative Z (Å)",ylabel=label,title="Central profile")
        ax.legend()
    ax = axs[1,2]
    ax.plot(z,apex[i,i]/MEV,label="Residual (apex proxy)")
    ax.plot(z,bulk[i,i]/MEV,label="Corner background")
    ax.set(xlabel="Relative Z (Å)",ylabel="U (meV)",title="Heuristic separation")
    ax.legend()
    fig.savefig(out/"summary.png",dpi=130)
    print(out,report,flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grid",nargs=3,type=int,default=[4,4,32],metavar=("Y","X","Z"))
    p.add_argument("--eval-xy",type=int,default=17)
    p.add_argument("--dwell",type=float,default=.05)
    p.add_argument("--budget",type=float)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--strategy",choices=["grid","random","stratified"],default="grid")
    p.add_argument("--method",choices=["linear","nearest","cubic","rbf","pchip"],default="linear")
    p.add_argument("--z-power",type=int,choices=[1,2],default=argparse.SUPPRESS)
    p.add_argument("--mode",choices=["dynamic","equilibrium"],default="dynamic")
    args = p.parse_args()
    if args.strategy!="grid" and (args.method=="pchip" or hasattr(args,"z_power")):
        p.error("PCHIP and --z-power require --strategy grid")
    if min(args.grid)<2 or not 2<=args.eval_xy<=40:
        p.error("Need >=2 points per axis and 2..40 evaluation profiles per lateral axis")
    if args.method=="cubic" and (min(args.grid)<4 or args.strategy!="grid"):
        p.error("Cubic requires a regular grid with >=4 per axis")
    experiment(args)
