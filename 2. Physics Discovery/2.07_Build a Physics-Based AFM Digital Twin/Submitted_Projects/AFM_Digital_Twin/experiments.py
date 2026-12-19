"""Reproduce the Team Eureka experiments with python experiments.py."""
from dataclasses import replace, asdict
from pathlib import Path
import json
import numpy as np
from twin import scan, Settings, separate
from reversal import srs_lag


def indentation(load, adhesion, radius, modulus):
    return (3*(load+adhesion)/(4*modulus*np.sqrt(radius)))**(2/3)


def landscape(n=160):
    x = np.arange(n)*320/n
    h = (1.3*np.exp(-((x-82)/20)**2) + .82*np.exp(-((x-172)/11)**2)
         + .55*np.exp(-((x-215)/19)**2) + .7*np.exp(-((x-245)/9)**2))
    return x, h


def run(folder="results"):
    path = Path(folder)
    path.mkdir(parents=True,exist_ok=True)
    p = Settings()
    x,h = landscape()
    a = .3
    E = np.where(x < 160, .5, 3.)
    data = dict(x=x, truth=h, modulus=E)
    report = dict(defaults=asdict(p), adhesion_nN=a, contact=[], speed=[], tapping=[])
    flat = np.zeros_like(h)

    for load in (1.,2.,4.):
        cfg=replace(p,load_nN=load)
        r=scan(flat,E,a,cfg)
        z=r["z_nm"]-r["z_nm"][0]
        expected=indentation(load,a,p.radius_nm,.5)-indentation(load,a,p.radius_nm,3.)
        report["contact"].append(dict(load_nN=load,step_nm=float(z[-1]),analytic_nm=float(expected)))
        data[f"step{int(load)}"]=z
    # A separate set of paired scans on a spatially uniform material.
    for cycles in (16,8,4,2,1):
        cfg=replace(p,cycles=cycles)
        tr=scan(h,1.,a,cfg)
        rt=scan(h[::-1],1.,a,cfg)
        u=tr["z_nm"]-tr["z_nm"][0]
        v=(rt["z_nm"]-rt["z_nm"][0])[::-1]
        lag,coherence=srs_lag(u,v)
        report["speed"].append(dict(cycles=cycles,dwell_us=1e6*cycles/p.f0_hz,
            speed_um_s=(x[1]-x[0])*p.f0_hz/cycles/1000,
            rmse_nm=float(np.sqrt(np.mean((u-h)**2))),lag_px=lag,coherence=coherence,
            disagreement_nm=float(np.sqrt(np.mean((u-v)**2))),peak_nN=float(max(tr['peak_nN']))))
        data[f"trace{cycles}"]=u
        data[f"retrace{cycles}"]=v
        data[f"peak{cycles}"]=tr["peak_nN"]

    for mod in (.5,3.):
        for steps in (96,192,384):
            cfg=replace(p,mode="tapping",steps=steps)
            r=scan(np.zeros(6),mod,a,cfg,waveform=True)
            report["tapping"].append(dict(E_GPa=mod,steps=steps,
                **{k:float(v[-1]) for k,v in r.items() if v.ndim==1}))
            if steps==96:
                for name in ("gap_nm","force_nN","motion_nm"):
                    data[f"{name}_{mod}"]=r[name][-1]

    # A raster control: a real bump and a geometrically flat stiff disk.
    Y,X=np.mgrid[0:24,0:80]
    top=np.exp(-((X-23)**2+(Y-12)**2)/45)
    stiff=np.where((X-55)**2+(Y-12)**2<=64,3.,.5)
    data.update(raster=top,material=stiff)
    report['recovery']=[]
    for cycles in (16,2):
        pair=[]
        for load in (1,4):
            z=scan(top,stiff,a,replace(p,cycles=cycles,load_nN=load))["z_nm"]
            pair.append(z-z[:,:1])
            data[f"image{cycles}_{load}"]=pair[-1]
        est=separate(*pair,1,4,a)
        data[f"relief{cycles}"]=est
        rms=lambda img:float(np.sqrt(np.mean((img-top)**2)))
        report['recovery'].append(dict(cycles=cycles,low_rmse_nm=rms(pair[0]),
            high_rmse_nm=rms(pair[1]),recovered_rmse_nm=rms(est),
            disk_nm=float(est[12,55]),bump_nm=float(est[12,23])))
    np.savez_compressed(path/"signals.npz",**data)
    (path/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2))
    return data,report


if __name__ == "__main__":
    run()
