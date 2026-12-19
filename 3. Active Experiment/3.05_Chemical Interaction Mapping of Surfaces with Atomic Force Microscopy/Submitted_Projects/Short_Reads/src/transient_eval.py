"""Offline scoring only. Original active policy reruns for end-to-end controls."""
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.interpolate import RegularGridInterpolator, PchipInterpolator
from active_eval import reconstruct, grid, split, invert, MEV, rms
from active_xy import run
from transient import OUT, build, paths


def baseline(job):
    cache,native,path,ms = job
    run((cache,native,path,(ms*1.024,"transfer",0)))


def score(job):
    cache,native,params,path,ms,policy,three = job
    idx = np.arange(2,200,5)
    test = split(idx)[2]
    q = grid([a[idx] for a in native[:2]])[test.ravel()]
    z = native[2]
    df = np.load(cache/"FrequencyShift.npy",mmap_mode="r")
    field = RegularGridInterpolator(native,df,bounds_error=False,fill_value=None)
    ref = df[idx[:,None],idx][test]
    energy = np.load(cache/"energy_J.npy",mmap_mode="r")[idx[:,None],idx][test]/MEV
    with np.load(path) as data:
        corrected = data["rows"]
        raw = corrected.copy()
        raw[:,3] = data["raw"]
    pairs = [("same_raw",raw),("corrected",corrected)]
    if policy=="transfer":
        with np.load(path.with_suffix(".control.npz")) as data:
            pairs.append(("original",data["rows"]))
    results = []
    for mode,rows in pairs:
        if three and mode!="corrected":
            continue
        h = rows[::64,2][::-1]
        if three:
            from volume_gp import predict_layers
            m = predict_layers(rows,q)
        else:
            m = reconstruct(rows,q,"iso")
        f = PchipInterpolator(h,m,axis=1)(z)
        u = invert(z*1e-10,f,*params)[1]/MEV
        delta = rows[:,3]-field(rows[:,:3])
        result = dict(ms=ms,seconds=ms*1.024,policy=policy,mode=mode,
                      point_Hz=rms(delta),late_Hz=rms(delta.reshape(16,64)[:,32:]),
                      near_Hz=rms((f-ref)[:,z<=5]),energy_meV=rms(u-energy))
        print(ms,policy,mode,round(result["point_Hz"],5),round(result["energy_meV"],4),flush=True)
        results.append(result)
    return results


def main(three=False):
    cache,native,params = build()
    jobs = paths(cache)
    OUT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(3) as pool:
        if not three:
            list(pool.map(baseline,[(cache,native,p.with_suffix(".control.npz"),ms)
                                    for p,ms,policy in jobs if policy=="transfer"]))
        rows = [r for group in pool.map(score,[(cache,native,params,*j,three) for j in jobs]) for r in group]
    with (OUT/("gp3d.csv" if three else "gp2d.csv")).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
