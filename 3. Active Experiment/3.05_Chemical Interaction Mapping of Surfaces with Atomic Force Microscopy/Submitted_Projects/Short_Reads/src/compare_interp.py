"""Read-only comparison on cached TipVoxel acquisitions."""
import csv

import h5py
import numpy as np
from scipy.interpolate import Akima1DInterpolator, CubicSpline, PchipInterpolator, interp1d
from scipy.sparse import kron

from classic1024 import ROOT, DATA, layout, fingerprint
from physics import invert
from run_experiment import MEV
from score1024 import basis, score

METHODS = ("linear", "pchip", "cubic", "natural", "akima", "makima")


def interpolate(z, values, target, method):
    if method == "linear":
        model = interp1d(z, values, axis=-1)
    elif method == "pchip":
        model = PchipInterpolator(z, values, axis=-1)
    elif method in ("cubic", "natural"):
        bc = "not-a-knot" if method == "cubic" else "natural"
        model = CubicSpline(z, values, axis=-1, bc_type=bc)
    elif method in ("akima", "makima"):
        model = Akima1DInterpolator(z, values, axis=-1, method=method)
    else:
        raise ValueError(method)
    return model(target)


def benchmark():
    key = fingerprint([DATA, ROOT/"src/physics.py", ROOT/"src/full_reference.py"])
    cache = ROOT/".cache"/key
    folder = cache/fingerprint([ROOT/"src/acquisition.py", ROOT/"src/classic1024.py", *[
        ROOT/"TipVoxel"/k for k in ("TipVoxel_API.py","TipVoxel_1_1.py","probe_dynamics.py")]])
    if not (folder/"dynamic_8_2.npy").exists():
        raise FileNotFoundError("First run score1024.py to populate matching caches")
    with h5py.File(DATA) as f:
        native = tuple(f[k][:].astype(float) for k in "yxz")
        a = f.attrs
        params = a["resonance_frequency"], a["oscillation_amplitude"]*1e-12, a["spring_constant"]
    z = native[2]
    count = int(np.sum(z <= 5))
    valid = np.ones(len(native[0])*len(native[1]),bool)
    refs = [np.load(cache/(k+".npy"),mmap_mode="r").reshape(-1,len(z))
            for k in ("FrequencyShift", "energy_J")]
    results = []
    for power in (1,2):
        rows = np.load(folder/f"dynamic_8_{power}.npy")
        sample = layout(native,8,power)
        xy = kron(*(basis(s,t) for s,t in zip(sample[:2],native[:2])),format="csr")
        order = np.lexsort(rows[:,[2,1,0]].T)
        np.testing.assert_allclose(rows[order,:3],np.stack(np.meshgrid(*sample,indexing="ij"),axis=-1).reshape(-1,3))
        values = rows[order,3].reshape(64,16)
        for method in METHODS:
            df = interpolate(sample[2],values,z,method)
            _, energy = invert(z*1e-10,df,*params)
            near = score(refs[0][:,:count],xy,df[:,:count],valid)[0]
            err = score(refs[1],xy,energy,valid)[0]/MEV
            results.append(dict(power=power,method=method,near_df_Hz=near,energy_meV=err))
            print(results[-1],flush=True)
    out = ROOT/"reports"/"interpolation"
    out.mkdir(parents=True,exist_ok=True)
    with (out/"rmse.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=results[0],lineterminator="\n")
        w.writeheader()
        w.writerows(results)


if __name__=="__main__":
    benchmark()
