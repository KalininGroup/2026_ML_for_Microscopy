"""Cache native CoPc volumes on disk, with bounded-memory reference inversion."""
import hashlib
import json
from pathlib import Path
import tempfile

import h5py
import numpy as np

import physics
from run_experiment import DATA, ROOT


def fingerprint(paths):
    h = hashlib.sha256()
    for path in paths:
        with path.open("rb") as src:
            h.update(hashlib.file_digest(src, "sha256").digest())
    return h.hexdigest()


def build(path=DATA):
    key = fingerprint([path, ROOT/"src/physics.py", Path(__file__)])
    cache = ROOT/".cache"/key
    cache.mkdir(parents=True,exist_ok=True)
    with h5py.File(path) as f:
        axes = tuple(f[k][:].astype(float) for k in "yxz")
        a = f.attrs
        params = (float(a["resonance_frequency"]),float(a["oscillation_amplitude"])*1e-12,
                  float(a["spring_constant"]))
        shape = tuple(map(len,axes))
        for name in ("FrequencyShift","Current","force_N","energy_J"):
            dest = cache/(name+".npy")
            if dest.exists():
                continue
            print("Building",name,flush=True)
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                names = [name] if name in f else ["force_N","energy_J"]
                arrays = [np.lib.format.open_memmap(Path(tmp)/(k+".npy"),mode="w+",
                          dtype="f4",shape=shape) for k in names]
                if name in f:
                    f[name].read_direct(arrays[0])
                else:
                    df = np.load(cache/"FrequencyShift.npy",mmap_mode="r")
                    for start in range(0,shape[0],4):
                        sl = slice(start,start+4)
                        force,u = physics.invert(axes[2]*1e-10,df[sl],*params)
                        arrays[0][sl], arrays[1][sl] = force,u
                del arrays
                for k in names:
                    (Path(tmp)/(k+".npy")).replace(cache/(k+".npy"))
    return cache, axes, params


if __name__ == "__main__":
    print(build()[0])
