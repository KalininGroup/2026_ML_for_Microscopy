"""Classical 1024-measurement comparison. Acquisition and scoring are separate."""
from pathlib import Path
import time
import numpy as np
from acquisition import acquire
from full_reference import build, fingerprint
from run_experiment import ROOT, DATA

GRIDS = (4,8,16)
POWERS = (1,2)
MODES = ("dynamic","equilibrium")
OUT = ROOT/"reports"/"classic1024"


def layout(native,n,power):
    return tuple(a[0]+np.ptp(a)*np.linspace(0,1,m)**p for a,m,p in
                 zip(native,(n,n,1024//n**2),(1,1,power)))


def measure(cache,native):
    version = fingerprint([ROOT/"src/acquisition.py", Path(__file__), *[
        ROOT/"TipVoxel"/k for k in ("TipVoxel_API.py","TipVoxel_1_1.py","probe_dynamics.py")]])
    folder = cache/version
    folder.mkdir(exist_ok=True)
    for mode in MODES:
        for n in GRIDS:
            for p in POWERS:
                file = folder/f"{mode}_{n}_{p}.npy"
                if file.exists():
                    continue
                t = time.perf_counter()
                rows = acquire(DATA,layout(native,n,p),.05,mode,budget_s=51.2,signal_cache=cache)
                if len(rows)!=1024 or not np.isclose(rows[-1,-1],51.2):
                    raise ValueError("Unexpected acquisition budget")
                np.save(file.with_suffix(".tmp.npy"),rows)
                file.with_suffix(".tmp.npy").replace(file)
                print(file.name,round(time.perf_counter()-t,2),flush=True)
    return folder
