"""Classical dynamic scans with matched dwell budgets and fixed 8x8 XY."""
import csv
from pathlib import Path
import numpy as np
from scipy.sparse import kron

from acquisition import acquire
from full_reference import build, fingerprint
from run_experiment import DATA, ROOT, MEV
from score1024 import basis, profiles

BUDGETS = (12.8, 25.6, 51.2)
HEIGHTS = (8, 16, 32)
OUT = ROOT/"reports"/"dwell"


def design(budget, nz, native):
    count = 64*nz
    axes = tuple(np.linspace(a[0],a[-1],8) for a in native[:2])
    z = native[2]
    return (*axes,z[0]+np.ptp(z)*np.linspace(0,1,nz)**2), budget/count


def get_rows(cache,native):
    version = fingerprint([Path(__file__),ROOT/"src/acquisition.py",
                           *(ROOT/"TipVoxel"/name for name in
                             ("TipVoxel_API.py","probe_dynamics.py","TipVoxel_1_1.py"))])
    folder = cache/version
    folder.mkdir(exist_ok=True)
    for budget in BUDGETS:
        for nz in HEIGHTS:
            sample,dwell = design(budget,nz,native)
            file = folder/f"{budget}_{nz}.npy"
            if not file.exists():
                rows = acquire(DATA,sample,dwell,"dynamic",budget_s=budget,signal_cache=cache)
                tmp = file.with_suffix(".tmp.npy")
                np.save(tmp,rows)
                tmp.replace(file)
            rows = np.load(file)
            if rows.shape != (64*nz,6) or not np.isclose(rows[-1,-1],budget):
                raise ValueError("Invalid cached measurements")
            print(budget,nz,dwell,flush=True)
            yield budget,nz,sample,dwell,rows


if __name__ == "__main__":
    cache,native,params = build()
    list(get_rows(cache,native))
