"""Replay every recorded command using upstream ProbeDynamics with an in-memory reader."""
import sys
import os
import time
import csv
import h5py
import numpy as np
from plant import DATA,lookup
sys.path.insert(0,'_tmp/tip/TipVoxel-main')
from probe_dynamics import ProbeSettings, ProbeDynamics


class MemoryReader:
    def __init__(self,h):
        self.axes = {key:h[key][:] for key in 'xyz'}
        self.current = h['Current'][:]
        self.shift = h['FrequencyShift'][:]

    def point(self,x,y,z):
        return dict(Current=lookup(self.current,x,y,z),FrequencyShift=lookup(self.shift,x,y,z))


if __name__=='__main__':
    start = time.perf_counter()
    print(os.getpid(),time.ctime(),flush=True)
    with h5py.File(DATA) as h:
        probe = ProbeDynamics(MemoryReader(h),ProbeSettings.from_hdf5(h.attrs),1.,1.,0.)
    errors = []
    with open('runs/confirm/clean_2026_60_pilot.csv') as stream:
        for row in csv.DictReader(stream):
            r = probe.advance(*(float(row[k]) for k in ['x_A','y_A','z_A','dwell_s']))
            errors.append([r.drive_shift_hz-float(row['drive_Hz']),r.phase_error_rad-float(row['phase_rad'])])
            if len(errors)%1000==0:
                print(len(errors),time.perf_counter()-start,flush=True)
    print(len(errors),np.max(np.abs(errors),axis=0),time.perf_counter()-start)
    assert len(errors)==4364 and np.abs(errors).max()<1e-6
