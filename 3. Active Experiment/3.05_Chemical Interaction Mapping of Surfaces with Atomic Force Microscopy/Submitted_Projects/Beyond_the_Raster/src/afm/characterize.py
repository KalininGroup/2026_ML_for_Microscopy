"""Offline diagnostics only. No calibration trace is fed to a policy."""
import platform
from time import perf_counter

import h5py
import numpy as np
import scipy

from .setup import COMMIT, REAL, RESULTS, SHA, save_json, simulator, verify


def main():
    verify()
    sim = simulator()
    meta = dict(commit=COMMIT, sha256=SHA, python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, h5py=h5py.__version__)
    steps = {}
    for name, start, end in [
        ("XY", (10, 10, 0), (2, 2, 0)),
        ("up", (10, 10, 1), (10, 10, 3)),
        ("down", (8, 8, 6), (8, 8, 0)),
    ]:
        with sim(REAL) as s:
            s.reset(*start)
            shift = [s.measure(*end, 0.01).frequency_shift_hz for _ in range(25)]
            target = s.get_diagnostics().equilibrium_shift_hz
            errors = np.abs(np.array(shift) - target)
            steps[name] = dict(start=start, end=end, target_hz=target, drive_hz=shift,
                               sustained_within_35mHz_ms=int(10 * (1 + np.flatnonzero(
                                   np.maximum.accumulate(errors[::-1])[::-1] < 0.035)[0])))
            print(name, steps[name])
    times = {}
    with h5py.File(REAL, "r") as f, sim(REAL) as s:
        s.reset(10, 10, 1)
        # Open handles keep the HDF5 chunk cache alive; never index either array.
        for cache in (False, True):
            handles = [f[c] for c in ("Current", "FrequencyShift")] if cache else []
            for dwell in (0.01, 0.03, 0.15):
                for dz in (0, 1):
                    timer = perf_counter()
                    for i in range(6):
                        s.measure(5+i, 8, 1+dz*(i % 2), dwell)
                    key = f"cache={bool(handles)} dt={dwell} dz={dz}"
                    times[key] = (perf_counter() - timer) * 1000 / 6
                    print(key, times[key], flush=True)
    save_json(RESULTS / "instrument.json", dict(**meta, step_dt_s=0.01, steps=steps,
              timing_ms_per_call=times, calls_per_timing=6, timing_total_s=s.elapsed_time_s))


if __name__ == "__main__":
    main()
