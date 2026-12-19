"""Gate L1 image measurements against NominalModel at truth() on practice seed 3."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "titan_column_L1"))
sys.path.insert(0, str(HERE))

import solve
from mlm3.column_oracle import ColumnOracle
from tem_twin3.column_oracle.identifiability import NominalModel, default_design


def main():
    solve._find_packages()
    col = ColumnOracle("L1", seed=3)
    model = NominalModel("L1")
    truth = col.truth()
    model.set_params({(e, k): v for e, d in truth.items() for k, v in d.items()})

    design = default_design("L1")
    names = ["cam_x", "cam_y", "log_r", "log_mag", "rot"]
    max_z = np.zeros(5)
    kept = 0
    for i, cmd in enumerate(design):
        m = solve.measure_l1_scalars(col, cmd)
        pred, sig = solve._predict_l1(model, cmd, solve.CMAG0)
        # Truth-only outlier screen: |dlog| vs truth+c_mag, plus the production quality gates.
        ok = solve._setting_ok(m) and abs(m[3] - pred[3]) <= 0.30
        kept += int(ok)
        diff = m[:5] - pred
        if np.isfinite(m[4]):
            diff[4] = solve.wrap_grating_angle(m[4], pred[4])
        z = np.abs(diff) / sig
        max_z = np.maximum(max_z, np.where(np.isfinite(z), z, 0.0))
        flag = "KEEP" if ok else "DROP"
        print(
            "Setting %02d %s  ac=%.2f  dlog=%+.4f  max|z|=%s  z=%s"
            % (i, flag, m[5] if np.isfinite(m[5]) else 0.0,
               (m[3] - pred[3]) if np.isfinite(m[3]) else float("nan"),
               ("nan" if not np.any(np.isfinite(z)) else "%.2f" % np.nanmax(z)),
               np.array2string(np.round(z, 2), separator=" "))
        )
        if i == 0:
            print("  Setting 00 meas", np.round(m[:5], 5))
            print("  Setting 00 pred", np.round(pred, 5))

    print("\nKept %d / %d settings" % (kept, len(design)))
    print("Worst |diff/sig| over all settings (including dropped):")
    for n, v in zip(names, max_z):
        print("  %-8s %6.2f sigma" % (n, v))


if __name__ == "__main__":
    main()
