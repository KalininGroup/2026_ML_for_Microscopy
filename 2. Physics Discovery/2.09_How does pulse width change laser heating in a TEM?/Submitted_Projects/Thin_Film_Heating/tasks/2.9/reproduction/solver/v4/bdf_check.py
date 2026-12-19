"""Independent BDF time-step check for the same radial finite-volume model."""
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from heat2 import Radial, T0


def bdf_curve(model, power=0.0092, width=0.01, t_end=0.015, dt=5e-5):
    exact = model.solve(power=power, width=width, t_end=t_end, dt=dt)
    saved = exact[:, 0]
    source = model.q * power * model.absorb

    def rhs(on):
        forcing = source if on else np.zeros_like(source)

        def f(_t, rise):
            flow = model.diagK * rise
            flow[:-1] += model.offK * rise[1:]
            flow[1:] += model.offK * rise[:-1]
            return (forcing - flow) / model.C

        return f

    temp = np.zeros(model.n)
    bdf = np.zeros((len(saved), model.n))
    split = int(np.searchsorted(saved, width, side="right"))
    for on, mask_times, start, end in (
        (True, saved[:split], 0.0, width),
        (False, saved[split:], width, t_end),
    ):
        if len(mask_times) == 0:
            continue
        if start == end:
            continue
        result = solve_ivp(
            rhs(on), (start, end), temp, method="BDF", t_eval=mask_times,
            rtol=2e-8, atol=1e-9, max_step=dt,
        )
        if not result.success:
            raise RuntimeError(result.message)
        bdf[np.searchsorted(saved, mask_times)] = result.y.T
        temp = result.y[:, -1]

    bdf_K = np.column_stack([
        saved,
        T0 + np.average(bdf[:, model.hole], axis=1, weights=model.area[model.hole]),
        T0 + bdf[:, 0],
        T0 + bdf[:, np.flatnonzero(model.hole)[-1]],
    ])
    return exact, bdf_K


def main():
    model = Radial(n=80)
    exact, bdf = bdf_curve(model)
    diff = np.abs(exact[:, 1:4] - bdf[:, 1:4])
    max_diff = float(np.max(diff))
    if max_diff > 2.0:
        raise AssertionError(f"BDF vs exponential propagator differs by {max_diff:.4f} K")
    result = {
        "check": "pass",
        "max_saved_temperature_difference_K": max_diff,
        "scope": "checks time stepping for the same equations, not the physical assumptions",
        "exact": exact.tolist(),
        "bdf": bdf.tolist(),
    }
    Path("bdf_check.json").write_text(json.dumps(result))
    print(json.dumps({k: v for k, v in result.items() if k not in ("exact", "bdf")}, indent=2))


if __name__ == "__main__":
    main()
