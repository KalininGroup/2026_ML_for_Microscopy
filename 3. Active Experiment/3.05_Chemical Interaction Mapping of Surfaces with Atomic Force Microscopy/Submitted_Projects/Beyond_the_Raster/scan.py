"""Acquire and export maps without loading the evaluation reference or any scores."""
import argparse
from dataclasses import asdict

import run  # sets paths and single-threaded BLAS for source checkouts
import numpy as np

from afm.experiment import protocol, scan
from afm.measure import session
from afm.reconstruct import reconstruct, split
from afm.setup import REAL, RUNS, instrument, save_json, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["fixed", "adaptive", "targeted", "active"],
                        default="fixed", help="Map design (fixed/adaptive) or regional "
                        "design (targeted stencil/active feedback, up to 15 s)")
    parser.add_argument("--seconds", type=int, choices=range(5, 46, 5), default=15,
                        help="Budget cap; adaptive may stop earlier")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--heights", nargs="+", type=float,
                        help="Relative angstroms in [0, 30); default 0 to 29.9 in 0.1 steps")
    parser.add_argument("--scenario", choices=protocol()["scenarios"], default="noisy")
    args = parser.parse_args()
    regional = args.method in ("targeted", "active")
    if regional and args.seconds > 15:
        parser.error("targeted and active support only 5, 10 or 15 s")
    verify()
    p = protocol()
    p["time_s"] = [args.seconds]
    probe = instrument(REAL)
    z = np.arange(300)/10 if args.heights is None else np.asarray(args.heights)
    if not np.all((0 <= z) & (z < 30)):
        parser.error("Heights must be in [0, 30)")
    with session(REAL, p, p["scenarios"][args.scenario], args.seed) as meter:
        if regional:
            from afm.decision import acquire
            decisions = acquire(meter, args.method, probe, p, packets=args.seconds // 5)
        else:
            decisions = scan(meter, args.method, probe, p)
    a, b, dx = p["xy_A"]
    axis = np.linspace(a, b, round((b-a)/dx)+1)
    xy = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    estimate = reconstruct(meter.history, xy, z, probe)
    estimate.update(split(estimate["total"], xy))
    name = f"scan-{args.method}-{args.scenario}-{args.seed}-{args.seconds}s"
    shape = (len(z), len(axis), len(axis))
    np.savez_compressed(RUNS / (name+".npz"), x_A=axis, y_A=axis, z_A=z,
                        **{k+"_eV": estimate[k].reshape(shape)
                           for k in ("total", "apex", "bulk", "sd")})
    save_json(RUNS / (name+".json"), dict(options=vars(args), decisions=decisions,
                                         readings=[asdict(r) for r in meter.history]))
    print(f"{len(meter.history)} readings, {meter.history[-1].seconds:.3f} s; runs/{name}.npz")


if __name__ == "__main__":
    main()
