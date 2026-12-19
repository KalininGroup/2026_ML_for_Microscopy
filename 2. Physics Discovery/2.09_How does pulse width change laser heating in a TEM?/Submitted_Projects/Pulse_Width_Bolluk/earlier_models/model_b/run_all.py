#!/usr/bin/env python3
"""One command for everything:   python run_all.py        (about 1-2 minutes)

Runs, in order: self-tests, lumped model + figures 1-4, membrane FEM + figures 5-6, power ladder + thermal budget
(figures 7-8), interface-conductance sweep (figure 9), calibration table (which single input is off), paired-difference figure 10, cross-check against Wu et al. 2018,
and the movie panels. Everything lands in ./outputs. Power and pulse width are set in pulse_heating.CASES
(or try:  python pulse_heating.py --power 9.2 --pulse-ms 0.3 --substrate MoSe2).

    python run_all.py --quick       # skip the interface sweep (the slowest step)
    python run_all.py --beam-scale 1.8   # beam radii x1.8 (see the beam-width diagnosis); results go to outputs_beam1.8x/
"""
import argparse
import json
import sys
import time

import pulse_heating  # reads --beam-scale from the command line before anything else is imported

import fem_study
import fem_ladder
import fem_interface
import fem_calibration
import diagnose_beam
import make_figures_paired
import make_figures_summary
import validate_wu2018
import movie_regions
from fem_membrane import selftest as fem_selftest
from pulse_heating import OUT, T0


def step(name, fn):
    t = time.time()
    print(f"\n=== {name} ===", flush=True)
    r = fn()
    print(f"--- {name}: {time.time() - t:.0f} s", flush=True)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="skip the interface-conductance sweep")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    step("self-test: lumped model", pulse_heating.selftest)
    step("self-test: membrane FEM", fem_selftest)
    res = step("lumped model (figures 1-4)", lambda: pulse_heating.run_all(make_movies=False))
    fem = step("membrane FEM (figures 5-6)", fem_study.main)
    step("power ladder + thermal budget (figures 7-8)", fem_ladder.main)
    if not args.quick:
        step("interface conductance (figure 9)", fem_interface.main)
    step("which single input is off (calibration table)", fem_calibration.main)
    if pulse_heating.BEAM_SCALE == 1.0:
        step("beam-width diagnosis (figure 11)", diagnose_beam.main)
    step("paired difference (figure 10)", lambda: make_figures_paired.make(fem))
    step("summary curves (figure 12)", lambda: make_figures_summary.make(fem))
    step("cross-check against Wu et al. 2018", validate_wu2018.main)
    step("movie panels", lambda: movie_regions.make(res))
    headline()


def headline():
    f = json.load(open(OUT / "fem_results.json"))["mc"]["both"]
    q = lambda k: f"{T0 + f[k]['p50']:.0f} K ({T0 + f[k]['p05']:.0f}-{T0 + f[k]['p95']:.0f})"
    d = f["diff_10ms_minus_300us_mean"]
    print("\n" + "=" * 70 + "\nHEADLINE (membrane FEM, hole-mean temperature at end of pulse, 9.2 mW)")
    print(f"  graphene, 10 ms : {q('graphene_mean')}")
    print(f"  MoSe2,   10 ms  : {q('mose2_10ms_mean')}")
    print(f"  MoSe2,  300 us  : {q('mose2_300us_mean')}")
    print(f"  10 ms minus 300 us, same draw: median {d['p50']:.0f} K ({d['p05']:.0f}-{d['p95']:.0f}); 300 us cooler in every draw")
    print("Outputs written to", OUT)


if __name__ == "__main__":
    main()
