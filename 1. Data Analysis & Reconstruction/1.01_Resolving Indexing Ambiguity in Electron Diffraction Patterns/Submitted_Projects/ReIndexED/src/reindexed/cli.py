"""Command line.

    reindexed run data/frames -o aspirin.hkl --report report/
    reindexed pseudosym --cell 11.429 6.597 11.395 95.750
    reindexed agent data/frames --report report/      (needs: pip install -e ".[agent]")
    reindexed demo --frames 60 --out demo/            (simulated data with a known answer)
    reindexed remerge report/ -o aspirin.hkl           (scale and merge again from the CSV files)
"""

from __future__ import annotations

import argparse
import json
import sys

from .config import Cell, Experiment


def _common(p):
    p.add_argument("--cell", nargs="+", type=float, default=[11.429, 6.597, 11.395, 95.750],
                   metavar="X", help="a b c beta, or a b c alpha beta gamma (default: aspirin)")
    p.add_argument("--wavelength", type=float, default=0.02508, help="Angstrom (default 200 kV)")
    p.add_argument("--calibration", type=float, default=0.00583, help="1/Angstrom per pixel")
    p.add_argument("--precession", type=float, default=1.0, help="precession semi-angle, degrees")


def _run_args(p):
    p.add_argument("frames", help="folder with *.tif / *.tiff frames")
    p.add_argument("-o", "--output", default="out.hkl", help="SHELX HKLF 4 output file")
    p.add_argument("--report", default="report", help="folder for the report")
    p.add_argument("--jobs", type=int, default=0, help="worker processes (0: all cores)")
    p.add_argument("--merge-symmetry", choices=["metric", "friedel"], default="metric",
                   help="merge under the exact lattice symmetry (2/m) or Friedel pairs only")
    p.add_argument("--no-lorentz", action="store_true", help="skip the Lorentz-precession correction")
    p.add_argument("--min-stability", type=float, default=0.6,
                   help="leave out frames whose A/B choice is less stable under bootstrap")
    _glide(p)
    _common(p)


def _glide(p):
    p.add_argument("--glide", choices=["c", "a", "n", "none"], default="c",
                   help="glide plane normal to b whose h0l absences fix the global a/c setting "
                        "(c: P2_1/c, default for aspirin; none: geometry only)")


def _setup(a):
    from .pipeline import Params
    cell = Cell.from_list(a.cell)
    exp = Experiment(wavelength=a.wavelength, calibration=a.calibration, precession_deg=a.precession)
    params = Params(jobs=a.jobs, merge_symmetry=a.merge_symmetry, lorentz=not a.no_lorentz,
                    min_stability=a.min_stability, glide=a.glide)
    return cell, exp, params


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):     # Windows consoles and pipes may not be UTF-8
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    p = argparse.ArgumentParser(prog="reindexed", description="Resolve indexing ambiguity in serial ED.")
    sub = p.add_subparsers(dest="cmd", required=True)
    _run_args(sub.add_parser("run", help="process a folder of frames"))
    ps = sub.add_parser("pseudosym", help="show the pseudo-symmetry operators of a cell")
    _common(ps)
    ag = sub.add_parser("agent", help="run the pipeline, then let Claude review weak frames")
    _run_args(ag)
    ag.add_argument("--model", default="claude-opus-5-5")
    ag.add_argument("--max-turns", type=int, default=20)
    ag.add_argument("--valency-url", default=None, help="Valency MCP server URL (or env VALENCY_MCP_URL)")
    dm = sub.add_parser("demo", help="simulate frames with a known answer, run, and score")
    dm.add_argument("--frames", type=int, default=60)
    dm.add_argument("--out", default="demo")
    dm.add_argument("--counts", type=float, default=600.0, help="electrons per unit intensity")
    dm.add_argument("--noise", type=float, default=0.5, help="log-normal dynamical noise per reflection")
    dm.add_argument("--pair-corr", type=float, default=0.12, help="mixing of I(h) and I(P h)")
    dm.add_argument("--seed", type=int, default=7)
    dm.add_argument("--jobs", type=int, default=0)
    rm = sub.add_parser("remerge", help="scale and merge again from a run's frames.csv and unmerged.csv")
    rm.add_argument("report", help="report folder of a finished run")
    rm.add_argument("-o", "--output", default=None, help="SHELX HKLF 4 output (default: <report>/aspirin.hkl)")
    rm.add_argument("--merge-symmetry", choices=["metric", "friedel"], default="metric")
    rm.add_argument("--no-lorentz", action="store_true")
    rm.add_argument("--min-stability", type=float, default=0.6)
    rm.add_argument("--jobs", type=int, default=0)
    _glide(rm)
    _common(rm)
    a = p.parse_args(argv)

    if a.cmd == "remerge":
        from pathlib import Path
        from . import pipeline
        cell, exp, params = _setup(a)
        out = a.output or str(Path(a.report) / "aspirin.hkl")
        try:
            pipeline.remerge(a.report, out, cell, exp, params)
        except (FileNotFoundError, RuntimeError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(f"wrote {out} and {a.report}/report.md")
        return 0

    if a.cmd == "demo":
        from pathlib import Path
        from . import pipeline, simulate
        out = Path(a.out)
        if (out / "frames").is_dir() and any((out / "frames").iterdir()):
            print(f"error: {out / 'frames'} is not empty; choose another --out", file=sys.stderr)
            return 2
        truth = simulate.dataset(out / "frames", a.frames, pair_corr=a.pair_corr, seed=a.seed,
                                 counts=a.counts, dyn_noise=a.noise, n_empty=1)
        s = pipeline.run(out / "frames", Cell(), Experiment(), pipeline.Params(jobs=a.jobs),
                         out / "demo.hkl", out / "report")
        sc = simulate.score(s, truth)
        merged = [f for f in sc["per_frame"] if f not in s.excluded]
        acc_m = sum(sc["per_frame"][f] for f in merged) / max(len(merged), 1)
        summary = {k: v for k, v in sc.items() if k != "per_frame"}
        summary["accuracy_on_merged_frames"] = acc_m
        summary["frames_merged"] = len(merged)
        (out / "report").mkdir(parents=True, exist_ok=True)
        (out / "report" / "demo_score.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0

    if a.cmd == "pseudosym":
        from . import pseudosym
        cell = Cell.from_list(a.cell)
        exp = Experiment(wavelength=a.wavelength, calibration=a.calibration, precession_deg=a.precession)
        ops = pseudosym.detect(cell, exp=exp)
        print(json.dumps({
            "metric_symmetry_order": len(pseudosym.metric_symmetry(cell)),
            "pseudo_symmetry": [{"operator": o.describe(), "matrix": o.matrix.tolist(),
                                 "metric_distortion": round(o.distortion, 6),
                                 "max_shift_px": round(o.max_shift_px, 3)} for o in ops]}, indent=2))
        return 0

    from . import pipeline
    cell, exp, params = _setup(a)
    try:
        s = pipeline.run(a.frames, cell, exp, params, a.output, a.report)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if s.merged is None:
        print(f"no reflections could be merged, so {a.output} was not written; "
              f"see {a.report}/report.md and {a.report}/frames.csv", file=sys.stderr)
    else:
        print(f"wrote {a.output} and {a.report}/report.md")
    if a.cmd == "run":
        return 0 if s.merged is not None else 1

    if a.cmd == "agent":
        try:
            from .agent import supervise
            text = supervise(s, a.output, a.report, model=a.model, max_turns=a.max_turns,
                             valency_url=a.valency_url)
        except ImportError:
            print('error: the agent needs the Anthropic SDK: pip install -e ".[agent]"', file=sys.stderr)
            return 3
        except Exception as e:      # auth, network, rate limits: pipeline outputs are already written
            print(f"error: the Claude agent stopped ({type(e).__name__}: {e}). The pipeline outputs "
                  f"in {a.report}/ are complete. Check credentials with `ant auth login` or "
                  f"ANTHROPIC_API_KEY.", file=sys.stderr)
            return 3
        print(text)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
