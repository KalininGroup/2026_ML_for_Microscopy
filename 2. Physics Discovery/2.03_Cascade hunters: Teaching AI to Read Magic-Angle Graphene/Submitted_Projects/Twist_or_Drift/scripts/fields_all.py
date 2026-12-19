"""SHAPE study: one command for a clean regeneration from locally rebuilt solver runs.

    python scripts/fields_all.py --lmf ROOT --orbitals ROOT [--data DIR] [--runs DIR] [--cache DIR] [--steps LIST]

ROOT folders hold the run folders written by the solver scripts: th105_e06_r8_T116 and _T464 under --lmf,
th105_e06_r8_HF_T116, _HF_T464, _HF2_T116, _HF2_T464 under --orbitals (T060 and T232 are collected when present).
Options default to the environment variables FIELDS_LMF_ROOT, FIELDS_ORBITALS_ROOT, FIELDS_RUNS and
CASCADE_HUNTERS_DATA. Steps (default all): collect, selftest, confirm, sens, posthoc, rows, report, verify.
With --cache the fits are checkpointed (fields_resume.py), so an interrupted command can simply be repeated.
PREREG_SHAPE.md and prereg_stamp.json must be present in results/fields_shape (they record the original freeze).
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["collect", "selftest", "confirm", "sens", "posthoc", "rows", "report", "verify"]
SENS = ("kappa0.5,kappa2,window75,raw,smooth3,rows_interp,family_warp,family_shift,family_saw,family_nearest,"
        "metric_w1,shift5,shift20")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lmf", default=os.environ.get("FIELDS_LMF_ROOT"))
    p.add_argument("--orbitals", default=os.environ.get("FIELDS_ORBITALS_ROOT"))
    p.add_argument("--data", default=os.environ.get("CASCADE_HUNTERS_DATA"))
    p.add_argument("--runs", default=os.environ.get("FIELDS_RUNS", str(HERE.parent / "results/fields_shape/inputs")))
    p.add_argument("--cache", default="")
    p.add_argument("--steps", default=",".join(STEPS))
    a = p.parse_args()
    steps = a.steps.split(",")
    assert set(steps) <= set(STEPS), f"unknown step; choose from {STEPS}"
    common = ["--runs", a.runs] + (["--data", a.data] if a.data else [])

    def run(script, *args):
        print("+", script, *args, flush=True)
        subprocess.run([sys.executable, str(HERE / script), *args], check=True)

    if "collect" in steps:
        assert a.lmf and a.orbitals, "give --lmf and --orbitals (or FIELDS_LMF_ROOT / FIELDS_ORBITALS_ROOT)"
        specs = []
        for T, tag in ((11.6, "T116"), (46.4, "T464"), (6.0, "T060"), (23.2, "T232")):
            dirs = {"LMF": Path(a.lmf) / f"th105_e06_r8_{tag}", "HF": Path(a.orbitals) / f"th105_e06_r8_HF_{tag}",
                    "HF2": Path(a.orbitals) / f"th105_e06_r8_HF2_{tag}"}
            if T in (11.6, 46.4) or all((d / "spectrum.npz").exists() for d in dirs.values()):
                specs += [x for S, d in dirs.items() for x in ("--run", f"{S}:{T}:{d}")]
        run("fields_collect.py", "--inputs", a.runs, *specs)
    if "selftest" in steps:
        run(*(("fields_resume.py", "--cache", a.cache, "--selftest") if a.cache else ("fields_selftest.py",)), *common)
    if "confirm" in steps:
        run("fields_run.py", "--confirm", *common)
    if "sens" in steps:
        run(*(("fields_resume.py", "--cache", a.cache, "--sens", SENS) if a.cache else ("fields_run.py", "--sens", "all")),
            *common)
    if "posthoc" in steps:
        run("fields_posthoc.py", *(["--cache", a.cache] if a.cache else []), *common)
    if "rows" in steps:
        run("fields_rows.py", *common)
    if "report" in steps:
        run("fields_report.py")
    if "verify" in steps:
        run("fields_verify.py")


if __name__ == "__main__":
    main()
