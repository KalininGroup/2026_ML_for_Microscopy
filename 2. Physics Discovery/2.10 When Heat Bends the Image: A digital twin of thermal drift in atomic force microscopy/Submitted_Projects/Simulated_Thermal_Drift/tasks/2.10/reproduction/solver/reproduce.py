# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "scipy", "matplotlib"]
# ///
"""Reproduce task 2.10 checks, programme tables, figures and stored final summary (SIMULATION ONLY).

    uv run reproduce.py           # checks, tables, figures, frozen final summary, stress-test tables (~30 s)
    uv run reproduce.py --movie   # also renders figs/scan_bending.mp4 (needs ffmpeg)

Writes: figs/*.png, results/checks.txt, programme_effect.*, pillars_run1.* (same values as the saved ones),
stress/results/tables.md, stress/fig_stress.png, stress/out/repro_rerun.json.
The frozen 40-world final test (final.py) was run once and is NOT rerun here; its stored
summary (results/final_summary.json) is verified against FREEZE.txt and tabulated.
The extra stress test (stress/) was also run once after the final result and is NOT rerun: its tables and figure are rebuilt from the
saved summary, the original setting is replayed (4 s, 108 -> 6.3 nm) and the simulator checks are repeated (1 s)."""
import argparse, json, os, subprocess, sys
from pathlib import Path
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "2")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.chdir(HERE)

import final


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--movie", action="store_true", help="also render figs/scan_bending.mp4 (requires ffmpeg)")
    args = ap.parse_args()

    print("=== 2.10 AFM thermal drift digital twin (SIMULATION ONLY) ===")
    expected = (HERE / "FREEZE.txt").read_text().splitlines()[0].strip()
    actual = final.digest()
    assert actual == expected, f"Frozen code hash mismatch: {actual} != {expected}"
    print(f"Frozen code SHA-256 verified: {actual[:16]}...")

    cmd = [sys.executable, str(HERE / "run_all.py")]
    if not args.movie:
        cmd.append("--fast")
    subprocess.run(cmd, check=True)

    summary = json.loads((HERE / "results/final_summary.json").read_text())
    print("\n=== Frozen final test (40 random simulated instruments, 4 programmes/mode, run once) ===")
    print(f"{'Method':30s} {'Temp early (nm)':>18s} {'Temp +15m (nm)':>18s} {'Power early (nm)':>18s}")
    order = [
        ("none", "no correction"),
        ("kalman nominal", "uncalibrated nominal twin"),
        ("rate before", "constant rate before scan"),
        ("instant V3", "instant sensor map"),
        ("old two-lag P1", "old two-lag (1 power run)"),
        ("bank V3", "this work: sensors only"),
        ("revisits live", "re-visits only, live"),
        ("fused bank V3 live", "this work: sensors + re-visits"),
        ("revisits after", "re-visits only, after"),
        ("fused bank V3 after", "this work: sensors+re-visits aft"),
    ]
    L = summary["levels_D3_nm"]
    for key, label in order:
        cols = []
        for mp in ("temperature|hold early", "temperature|hold late", "power|hold early"):
            v = L[mp][key]
            cols.append(f"{v['mean']:5.1f} [{v['lo']:.1f},{v['hi']:.1f}]")
        print(f"{label:30s} {cols[0]:>18s} {cols[1]:>18s} {cols[2]:>18s}")

    lc = summary["late_hold_checks"]
    print(f"\nLate hold (+15 min): median remaining = {lc['median_remaining']*100:.1f}%, worse than none = {lc['worse_than_none']}/{lc['n']}")
    print("Headline verdicts (temperature early hold):")
    for k in ("H1 vs none", "H1 vs old two-lag P1", "H2 V3 vs P3", "H4a live, vs re-visits only", "H6 tracked before, vs sensors only"):
        v = summary["verdicts"][k]
        print(f"  {k:34s}: {v['mean']:+7.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}] nm  ({v['better']}/{v['n']} better)  {'PASS' if v['pass'] else 'FAIL'}")

    print("\n=== Extra stress test after the final result (simulation only; saved summary, final run NOT repeated) ===")
    for step in ("rebuild.py", "repro.py", "verify.py"):
        print(f"--- stress/{step}")
        subprocess.run([sys.executable, str(HERE / "stress" / step)], check=True, cwd=HERE / "stress")


if __name__ == "__main__":
    main()
