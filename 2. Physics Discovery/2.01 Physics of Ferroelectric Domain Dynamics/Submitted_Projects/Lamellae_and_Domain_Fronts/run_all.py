"""Run the full analysis from the raw files.

usage: python run_all.py DATA_DIR [OUTPUT_DIR]
DATA_DIR holds the three Zenodo archives (zipped or already unpacked).
"""

import os
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = {"CC": "PZTSeriesCC", "DD": "PZTSeriesDD", "HH": "PZTSwitchingHH"}


def folder(data, out, prefix):
    """Find the folder with one series; unpack its archive if needed."""
    ok = lambda p: "__MACOSX" not in p.parts
    hit = [p for p in data.rglob(prefix + "*.ibw") if ok(p)]
    if hit:
        return hit[0].parent
    for z in data.glob("*.zip"):
        with zipfile.ZipFile(z) as f:
            names = [n for n in f.namelist() if Path(n).name.startswith(prefix) and n.endswith(".ibw")]
            if names:
                dest = out / "raw" / prefix
                dest.mkdir(parents=True, exist_ok=True)
                for n in names:
                    (dest / Path(n).name).write_bytes(f.read(n))
                return dest
    sys.exit(f"No files named {prefix}*.ibw found in {data}")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    data = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "output").resolve()
    out.mkdir(parents=True, exist_ok=True)
    dirs = {k: folder(data, out, p) for k, p in PREFIX.items()}
    steps = [("load_ibw", dirs[k], k) for k in dirs] + [("pfm_guard", dirs[k], k) for k in dirs]
    steps += [
        ("fix_dd", dirs["DD"]),
        ("guard_test",),
        ("prepare_hh",),
        ("kinetics",),
        ("lamella_test",),
        ("scales_and_dd_check",),
        ("cc_replication",),
        ("creep_exponent",),
        ("relief_pinning",),
        ("cc_forecast",),
        ("robustness_checks",),
        ("forecast_controls",),
        ("blind_test",),
        ("confidence",),
        ("confidence_figure",),
        ("flow_figure",),
        ("direction_test",),
        ("summary_figure",),
        ("resistance_map",),
        ("forecast_animation",),
        ("demo_data",),
    ]
    for name, *args in steps:
        print(f"\n=== {name} {' '.join(str(a) for a in args[1:])}", flush=True)
        subprocess.run(
            [sys.executable, str(HERE / "src" / f"{name}.py"), *map(str, args)],
            cwd=out,
            check=True,
            env=dict(os.environ),
        )


if __name__ == "__main__":
    main()
