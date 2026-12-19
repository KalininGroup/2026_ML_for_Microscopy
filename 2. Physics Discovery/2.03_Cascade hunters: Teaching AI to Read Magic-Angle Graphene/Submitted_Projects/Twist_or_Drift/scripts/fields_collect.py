"""Collect solver runs into results/fields_shape/inputs and stamp the protocol (orbital-field SHAPE study).

    python scripts/fields_collect.py --run LMF:11.6:<dir> --run LMF:46.4:<dir> --run HF:11.6:<dir> --run HF2:11.6:<dir>
    python scripts/fields_collect.py --stamp                      # freezes PREREG_SHAPE.md, the code and the inputs
    python scripts/fields_collect.py --run HF:46.4:<dir> --run HF2:46.4:<dir>     # refused before the stamp
    python scripts/fields_collect.py --verify

Each <dir> holds spectrum.npz and convergence.csv written by the solver scripts (finished.json, cpu_check.json and
projection.json are copied when present). The two blind runs (HF and HF2 at 46.4 K) cannot be collected, and therefore
cannot be read by any script of this study, before the protocol stamp exists.
"""
import argparse
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from fields_common import OUT, ROOT, SCHEMES, T_TEST, run_name, sha256

FILES = ("spectrum.npz", "convergence.csv", "finished.json", "cpu_check.json", "projection.json")
STAMPED = ["results/fields_shape/PREREG_SHAPE.md", "scripts/fields_common.py", "scripts/fields_collect.py",
           "scripts/fields_selftest.py", "scripts/fields_run.py", "results/fields_shape/selftest.json",
           "results/fields_shape/train_preview.json"]
BLIND = {("HF", T_TEST), ("HF2", T_TEST)}


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", default=[], metavar="SCHEME:T:DIR")
    p.add_argument("--inputs", default=str(OUT / "inputs"))
    p.add_argument("--stamp", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    inputs, stamp_path = Path(a.inputs), OUT / "prereg_stamp.json"
    man_path = OUT / "inputs.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    for spec in a.run:
        scheme, T, src = spec.split(":", 2)
        T = float(T)
        assert scheme in SCHEMES
        if (scheme, T) in BLIND and not stamp_path.exists():
            raise SystemExit(f"refused: {scheme} at {T} K is blind until the protocol is stamped (--stamp)")
        dst = inputs / run_name(scheme, T)
        dst.mkdir(parents=True, exist_ok=True)
        entry = {"source_folder": Path(src).name, "collected_utc": utc(), "sha256": {}}
        for f in FILES:
            if (Path(src) / f).exists():
                shutil.copyfile(Path(src) / f, dst / f)
                entry["sha256"][f] = sha256(dst / f)
        assert "spectrum.npz" in entry["sha256"] and "convergence.csv" in entry["sha256"], f"incomplete run: {src}"
        man[run_name(scheme, T)] = entry
        print("collected", run_name(scheme, T), entry["sha256"]["spectrum.npz"][:12])
    if a.run:
        man_path.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    if a.stamp:
        assert not stamp_path.exists(), "already stamped"
        assert not any(run_name(s, t) in man for s, t in BLIND), "a blind run was collected before the stamp"
        stamp = {"utc": utc(), "date_u": subprocess.run(["date", "-u"], capture_output=True, text=True).stdout.strip(),
                 "sha256": {f: sha256(ROOT / f) for f in STAMPED}, "inputs_at_stamp": man}
        stamp_path.write_text(json.dumps(stamp, indent=1, sort_keys=True) + "\n")
        print("stamped", stamp["utc"], stamp["sha256"][STAMPED[0]])
    if a.verify:
        stamp = json.loads(stamp_path.read_text())
        bad = [f for f, h in stamp["sha256"].items() if not (ROOT / f).exists() or sha256(ROOT / f) != h]
        for name, e in man.items():
            bad += [f"{name}/{f}" for f, h in e["sha256"].items() if sha256(inputs / name / f) != h]
        late = [n for n in (run_name(s, t) for s, t in BLIND) if n in man and man[n]["collected_utc"] < stamp["utc"]]
        print("stamp", stamp["utc"], "| changed since stamp or collection:", bad or "none",
              "| blind runs collected before the stamp:", late or "none")
        raise SystemExit(1 if late else 0)


if __name__ == "__main__":
    main()
