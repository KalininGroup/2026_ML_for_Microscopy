"""External inputs, immutable instrument metadata and reproducible run locations."""
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import h5py

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("AFM_DATA", ROOT.parent / "chemical-interaction-mapping-afm-data")).resolve()
REAL = DATA / "CoPc_Current_FrequencyShift_clean.h5"
TIP = DATA / "TipVoxel"
SHA = "441277179fea0e882d7c50afa135e35f4babb768d755e1be87d7068359a32398"
COMMIT = "7e7827567af4ac62e67e88ad788c1be5f5c39daa"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
SYNTH = RUNS / "analytic.h5"


@dataclass(frozen=True)
class Instrument:
    k: float
    f0: float
    amplitude: float  # angstroms


def instrument(path):
    with h5py.File(path, "r") as f:
        a = f.attrs
        if (a["spring_constant_unit"], a["resonance_frequency_unit"],
                a["oscillation_amplitude_unit"]) != ("N/m", "Hz", "pm"):
            raise ValueError("Unexpected instrument units")
        return Instrument(float(a["spring_constant"]), float(a["resonance_frequency"]),
                          float(a["oscillation_amplitude"]) / 100)


def verify():
    with REAL.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA:
            raise ValueError("Dataset hash mismatch")
    git = ["git", "-c", f"safe.directory={TIP.as_posix()}", "-C", str(TIP)]
    if subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != COMMIT:
        raise ValueError("Wrong TipVoxel commit")
    subprocess.run(git + ["diff", "--quiet", "HEAD", "--"], check=True)
    RUNS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)


def simulator():
    sys.path.insert(0, str(TIP))
    from TipVoxel_API import Simulator
    if Path(sys.modules["TipVoxel_API"].__file__).resolve().parent != TIP:
        raise ImportError("TipVoxel loaded from the wrong location")
    return Simulator


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
