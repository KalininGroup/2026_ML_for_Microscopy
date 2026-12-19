"""Export all 23 official-format prediction tables from the released arrays.
Francisco Angulo de Lafuente / Agnuxo1Lab · MIT
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

import bootstrap_paths
from study.pipeline import reexport
from study.model import ARMS
from supplement.contrast import export as export_gaussian


def tables(root):
    for stage in ("pilot", "test", "experimental", "wei"):
        raw = root / "results" / stage
        checks = json.loads((raw / "csv_checks.json").read_text(encoding="utf-8"))
        for arm in ARMS:
            yield stage, arm, raw, checks[arm]["sha256"]
        if stage != "pilot":
            paired = root / "extra" / stage / "enhancement"
            ref = json.loads((paired / "summary.json").read_text(encoding="utf-8"))
            yield stage, "gaussian", paired, ref["csv_sha256"]


def pack(root, dest):
    def add(name, data):
        info = zipfile.ZipInfo(name, date_time=(2026, 12, 17, 0, 0, 0))
        info.create_system = 3
        info.external_attr = 0o100644 << 16
        out.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)

    dest.parent.mkdir(parents=True, exist_ok=True)
    records = {}
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        tmp = Path(tmp)
        local = tmp / "predictions.zip"
        with zipfile.ZipFile(local, "x") as out:
            for stage, arm, folder, expected in tables(root):
                name = f"{stage}/{arm}.csv"
                file = tmp / f"{stage}_{arm}.csv"
                if arm == "gaussian":
                    export_gaussian(folder, file)
                else:
                    reexport(folder, arm, file)
                data = file.read_bytes()
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f"{name} does not match the recorded CSV")
                if data.splitlines()[0] != b"image_id,x,y,confidence,image_confidence":
                    raise ValueError(f"Unexpected columns in {name}")
                add(name, data)
                records[name] = expected
            if len(records) != 23:
                raise ValueError("Incomplete export")
            add("SHA256SUMS.txt", "".join(f"{h}  {n}\n" for n,h in sorted(records.items())).encode())
            add("NOTICE.txt", (root / "NOTICE.txt").read_bytes())
            add("README.txt", (
                "Can we trust the atoms?  |  Agnuxo1Lab  |  ML for Microscopy Hackathon 3  |  1.18\n"
                "Francisco Angulo de Lafuente  |  https://orcid.org/0009-0001-1634-7063\n"
                "Code and full tables: https://github.com/Agnuxo/Trustworthy-Atoms\n"
                "Run python -X utf8 -m tools.predictions to regenerate this archive.\n\n"
                "Stages: pilot 504 views, test 4596 views, experimental 10 previously inspected fields, Wei 94 fields.\n"
                "Five rankings on unchanged raw detections: confidence (starter), stability, confidence_fit, patch, pixelflow.\n"
                "The additional gaussian.csv files contain new detections after smoothing. No Gaussian pilot was run.\n"
                "Each CSV follows the official DL4EM contract. The 2 px match tolerance and image F1 < 0.8 rule apply to all.\n"
                "Coordinates are in image pixels. Confidence is a ranking score. Grouped splits and all image IDs are in the code archive.\n"
                "These are local results. Source reference points have uncertainty. See NOTICE.txt.\n"
            ).encode())
        with zipfile.ZipFile(local) as check:
            for name, digest in records.items():
                if hashlib.sha256(check.read(name)).hexdigest() != digest:
                    raise ValueError("Bad compressed member: " + name)
            if check.testzip() is not None:
                raise ValueError("CRC check failed")
        with dest.open("xb") as f:
            f.write(local.read_bytes())
    print(dest, len(records), dest.stat().st_size, hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=Path("reproduction/Trustworthy-Atoms-118-Predictions.zip"))
    a = p.parse_args()
    if not __debug__:
        p.error("Turn off Python -O for verification.")
    if a.dest.exists():
        p.error("Choose a new destination")
    pack(Path(__file__).resolve().parents[1], a.dest)
