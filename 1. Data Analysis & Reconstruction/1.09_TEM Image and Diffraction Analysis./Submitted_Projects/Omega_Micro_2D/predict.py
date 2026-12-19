"""Run frozen Omega-Micro 2D on the public MicHack3 Part A inputs."""
import argparse
import csv
from pathlib import Path
import numpy as np
from omega2d import estimate

def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("challenge", type=Path, help="official 03-analysis-ground-truth directory")
    p.add_argument("--out", type=Path, default=Path("predictions.csv"))
    p.add_argument("--diagnostics", type=Path, default=Path("diagnostics.csv"))
    args = p.parse_args()
    with (args.challenge / "data/cases.csv").open(newline="") as f:
        cases = [r for r in csv.DictReader(f) if r["part"] == "ctf"]
    if len(cases) != 60 or {r["case"] for r in cases} != {f"ctf-{i:03d}" for i in range(60)}:
        raise ValueError("Expected the 60 distinct official CTF cases.")
    predictions, diagnostics = [], []
    for row in sorted(cases, key=lambda r: r["case"]):
        path = args.challenge / row["file"]
        if not path.is_file():
            path = args.challenge / "data" / row["file"]
        with np.load(path, allow_pickle=False) as f:
            image = f["image"]
        result = estimate(image, float(row["pixel_A"]))
        predictions.append((row["case"], result["focus_nm"], result["A1_nm"], result["axis_deg"], "", ""))
        diagnostics.append((row["case"], result["status"], result.get("score"), result.get("gain")))
    for path, header, rows in (
        (args.out, ("case", "defocus_nm", "astigmatism_nm", "astigmatism_deg", "specimen", "a_A"), predictions),
        (args.diagnostics, ("case", "status", "score", "gain"), diagnostics),
    ):
        with path.open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)

if __name__ == "__main__":
    main()
