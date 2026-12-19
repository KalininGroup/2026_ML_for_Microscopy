"""Integration check on the small public dataset (1.33 MB): run the release
models image by image through `trustatoms.infer`, score the challenge-format
CSVs with the official starter evaluator, and compare with the shipped tables.

    python -m trustatoms.reproduce_experimental [--data data/prepared/experimental]
"""

import argparse
import sys
import tempfile
from pathlib import Path

import pandas as pd

from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.run import evaluate

from . import infer

ROOT = Path(__file__).resolve().parents[2]


def main(data="data/prepared/experimental", methods=("raw", "gauss1", "gauss2"), tol=1e-9):
    models = infer.load_models()
    shipped = pd.read_csv(ROOT / "outputs/report/experimental_full_coverage.csv").set_index("method")
    shipped_audit = pd.read_csv(ROOT / "outputs/report/experimental_audit.csv").set_index("method")
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for m in methods:
            preds, flags = [], 0
            for r in read_manifest(data):
                image, _ = read_sample(data, r)
                res = infer.run(image, models, m, r["image_id"])
                preds.append(res["predictions"])
                flags += res["report"]["n_review_flags"]
            csv = Path(tmp) / f"{m}.csv"
            pd.concat(preds).to_csv(csv, index=False)
            s = evaluate(data, csv, Path(tmp) / m)["methods"]["participant"]["all_images"]
            same = abs(s["f1"] - shipped.loc[m, "f1"]) < tol and flags == shipped_audit.loc[m, "flags"]
            ok &= same
            print(f"{m:7s} official-scorer F1 {s['f1']:.4f} (shipped {shipped.loc[m, 'f1']:.4f}), "
                  f"matched error {s['mean_error_px']:.4f} px, review flags {flags} (shipped {shipped_audit.loc[m, 'flags']}) -> {'OK' if same else 'MISMATCH'}")
    return ok


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/prepared/experimental")
    a = p.parse_args()
    sys.exit(0 if main(a.data) else 1)
