"""Freeze the Challenge 5 estimator: fit the chosen algorithm on ALL labelled calibration
conditions and save it with provenance.

  py -3.14 scripts/c5x_build_model.py --algo E      -> results/c5x/model/final.pkl + final.json

The model stores calibration curves (and, for C/D/E, the residual model); operating points are
written to the JSON. Inference (afmac.c5x.estimate) reads only these two files.
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from afmac.c5x import data  # noqa: E402
import c5x_offline as off  # noqa: E402

OUT = ROOT / "results" / "c5x" / "model"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="B")
    ap.add_argument("--ops", default='{"AC240": {"A0_nm": 4.0, "r": 0.5, "gain": 10.0}}',
                    help="validated operating points per probe (JSON); a probe_2 key = second condition")
    a = ap.parse_args()
    recs = data.legacy_tables() + data.legacy_sweeps() + data.calib_files()
    ops = json.loads(a.ops)
    keep = []
    for probe, op in ops.items():
        p = probe.split("_")[0]
        keep += [r for r in recs if r["probe"] == p and abs(r["A0_nm"] - op["A0_nm"]) < 1e-6 and abs(r["r"] - op["r"]) < 1e-6
                 and r["source"] not in ("ident", "table", "sweep")]
        # legacy tables and sweeps (median-only summaries, no per-pixel statistics) are kept out: the curves are
        # exactly those validated by scripts/c5x_select.py; the legacy tables serve as a transfer test
    m = off.make(a.algo).fit(keep)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "final.pkl", "wb") as fh:
        pickle.dump(m, fh)
    meta = dict(method=a.algo, operating_points=ops, made=time.strftime("%Y-%m-%d %H:%M %Z"),
                interval_kind="empirical +-2 sigma (sensitivity, sample spread, training residual scale); "
                              "coverage measured in grouped CV and blind tests, not a calibrated 95 % interval",
                training=dict(conditions=len(keep), samples=sorted({f"{r['source']}:{r['sample']}" for r in keep}),
                              radii_nm=sorted({round(r["label"]["R_nm"], 2) for r in keep})),
                excluded="identifiability set (Hamaker / half-angle changes), the legacy deployed tables and sweeps "
                         "(no per-pixel statistics; tables used as a transfer test) and all blind/validation runs")
    (OUT / "final.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "training"}, indent=1), len(keep), "conditions")


if __name__ == "__main__":
    main()
