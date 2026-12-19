"""Assemble a prediction version into ``submission/``: stage, validate, install, archive.

    scripts/py scripts/make_submission.py --version v0

1. Stage ``data/interim/staging/<version>/`` from ``data/processed/predictions/<version>/``:
   params_data.csv and params_test.csv in template order (with n_binders), one bonds CSV per
   data/test movie.
2. Validate the staging folder (bondkin.submission.validate). If it fails, stop:
   ``submission/`` is left untouched, so it never holds an invalid answer.
3. Install it into ``submission/`` (README.md kept) with a manifest.json.
4. Archive ``results/submissions/<version>/submission.zip`` + manifest.json.
5. Write the example predictions to ``results/examples/<version>/`` for scripts/score_examples.py.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time

import pandas as pd

import bondkin
from bondkin import PARAMS, REPO_ROOT
from bondkin.provenance import code_version, now_utc
from bondkin.scoring import EXAMPLES_DIR
from bondkin.submission import (
    PARAM_FILES, SUBMISSION_DIR, archive, install, load_movie_bonds, load_params,
    predictions_dir, spec_from_dataset, validate, write_bonds, write_params,
)

STAGING_DIR = REPO_ROOT / "data" / "interim" / "staging"
ARCHIVE_DIR = REPO_ROOT / "results" / "submissions"


def write_examples(version: str, params: pd.DataFrame) -> None:
    out = EXAMPLES_DIR / version
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    ex = params[params["set"].isin(["examples_bonds", "examples_kinetics"])]
    ex[["movie_id", *PARAMS]].to_csv(out / "params.csv", index=False, float_format="%.8g")
    for mid in ex.loc[ex["set"] == "examples_bonds", "movie_id"]:
        b = load_movie_bonds(version, "examples_bonds", mid)
        write_bonds(out, mid, b["track_id"], b["frame"], b["bonds"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--version", required=True)
    ap.add_argument("--note", default="", help="free text for the manifest")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()

    pdir = predictions_dir(args.version)
    params = load_params(args.version)
    pred_manifest = json.loads((pdir / "manifest.json").read_text())
    spec = spec_from_dataset()

    staging = STAGING_DIR / args.version
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for set_name, order in spec.templates.items():
        write_params(staging / PARAM_FILES[set_name], params[params["set"] == set_name], order)
        for mid in order:
            b = load_movie_bonds(args.version, set_name, mid)
            write_bonds(staging, mid, b["track_id"], b["frame"], b["bonds"])
    t_stage = time.perf_counter() - t0

    rep = validate(staging, spec)
    t_valid = time.perf_counter() - t0 - t_stage
    print(rep.summary())
    if not rep.ok:
        print(f"not installed: {SUBMISSION_DIR} left unchanged; staging kept at {staging}")
        return 1

    scored = params[params["set"].isin(list(spec.templates))]
    manifest = {
        "version": args.version, "created_utc": now_utc(), "code": code_version(),
        "command": "scripts/py scripts/make_submission.py " + " ".join(argv or sys.argv[1:]),
        "note": args.note,
        "predictions": {"dir": str(pdir.relative_to(REPO_ROOT)), "method": pred_manifest.get("method"),
                        "code": pred_manifest.get("code"), "created_utc": pred_manifest.get("created_utc"),
                        "flags": pred_manifest.get("flags")},
        "n_sites_source": scored["n_sites_source"].value_counts().to_dict(),
        "validation": rep.as_dict(),
        "dataset": "Conca & Bally (2026), Zenodo, doi:10.5281/zenodo.24957323, CC BY 4.0",
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    install(staging, SUBMISSION_DIR)
    shutil.rmtree(staging)
    zpath = archive(SUBMISSION_DIR, ARCHIVE_DIR / args.version, manifest)
    write_examples(args.version, params)
    print(f"installed {SUBMISSION_DIR.relative_to(REPO_ROOT)}/ ({rep.n_bond_files} bond files, "
          f"{rep.n_bond_rows} rows); archive {zpath.relative_to(REPO_ROOT)} "
          f"({zpath.stat().st_size / 1e6:.0f} MB); examples in "
          f"{(EXAMPLES_DIR / args.version).relative_to(REPO_ROOT)}/")
    print(f"timings: stage {t_stage:.1f} s, validate {t_valid:.1f} s, "
          f"total {time.perf_counter() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
