# -*- coding: utf-8 -*-
"""Runs 02_analyze_your_movie.ipynb through the inputs its saved copy does not show.

    P1_DATOS=/path/to/public python3 summary/scripts/check_analyze_paths.py [folder for the outputs]

The saved notebook is run with a .parquet file, N = 6 and every input given. This script runs the same cells with:

- a **.csv** file instead of a .parquet;
- **N not given**, so the movie is fitted with 6 and with 18 sites and BIC chooses;
- **the frame time and the number of frames not given**, so they are read from the file;
- **the condition and the label fraction not given**, so the reference share of kdig and a label fraction of 1
  are used, each with its warning;
- **part of the tracks** (MAX_TRACKS), the quick try.

It checks that every cell runs, that BIC chooses N = 6 (the true value of this movie), that the answer has one row
per position of the chosen tracks, in their order, with whole numbers of bonds between 1 and N, and that the
constants are positive. It takes a few minutes on two
cores and leaves the executed notebook, the CSV files and the viewer in the output folder (a temporary one by
default). Nothing in summary/ is changed.
"""
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

import build_analyze as B

MAX_TRACKS = 60
MOVIE = "BWPU3Z"


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    source = Path(os.environ["P1_DATOS"]) / "examples_bonds" / "tracks" / f"{MOVIE}.parquet"
    tracks = pd.read_parquet(source)
    csv = out / "my_movie.csv"
    tracks.to_csv(csv, index=False)

    cell = B.INPUT_CELL
    for old, new in [(f'INPUT = "$P1_DATOS/examples_bonds/tracks/{MOVIE}.parquet"', f'INPUT = "{csv}"'),
                     ("DT_S = 1.0 ", "DT_S = None"), ("N_FRAMES = 3600 ", "N_FRAMES = None"),
                     ("N_SITES = 6 ", "N_SITES = None"), ("LABEL_FRACTION = 0.1432 ", "LABEL_FRACTION = None   "),
                     ('CONDITION = "C12" ', "CONDITION = None "), ("MAX_TRACKS = None ", f"MAX_TRACKS = {MAX_TRACKS}  "),
                     ('OUTPUT_DIR = "../salidas/new_movie"', f'OUTPUT_DIR = "{out / "results"}"')]:
        assert cell.count(old) == 1, f"the input cell of build_analyze.py changed: {old!r}"
        cell = cell.replace(old, new)

    nb = B.build(cell, out=out / "02_analyze_other_inputs.ipynb", timeout=3600)
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
    assert not errors, errors

    constants = pd.read_csv(next((out / "results").rglob("constants.csv")))
    assert len(constants) == 1 and int(constants.n_binders[0]) == 6, "BIC has to choose N = 6, the true value of this movie"
    assert (constants[["kon", "koff", "D_anchor"]] > 0).all(axis=None) and (constants.kdig >= 0).all()
    bonds = pd.read_csv(next((out / "results").rglob("my_movie_bonds.csv")))
    assert list(bonds.columns) == ["track_id", "frame", "bonds"]
    assert bonds.track_id.nunique() == MAX_TRACKS
    chosen = tracks[tracks.track_id.isin(bonds.track_id.unique())]
    assert (bonds.track_id.to_numpy() == chosen.track_id.to_numpy()).all() and (bonds.frame.to_numpy() == chosen.frame.to_numpy()).all()
    assert (bonds.bonds == bonds.bonds.round()).all() and bonds.bonds.between(1, int(constants.n_binders[0])).all()
    assert next((out / "results").rglob("my_movie_viewer.html")).stat().st_size > 100_000

    notes = [line for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "stream"
             for line in o["text"].splitlines() if line.startswith("- ")]
    print("what the notebook reported as assumed:")
    print("\n".join(notes))
    print(f"passed: {len(nb.cells)} cells without errors, from a .csv file with N, dt, the number of frames, the "
          f"condition and the label fraction not given, on {MAX_TRACKS} tracks")
    print(f"  N chosen by BIC: {int(constants.n_binders[0])} | {len(bonds):,} positions answered, in the order of the file")
    print(constants.to_string(index=False))
    print(f"outputs in {out}")


if __name__ == "__main__":
    assert os.environ.get("P1_DATOS"), "set P1_DATOS to the public/ folder of the dataset"
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="analyze_check_")))
