# -*- coding: utf-8 -*-
"""Accuracy by bond number and one example track for the decoded bonds of a model.

    P1_DATOS=/path/to/public python3 -I summary/scripts/final_model_tables.py <dir with <movie_id>.parquet> <model name>

The decoded files hold track_id, frame and mediana (posterior median). The true bonds are read here, to
score, and never by the fit. Writes summary/data/final_by_k.csv, final_track.csv and final_scores.json."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

dec, name = Path(sys.argv[1]), sys.argv[2]
truth = Path(os.environ["P1_DATOS"]) / "examples_bonds" / "tracks"
out = Path(__file__).resolve().parents[1] / "data"
old = pd.read_csv(out / "example_track.csv")                      # the same track in every version
movie, track = old.movie_id.iat[0], old.track_id.iat[0]
parts = []
for f in sorted(truth.glob("*.parquet")):
    q = pd.read_parquet(f).merge(pd.read_parquet(dec / f.name)[["track_id", "frame", "mediana"]],
                                 on=["track_id", "frame"], validate="one_to_one")
    parts.append(q.assign(movie_id=f.stem).sort_values(["track_id", "frame"]))
    if f.stem == movie:
        t = parts[-1][parts[-1].track_id == track].copy()
        t["step_um"] = np.hypot(t.x_um.diff(), t.y_um.diff())
        t = t.rename(columns={"bonds": "true_bonds", "mediana": "decoded"})
        t[["movie_id", "track_id", "frame", "step_um", "true_bonds", "decoded"]].to_csv(
            out / "final_track.csv", index=False, float_format="%.5g")
d = pd.concat(parts)
err = (d.mediana.astype(int) - d.bonds.astype(int)).abs()
g = pd.DataFrame(dict(k=d.bonds.astype(int), exact=err == 0, within_1=err <= 1)).groupby("k")
r = g.mean()
r["share"] = g.size() / len(d)
D = pd.read_csv(out / "diffusion_kD.csv").groupby("k").D.mean()
r["D_drop_to_next"] = (1 - D.shift(-1) / D).reindex(r.index)
r.reset_index().to_csv(out / "final_by_k.csv", index=False, float_format="%.5g")
s = dict(model=name, exact=float((err == 0).mean()), within_1=float((err <= 1).mean()), mae=float(err.mean()))
(out / "final_scores.json").write_text(json.dumps(s, indent=1))
print(s)
print(r.round(3))
