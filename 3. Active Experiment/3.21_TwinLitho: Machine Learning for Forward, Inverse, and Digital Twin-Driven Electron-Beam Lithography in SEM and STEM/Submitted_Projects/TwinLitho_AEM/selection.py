"""Recover the submitted validation choice without running a new sweep."""
from pathlib import Path
from zipfile import ZipFile
import io
import numpy as np

def load_curve():
    path = Path("trade/validation_curve.csv")
    if path.is_file():
        source = path
    else:
        with ZipFile("TwinLitho_AEM_TU_Darmstadt.zip") as archive:
            source = io.BytesIO(archive.read(path.as_posix()))
    return np.genfromtxt(source, delimiter=",", names=True)

def choose(rows):
    """Minimize dose while keeping both validation means above 98% of baseline."""
    originals = np.flatnonzero((rows["gain"] == 1) & (rows["cutoff"] == 0))
    if len(originals) != 1:
        raise ValueError("Expected exactly one unadjusted validation row")
    original = int(originals[0])
    candidates = [i for i, row in enumerate(rows)
                  if all(row[k] >= .98 * rows[original][k] for k in ("nominal", "random"))]
    selected = min(candidates, key=lambda i: rows[i]["dose"])
    pair = (rows[selected]["gain"], rows[selected]["cutoff"])
    if pair != (1.04, .25):
        raise AssertionError(f"Unexpected validation choice {pair}")
    return original, selected

def parameters():
    curve = load_curve()
    _, selected = choose(curve)
    return float(curve[selected]["gain"]), float(curve[selected]["cutoff"])
