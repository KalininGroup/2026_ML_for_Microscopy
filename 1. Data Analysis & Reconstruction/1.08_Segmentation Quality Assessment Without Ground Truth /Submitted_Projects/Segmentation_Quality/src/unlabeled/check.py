"""python main.py check: the final check before hand-in. Re-reads
every ranking CSV and compares it with the data:
  - one column named "file";
  - every candidate exactly once, and no file that is not a candidate;
  - each ROI complete and in one block, and the same as its per-ROI file;
  - one file-name form within each CSV.
Prints PASS or FAIL for each dataset; returns True if all present ones pass.
"""
from pathlib import Path

import pandas as pd

from .files import find_volumes
from .readmes import FOLDERS


def expected_3d(folder, prefix):
    volumes = find_volumes(folder, prefix)
    return {f.name: v for v, d in volumes.items() for f in d["candidates"]}


def expected_lamellae(folder):
    from .lamellae import unlabeled_qc as mq
    csv = mq.find_csv(folder, "data.csv")
    if csv is None:
        return {}
    table = pd.read_csv(csv).set_index("image_id")
    return {table.at[i, c]: i for i in table.index for c in table if c.startswith("label_")}


def check_one(path, expected, per_roi_folder):
    """Problems found in one ranking CSV (empty list = pass)."""
    problems = []
    t = pd.read_csv(path, dtype=str)
    if list(t.columns) != ["file"]:
        return [f"columns are {list(t.columns)}, expected one column 'file'"]
    files = t["file"]
    twice = files[files.duplicated()]
    if len(twice):
        problems.append(f"{len(twice)} files appear more than once, e.g. {twice.iloc[0]}")
    unknown = sorted(set(files) - set(expected))
    if unknown:
        problems.append(f"{len(unknown)} files are not candidates in the data, e.g. {unknown[0]}")
    missing = sorted(set(expected) - set(files))
    if missing:
        problems.append(f"{len(missing)} candidates are missing, e.g. {missing[0]}")
    rois = files.map(expected)
    blocks = (rois != rois.shift()).cumsum()
    split = rois.groupby(blocks).first().duplicated()
    if split.any():
        problems.append("the candidates of a ROI are not in one block")
    forms = files.map(lambda f: "/" in f or "\\" in f).unique()
    if len(forms) > 1:
        problems.append("file names mix bare names and paths")
    if per_roi_folder.is_dir():
        for roi, g in t.assign(roi=rois).groupby("roi", sort=False):
            one = per_roi_folder / f"{roi}.csv"
            if not one.exists():
                problems.append(f"{one.name} is missing")
            elif pd.read_csv(one, dtype=str)["file"].tolist() != g["file"].tolist():
                problems.append(f"{one.name} differs from the ranking in the combined file")
    return problems


def check(folder, out):
    print("\nFINAL CHECK OF THE RANKING CSVs")
    results = []
    for prefix, name in FOLDERS.items():
        path = Path(out) / name / f"ranking_{prefix}_all.csv"
        expected = expected_3d(folder, prefix)
        if expected or path.exists():
            results.append((name, path, expected, Path(out) / name / f"ranking_{prefix}"))
    path = Path(out) / "lamellae" / "ranking_lamellae_all.csv"
    expected = expected_lamellae(folder)
    if expected or path.exists():
        results.append(("lamellae", path, expected, Path(out) / "lamellae" / "ranking_lamellae"))
    ok = True
    for name, path, expected, per_roi in results:
        if not path.exists():
            print(f"  FAIL  {name}: {path.name} not found (run 'python main.py rank --only {name}')")
            ok = False
            continue
        problems = check_one(path, expected, per_roi)
        rois = len(set(expected.values()))
        if problems:
            ok = False
            print(f"  FAIL  {name}: " + "; ".join(problems))
        else:
            print(f"  PASS  {name}: {len(expected)} candidates in {rois} ROIs, each exactly once")
    print("All ranking files are ready to hand in." if ok and results else
          "Fix the failures above before handing in." if results else "No datasets found.")
    return ok and bool(results)
