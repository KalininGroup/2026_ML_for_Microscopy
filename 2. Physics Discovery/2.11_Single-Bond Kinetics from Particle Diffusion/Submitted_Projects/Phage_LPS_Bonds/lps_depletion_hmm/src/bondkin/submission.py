"""The answer folder: writers, a per-version prediction store, the validator and the archive.

Format (dataset README, docs/06-submission.md)::

    submission/
      params_data.csv        movie_id, kon, koff, kdig, D_anchor [, n_binders]   template order
      params_test.csv        idem for the test movies
      bonds/<movie_id>.csv   track_id, frame, bonds: every row of that movie's tracks file

Units: kon, koff, kdig in 1/s, D_anchor in µm²/s; bonds are integer counts in 1…N.
``n_binders`` (= N, the maximum multivalency) is optional: score.py scores it only if the
organisers' answers carry it, and the validator uses it as the upper bound of the bonds of
test movies.

Prediction store: every method version writes its per-movie answers to
``data/processed/predictions/<version>/`` (``params.csv`` for all sets, ``bonds/<set>/<movie>.parquet``);
``scripts/make_submission.py`` assembles a version into ``submission/`` only after it validates.
"""

from __future__ import annotations

import json
import shutil
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

from . import DATA_ROOT, PARAMS, REPO_ROOT

SUBMISSION_DIR = REPO_ROOT / "submission"
PREDICTIONS_DIR = REPO_ROOT / "data" / "processed" / "predictions"
PARAM_FILES = {"data": "params_data.csv", "test": "params_test.csv"}
TEMPLATE_FILES = {"data": "submission_template_data.csv", "test": "submission_template_test.csv"}
BOND_COLUMNS = ("track_id", "frame", "bonds")
N_CHOICES = (6, 18)
N_MAX = max(N_CHOICES)


# ---------------------------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------------------------

def write_bonds_csv(path: Path, track_id: np.ndarray, frame: np.ndarray, bonds: np.ndarray) -> Path:
    """Write one bond file (track_id, frame, bonds as integers) as unquoted CSV."""
    b = np.asarray(bonds)
    if b.dtype.kind == "f":
        if not np.all(np.isfinite(b)) or np.any(b != np.round(b)):
            raise ValueError(f"{path.name}: bonds must be finite integers")
    table = pa.table({
        "track_id": np.asarray(track_id, np.int64),
        "frame": np.asarray(frame, np.int64),
        "bonds": b.astype(np.int64),
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    opts = pacsv.WriteOptions(quoting_style="none", quoting_header="none", batch_size=65536)
    pacsv.write_csv(table, path, write_options=opts)
    return path


def write_bonds(folder: Path, movie_id: str, track_id: np.ndarray, frame: np.ndarray,
                bonds: np.ndarray) -> Path:
    """``<folder>/bonds/<movie_id>.csv``."""
    return write_bonds_csv(Path(folder) / "bonds" / f"{movie_id}.csv", track_id, frame, bonds)


def write_params(path: Path, params: pd.DataFrame, movie_order: list[str]) -> Path:
    """Parameter file in ``movie_order`` (the template's order).

    ``params`` needs movie_id and the four parameters; ``n_binders`` is kept if present.
    Raises ValueError if a movie of the order is missing or appears twice.
    """
    cols = ["movie_id", *PARAMS] + (["n_binders"] if "n_binders" in params else [])
    p = params[cols]
    if p["movie_id"].duplicated().any():
        raise ValueError("duplicated movie_id in parameters")
    missing = sorted(set(movie_order) - set(p["movie_id"]))
    if missing:
        raise ValueError(f"{len(missing)} movies have no parameters, e.g. {missing[:5]}")
    out = p.set_index("movie_id").loc[movie_order].reset_index()
    if "n_binders" in out:
        out["n_binders"] = out["n_binders"].astype(int)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, float_format="%.8g")
    return path


# ---------------------------------------------------------------------------------------------
# Prediction store (one folder per method version)
# ---------------------------------------------------------------------------------------------

def predictions_dir(version: str) -> Path:
    return PREDICTIONS_DIR / version


def save_movie_bonds(version: str, set_name: str, movie_id: str, track_id: np.ndarray,
                     frame: np.ndarray, bonds: np.ndarray) -> Path:
    """Store one movie's bond answers (any row order) as Parquet in the prediction store."""
    path = predictions_dir(version) / "bonds" / set_name / f"{movie_id}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"track_id": np.asarray(track_id, np.int64), "frame": np.asarray(frame, np.int64),
                  "bonds": np.asarray(bonds, np.int64)}).to_parquet(path, index=False)
    return path


def load_movie_bonds(version: str, set_name: str, movie_id: str) -> pd.DataFrame:
    return pd.read_parquet(predictions_dir(version) / "bonds" / set_name / f"{movie_id}.parquet")


def save_params(version: str, params: pd.DataFrame) -> Path:
    """Store the parameter table of a version (columns: set, movie_id, the four parameters,
    optional n_binders and any diagnostic columns)."""
    path = predictions_dir(version) / "params.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    params.to_csv(path, index=False, float_format="%.8g")
    return path


def load_params(version: str) -> pd.DataFrame:
    return pd.read_csv(predictions_dir(version) / "params.csv")


# ---------------------------------------------------------------------------------------------
# What a valid submission must contain
# ---------------------------------------------------------------------------------------------

def _dataset_keys(set_name: str, movie_id: str) -> pd.DataFrame:
    from .io import tracks_path

    return pd.read_parquet(tracks_path(set_name, movie_id), columns=["track_id", "frame"])


@dataclass
class SubmissionSpec:
    """Expected content: movies per set in template order, N where known, and a key loader.

    ``load_keys(set_name, movie_id)`` returns the (track_id, frame) rows of a tracks file.
    """

    templates: dict[str, list[str]]
    n_sites: dict[str, int | None]
    load_keys: Callable[[str, str], pd.DataFrame] = _dataset_keys

    def movies(self) -> Iterable[tuple[str, str]]:
        for set_name, ids in self.templates.items():
            for mid in ids:
                yield set_name, mid


def spec_from_dataset(root: Path | None = None) -> SubmissionSpec:
    """The specification of the scored sets (data/ and test/) from the dataset files."""
    from .io import load_movies

    root = Path(root) if root is not None else DATA_ROOT
    templates = {s: pd.read_csv(root / f)["movie_id"].tolist() for s, f in TEMPLATE_FILES.items()}
    n_sites: dict[str, int | None] = {}
    for s in templates:
        mv = load_movies(s, root)
        if "max_multivalency" in mv:
            n_sites.update(dict(zip(mv["movie_id"], mv["max_multivalency"].astype(int))))
        else:
            n_sites.update({m: None for m in mv["movie_id"]})
    return SubmissionSpec(templates=templates, n_sites=n_sites)


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    n_bond_files: int = 0
    n_bond_rows: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors

    def summary(self) -> str:
        head = "VALID" if self.ok else f"INVALID ({len(self.errors)} errors)"
        lines = [f"{head}: {self.n_bond_files} bond files, {self.n_bond_rows} rows, "
                 f"{len(self.warnings)} warnings"]
        lines += [f"  ERROR {e}" for e in self.errors[:50]]
        lines += [f"  warning {w}" for w in self.warnings[:20]]
        return "\n".join(lines)

    def as_dict(self) -> dict:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings,
                "n_bond_files": self.n_bond_files, "n_bond_rows": self.n_bond_rows}


def _check_params(path: Path, order: list[str], spec: SubmissionSpec, rep: ValidationReport
                  ) -> dict[str, int]:
    """Check one parameter file; return the n_binders it declares (movie -> N)."""
    if not path.exists():
        rep.errors.append(f"{path.name}: missing")
        return {}
    p = pd.read_csv(path)
    need = ["movie_id", *PARAMS]
    lacking = [c for c in need if c not in p]
    if lacking:
        rep.errors.append(f"{path.name}: missing columns {lacking}")
        return {}
    extra = [c for c in p.columns if c not in need + ["n_binders"]]
    if extra:
        rep.warnings.append(f"{path.name}: extra columns {extra} (ignored by score.py)")
    if p["movie_id"].tolist() != order:
        rep.errors.append(f"{path.name}: movie_id rows differ from the template "
                          f"({len(p)} rows, template {len(order)})")
    vals = p[list(PARAMS)].apply(pd.to_numeric, errors="coerce")
    bad = ~np.isfinite(vals.to_numpy(float)) | (vals.to_numpy(float) < 0)
    if bad.any():
        r, c = np.argwhere(bad)[0]
        rep.errors.append(f"{path.name}: {int(bad.sum())} parameter values not finite or < 0, "
                          f"e.g. {p['movie_id'].iloc[r]} {PARAMS[c]}={p[PARAMS[c]].iloc[r]}")
    declared: dict[str, int] = {}
    if "n_binders" in p:
        nb = pd.to_numeric(p["n_binders"], errors="coerce")
        for mid, n in zip(p["movie_id"], nb):
            if not np.isfinite(n) or int(n) not in N_CHOICES:
                rep.errors.append(f"{path.name}: {mid} n_binders={n} not in {N_CHOICES}")
                continue
            known = spec.n_sites.get(mid)
            if known is not None and int(n) != known:
                rep.errors.append(f"{path.name}: {mid} n_binders={int(n)} but its condition has N={known}")
            declared[mid] = int(n)
    return declared


def _check_bond_file(path: Path, keys: pd.DataFrame, n_max: int, rep: ValidationReport) -> None:
    name = path.name
    try:
        sub = pacsv.read_csv(path).to_pandas()
    except (pa.ArrowInvalid, OSError) as exc:
        rep.errors.append(f"{name}: unreadable ({exc})")
        return
    if list(sub.columns) != list(BOND_COLUMNS):
        rep.errors.append(f"{name}: columns {list(sub.columns)}, expected {list(BOND_COLUMNS)}")
        return
    rep.n_bond_rows += len(sub)
    if len(sub) != len(keys):
        rep.errors.append(f"{name}: {len(sub)} rows, tracks file has {len(keys)}")
        return
    b = pd.to_numeric(sub["bonds"], errors="coerce").to_numpy(float)
    if not np.all(np.isfinite(b)):
        rep.errors.append(f"{name}: {int((~np.isfinite(b)).sum())} bonds missing or not numeric")
        return
    if np.any(b != np.round(b)):
        rep.errors.append(f"{name}: non-integer bonds")
    if b.min() < 1 or b.max() > n_max:
        rep.errors.append(f"{name}: bonds outside 1..{n_max} (min {b.min():g}, max {b.max():g})")
    s_tid = sub["track_id"].to_numpy(np.int64)
    s_fr = sub["frame"].to_numpy(np.int64)
    k_tid = keys["track_id"].to_numpy(np.int64)
    k_fr = keys["frame"].to_numpy(np.int64)
    so = np.lexsort((s_fr, s_tid))
    ko = np.lexsort((k_fr, k_tid))
    if not (np.array_equal(s_tid[so], k_tid[ko]) and np.array_equal(s_fr[so], k_fr[ko])):
        rep.errors.append(f"{name}: (track_id, frame) rows differ from the tracks file")


def validate(folder: Path = SUBMISSION_DIR, spec: SubmissionSpec | None = None) -> ValidationReport:
    """Check a submission folder against ``spec`` (default: the dataset's data/ and test/).

    Parameters: both files present, template order, the four parameters finite and ≥ 0,
    ``n_binders`` (if given) in {6, 18} and equal to the known N of data/ movies.
    Bonds: exactly one ``.csv`` per expected movie and no other file that score.py would read;
    columns track_id, frame, bonds; exactly the (track_id, frame) rows of the tracks file;
    integer bonds in 1…N, with N known (data/), declared by ``n_binders`` (test/) or else 18.
    """
    folder = Path(folder)
    spec = spec if spec is not None else spec_from_dataset()
    rep = ValidationReport()

    declared: dict[str, int] = {}
    for set_name, order in spec.templates.items():
        declared.update(_check_params(folder / PARAM_FILES[set_name], order, spec, rep))

    bonds_dir = folder / "bonds"
    if not bonds_dir.is_dir():
        rep.errors.append("bonds/: missing")
        return rep
    expected = {mid: s for s, mid in spec.movies()}
    present = {p.stem: p for p in bonds_dir.iterdir() if p.suffix == ".csv"}
    stray = sorted(p.name for p in bonds_dir.iterdir() if p.suffix != ".csv")
    if stray:
        rep.errors.append(f"bonds/: files score.py may read instead of the .csv: {stray[:5]}")
    for mid in sorted(set(present) - set(expected)):
        rep.errors.append(f"bonds/{mid}.csv: not a movie of the scored sets")
    for mid in sorted(set(expected) - set(present)):
        rep.errors.append(f"bonds/{mid}.csv: missing")

    for mid, set_name in expected.items():
        if mid not in present:
            continue
        n_max = spec.n_sites.get(mid) or declared.get(mid)
        if n_max is None:
            n_max = N_MAX
            rep.warnings.append(f"{mid}: N unknown (no n_binders); bonds checked against {N_MAX}")
        _check_bond_file(present[mid], spec.load_keys(set_name, mid), n_max, rep)
        rep.n_bond_files += 1
    return rep


# ---------------------------------------------------------------------------------------------
# Assembly and archive
# ---------------------------------------------------------------------------------------------

def clear_answer_folder(folder: Path = SUBMISSION_DIR) -> None:
    """Remove generated content (bonds/, params_*.csv, manifest.json); keep README.md."""
    folder = Path(folder)
    if (folder / "bonds").is_dir():
        shutil.rmtree(folder / "bonds")
    for name in (*PARAM_FILES.values(), "manifest.json"):
        (folder / name).unlink(missing_ok=True)


def install(staging: Path, folder: Path = SUBMISSION_DIR) -> None:
    """Replace the answer folder's generated content by a validated staging folder."""
    staging, folder = Path(staging), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    clear_answer_folder(folder)
    shutil.move(str(staging / "bonds"), str(folder / "bonds"))
    for name in (*PARAM_FILES.values(), "manifest.json"):
        if (staging / name).exists():
            shutil.move(str(staging / name), str(folder / name))


def archive(folder: Path, dest: Path, manifest: dict) -> Path:
    """Zip the answer folder's generated content to ``dest/submission.zip`` plus manifest.json."""
    folder, dest = Path(folder), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest / "submission.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in PARAM_FILES.values():
            z.write(folder / name, arcname=f"submission/{name}")
        for p in sorted((folder / "bonds").iterdir()):
            z.write(p, arcname=f"submission/bonds/{p.name}")
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    return zpath
