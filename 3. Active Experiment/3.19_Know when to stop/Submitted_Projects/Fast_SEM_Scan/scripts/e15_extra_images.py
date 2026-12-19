"""E15 (post hoc): extra training images from other microscopes, with a held-out-specimen guard.

Choices fixed before the run: logs/e15_choices_before_run.md.

Used by scripts/e15_train_extra.py (training) and scripts/e15_evaluate.py (the guard at use).
Extra images: Helios G4 PFIB CXe and Zeiss Gemini, BSE and SE, 10 kV, both dwells, only the images
of a fold's two training specimens. VEGA3 XMH and InLens are never used. The images in
data/other_sem/raw/ were downloaded: they are opened only as images, after their SHA256 is checked
against results/other_sem/downloads.csv.

Sampling (in each batch of 8): even sample index -> a starter patch exactly as ours.augment.PatchSource
makes it; odd sample index -> an extra patch made by the same PatchSource code on the fold's extra
images (image uniform), with the region's own label. src/ours is imported, never edited.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from ours.augment import PatchSource  # noqa: E402  (imported, not copied; src/ours is not edited)
from ours.common import VIEWS, LeakageError  # noqa: E402

MANIFEST = ROOT / "results/other_sem/manifest.csv"
DOWNLOADS = ROOT / "results/other_sem/downloads.csv"
RAW = ROOT / "data/other_sem/raw"
EXTRA_SEMS = ("Helios G4 PFIB CXe", "Zeiss Gemini")
NEVER_SEMS = ("VEGA3 XMH",)
EXTRA_DETECTORS = ("BSE", "SE")
VOLTAGE = 10000
CARBIDE_RGB = (255, 0, 255)
SPECIMENS = ("AsCast", "Q980_0h_WC", "Q980_9h_AC")
SAMPLING = ("per batch of 8: even sample index = starter patch (region uniform, NanoLab view uniform, "
            "as before); odd sample index = extra patch (one of the fold's extra images, uniform); "
            "same crop, scale, flips, rotation, normalisation and intensity jitter for both")


def held_out_of(fold: str) -> str:
    kind, _, specimen = fold.partition("_")
    if kind != "outer" or specimen not in SPECIMENS:
        raise ValueError(f"E15 trains outer folds only, got {fold!r}")
    return specimen


def guard(rows: pd.DataFrame | list, held_out: str, train_specimens) -> None:
    """Raise LeakageError if any row is an image of the held-out specimen, of a specimen the fold does
    not train on, of a never-used instrument, or not a 10 kV BSE/SE image of PFIB or Zeiss."""
    df = pd.DataFrame(rows)
    if df.empty:
        return
    train_specimens = set(train_specimens)
    if held_out in train_specimens:
        raise LeakageError(f"held-out specimen {held_out} is among the training specimens")
    bad = df[df["specimen"] == held_out]
    if len(bad):
        raise LeakageError(f"refused: file(s) {sorted(int(f) for f in bad.file_id)} are views of the held-out "
                           f"specimen {held_out}")
    bad = df[~df["specimen"].isin(train_specimens)]
    if len(bad):
        raise LeakageError(f"refused: file(s) {sorted(int(f) for f in bad.file_id)} are not of a training "
                           f"specimen {sorted(train_specimens)}")
    bad = df[df["roi"].map(lambda r: r.rsplit("_", 2)[0]) != df["specimen"]]
    if len(bad):
        raise LeakageError(f"refused: file(s) {sorted(int(f) for f in bad.file_id)}: region and specimen disagree")
    bad = df[df["sem"].isin(NEVER_SEMS) | ~df["sem"].isin(EXTRA_SEMS) | ~df["detector"].isin(EXTRA_DETECTORS)
             | (df["voltage"].astype(int) != VOLTAGE)]
    if len(bad):
        raise LeakageError(f"refused: file(s) {sorted(int(f) for f in bad.file_id)} are not 10 kV BSE/SE images "
                           f"of {EXTRA_SEMS}")


def select_extra(fold: str, manifest: pd.DataFrame | None = None, downloads: pd.DataFrame | None = None) -> pd.DataFrame:
    """The fold's extra images: PFIB and Zeiss, BSE and SE, 10 kV, fetched, of the training specimens."""
    held_out = held_out_of(fold)
    train_specimens = set(SPECIMENS) - {held_out}
    manifest = pd.read_csv(MANIFEST) if manifest is None else manifest
    downloads = pd.read_csv(DOWNLOADS) if downloads is None else downloads
    fetched = set(downloads[downloads["kind"] == "image"].file_id)
    sel = manifest[manifest.file_id.isin(fetched) & manifest["sem"].isin(EXTRA_SEMS)
                   & manifest.detector.isin(EXTRA_DETECTORS) & (manifest.voltage.astype(int) == VOLTAGE)
                   & manifest.specimen.isin(train_specimens)]
    sel = sel.sort_values("file_id").reset_index(drop=True)
    guard(sel, held_out, train_specimens)
    return sel


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_gray(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        a = np.asarray(im)
    if a.dtype != np.uint8:
        raise ValueError(f"{path}: dtype {a.dtype}, expected uint8")
    if a.ndim == 2:
        return np.ascontiguousarray(a)
    if not (np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 1], a[..., 2])):
        raise ValueError(f"{path}: not a grayscale image stored as RGB(A)")
    return np.ascontiguousarray(a[..., 0])


def load_carbide(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    return np.all(rgb == CARBIDE_RGB, axis=-1)


class ExtraAccess:
    """The only way E15 training reads an extra image. Refuses any file that is not in the fold's
    guarded list, checks its SHA256 against downloads.csv, and checks that its own mask equals the
    label of its region that the starter images of that region use (`region_label`)."""

    def __init__(self, fold: str, rows: pd.DataFrame, downloads: pd.DataFrame | None = None, raw: Path = RAW):
        self.fold, self.held_out = fold, held_out_of(fold)
        self.train_specimens = set(SPECIMENS) - {self.held_out}
        guard(rows, self.held_out, self.train_specimens)
        self.rows = {int(r.file_id): r for r in rows.itertuples(index=False)}
        downloads = pd.read_csv(DOWNLOADS) if downloads is None else downloads
        self.sha = {(int(d.file_id), d.kind): d.sha256 for d in downloads.itertuples(index=False)}
        self.raw = Path(raw)
        self.loaded: list[int] = []

    def check(self, file_id: int):
        r = self.rows.get(int(file_id))
        if r is None:
            raise LeakageError(f"refused: file {file_id} is not in the extra-image list of {self.fold}")
        guard([r._asdict()], self.held_out, self.train_specimens)
        return r

    def _verified(self, file_id: int, kind: str, path: Path) -> Path:
        want = self.sha.get((int(file_id), kind))
        if want is None or _sha256(path) != want:
            raise ValueError(f"{path}: SHA256 does not match downloads.csv")
        return path

    def image(self, file_id: int) -> np.ndarray:
        self.check(file_id)
        img = load_gray(self._verified(file_id, "image", self.raw / "Images" / f"{int(file_id)}.png"))
        self.loaded.append(int(file_id))
        return img

    def label_matches(self, file_id: int, region_label: np.ndarray) -> bool:
        self.check(file_id)
        own = load_carbide(self._verified(file_id, "mask", self.raw / "Masks" / f"{int(file_id)}_Mask.png"))
        return own.shape == region_label.shape and bool(np.array_equal(own, np.asarray(region_label, bool)))


def extra_key(file_id: int) -> str:
    return f"extra_{int(file_id)}"


def extra_source(extra_images: dict, extra_roi: dict, targets: dict, settings: dict, seed: int) -> PatchSource:
    """PatchSource over the extra images: each image is one pseudo-region whose four 'views' are the same
    array, so 'region uniform' = image uniform and every other step of the sampling is unchanged. Its
    target is the starter target of its region (same array, same ignore band)."""
    keys = [extra_key(f) for f in sorted(extra_images)]
    images = {(extra_key(f), v): a for f, a in extra_images.items() for v in VIEWS}
    tgts = {extra_key(f): targets[extra_roi[f]] for f in extra_images}
    return PatchSource(images, tgts, keys, settings, seed)


class MixedPatchSource:
    """Even sample index -> starter patch, odd -> extra patch (each a pure function of seed and index)."""

    def __init__(self, starter: PatchSource, extra: PatchSource):
        self.starter, self.extra = starter, extra

    def sample(self, idx: int):
        return (self.starter if int(idx) % 2 == 0 else self.extra).sample(int(idx))

    def batch(self, step: int, batch: int):
        """Batch `step` holds samples step*batch ... step*batch + batch - 1 (as PatchSource.batch)."""
        xs, ys = zip(*(self.sample(step * batch + j) for j in range(batch)))
        return np.stack(xs)[:, None], np.stack(ys)[:, None]


def check_checkpoint_extras(ck: dict, specimen: str, manifest: pd.DataFrame | None = None) -> list[int]:
    """Guard at use: the extra files a checkpoint was trained on must not include any view of the
    specimen it is about to predict, nor any VEGA3 image. Returns the file ids."""
    ids = ck.get("settings", {}).get("e15_extra_file_ids")
    if ids is None:
        raise LeakageError("checkpoint does not record its extra images (not an E15 model)")
    manifest = pd.read_csv(MANIFEST) if manifest is None else manifest
    m = manifest.set_index("file_id")
    unknown = [i for i in ids if i not in m.index]
    if unknown:
        raise LeakageError(f"checkpoint lists unknown file ids {unknown}")
    rows = m.loc[list(ids)].reset_index()
    guard(rows, specimen, set(SPECIMENS) - {specimen})
    return [int(i) for i in ids]
