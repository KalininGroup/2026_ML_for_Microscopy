"""One ROI of the 3D datasets (cryo-ET, placenta): its image, its predictions and its ground truth.

An ROI is one volume name, e.g. `CryoET008` or `WL011`, with:
- `image/<vol>.tif[f]`: the image (float32),
- `segmentations/<vol>_pred_<id>.tif`: the predictions (uint8 masks, anything > 0 is foreground),
- `sample_groundtruth/<vol>_gt.tif[f]`: the ground truth, for 5 cryo-ET and 2 placenta ROIs only.

`load_roi` finds the files and returns an `ROI`; nothing is read until asked. Placenta images are 537 MB
each, so the image is memory-mapped and predictions are read one at a time through `predictions()`.

    roi = load_roi("cryoet", "CryoET008")
    img = roi.image()                    # memmap
    for pid, mask in roi.predictions():  # bool arrays, one in memory at a time
        ...
    gt = roi.gt()                        # bool array, or None
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hack.common import paths
from hack.common.io import find_duplicates, group_predictions, pred_id, read_tiff

DATASETS = {"cryoet": paths.cryoet_root, "placenta": paths.placenta_root}


def _one(folder: Path, stem: str) -> Path | None:
    hits = sorted(folder.glob(f"{stem}.tif")) + sorted(folder.glob(f"{stem}.tiff"))
    if len(hits) > 1:
        raise ValueError(f"several files for {stem} in {folder}: {hits}")
    return hits[0] if hits else None


@dataclass(frozen=True)
class ROI:
    dataset: str
    volume: str
    image_path: Path
    pred_paths: dict[int, Path]  # pred_id -> file, sorted by id
    gt_path: Path | None

    @property
    def has_gt(self) -> bool:
        return self.gt_path is not None

    @property
    def pred_ids(self) -> list[int]:
        return list(self.pred_paths)

    def image(self) -> np.ndarray:
        """The image, memory-mapped when possible (float32)."""
        return read_tiff(self.image_path)

    def prediction(self, pid: int) -> np.ndarray:
        """One prediction as a bool mask."""
        return self._mask(self.pred_paths[pid])

    def predictions(self) -> Iterator[tuple[int, np.ndarray]]:
        """(pred_id, bool mask) for every prediction, read one at a time."""
        for pid in self.pred_paths:
            yield pid, self.prediction(pid)

    def gt(self) -> np.ndarray | None:
        """The ground truth as a bool mask, or None if this ROI has none."""
        return self._mask(self.gt_path) if self.gt_path else None

    def duplicates(self) -> list[list[int]]:
        """Groups of pred_ids whose files are byte-identical (e.g. WL010 009=152). Hashes the files."""
        return [sorted(pred_id(p) for p in g) for g in find_duplicates(list(self.pred_paths.values()))]

    def _mask(self, path: Path) -> np.ndarray:
        m = np.asarray(read_tiff(path, mmap=False)) > 0
        shape = _shape(self.image_path)
        if m.shape != shape:
            raise ValueError(f"{path.name}: shape {m.shape}, image {self.image_path.name} is {shape}")
        return m


def _shape(path: Path) -> tuple[int, ...]:
    import tifffile

    with tifffile.TiffFile(path) as tf:
        return tuple(tf.series[0].shape)


def list_rois(dataset: str) -> list[str]:
    """Volume names of a dataset that have predictions, sorted."""
    return list(group_predictions(DATASETS[dataset]() / "segmentations"))


def gt_rois(dataset: str) -> list[str]:
    """Volume names of a dataset that have a ground truth, sorted."""
    gt_dir = DATASETS[dataset]() / "sample_groundtruth"
    return sorted({p.name.split("_gt")[0] for p in gt_dir.glob("*_gt.tif*")})


def load_roi(dataset: str, volume: str) -> ROI:
    """Find the image, predictions and ground truth (if any) of one ROI. Reads no pixels."""
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}, expected one of {sorted(DATASETS)}")
    root = DATASETS[dataset]()
    image = _one(root / "image", volume)
    if image is None:
        raise FileNotFoundError(f"no image for {volume} in {root / 'image'}")
    preds = group_predictions(root / "segmentations").get(volume, [])
    if not preds:
        raise FileNotFoundError(f"no predictions for {volume} in {root / 'segmentations'}")
    gt = _one(root / "sample_groundtruth", f"{volume}_gt")
    return ROI(dataset, volume, image, {pred_id(p): p for p in preds}, gt)
