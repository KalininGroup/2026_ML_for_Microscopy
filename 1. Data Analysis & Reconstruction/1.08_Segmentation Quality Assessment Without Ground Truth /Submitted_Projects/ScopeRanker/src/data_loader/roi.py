"""ROI container, lazy specs, folder/manifest discovery, validation."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd
from .io import read_array, read_spacing, to_gray, binarize, IMAGE_EXTENSIONS


@dataclass
class ROI:
    roi_id: str
    image: np.ndarray
    predictions: dict            # variant -> bool ndarray
    files: dict                  # variant -> file name used in ranking CSVs
    gt: np.ndarray | None = None
    spacing: tuple | None = None
    meta: dict = field(default_factory=dict)

    @property
    def ndim(self) -> int:
        return self.image.ndim


@dataclass
class ROISpec:
    """Lazy description of an ROI: nothing is read from disk until .load()."""
    roi_id: str
    image_path: str
    pred_paths: dict             # variant -> path
    gt_path: str | None = None
    spacing: tuple | None = None
    file_names: dict | None = None

    @property
    def has_gt(self) -> bool:
        return self.gt_path is not None and Path(self.gt_path).exists()

    def load(self, cfg: dict | None = None, with_gt: bool = False) -> ROI:
        """Ground truth is only read when with_gt=True (evaluation code only)."""
        d = (cfg or {}).get("data", {})
        label, key, maxv = d.get("foreground_label"), d.get("npz_key"), d.get("max_voxels", 4_000_000)
        preds = {v: binarize(read_array(p, key), label) for v, p in self.pred_paths.items()}
        if not preds:
            raise ValueError(f"ROI {self.roi_id}: no predictions")
        nd = next(iter(preds.values())).ndim
        img = read_array(self.image_path, key)
        if img.ndim == nd + 1 and img.shape[-1] in (3, 4):
            img = to_gray(img)
        img = img.astype(np.float32)
        gt = binarize(read_array(self.gt_path, key), label) if (with_gt and self.has_gt) else None
        meta = {"stride": 1, "warnings": []}
        issues = validate_arrays(self.roi_id, img, preds, gt)
        meta["warnings"] = issues
        if img.size > maxv:
            f = int(np.ceil((img.size / maxv) ** (1.0 / img.ndim)))
            sl = (slice(None, None, f),) * img.ndim
            img = img[sl]
            preds = {v: m[sl] for v, m in preds.items()}
            gt = gt[sl] if gt is not None else None
            meta["stride"] = f
        spacing = self.spacing or read_spacing(self.image_path)
        files = self.file_names or {v: Path(p).name for v, p in self.pred_paths.items()}
        return ROI(self.roi_id, img, preds, files, gt, spacing, meta)


def validate_arrays(roi_id, img, preds, gt=None) -> list:
    """Raise on structural errors (shape mismatch, bad ndim); return soft warnings."""
    if img.ndim not in (2, 3):
        raise ValueError(f"ROI {roi_id}: expected 2D or 3D image, got ndim={img.ndim}")
    warns = []
    for v, m in preds.items():
        if m.shape != img.shape:
            raise ValueError(f"ROI {roi_id}: prediction '{v}' shape {m.shape} != image shape {img.shape}")
        if not m.any():
            warns.append(f"prediction '{v}' is empty")
    if gt is not None and gt.shape != img.shape:
        raise ValueError(f"ROI {roi_id}: ground-truth shape {gt.shape} != image shape {img.shape}")
    if not np.isfinite(img).all():
        warns.append("image contains non-finite values")
    return warns


def scan_folder_layout(root, image_stem="image", gt_stem="gt", pred_prefix="pred_") -> list:
    """Layout: root/<roi_id>/image.<ext>, root/<roi_id>/pred_<variant>.<ext>, optional gt.<ext>.
    The real challenge layout must be inspected after download; use a manifest if it differs."""
    root = Path(root)
    specs = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        files = [f for f in d.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS]
        img = next((f for f in files if f.stem == image_stem), None)
        gt = next((f for f in files if f.stem == gt_stem), None)
        preds = {f.stem[len(pred_prefix):]: f for f in files if f.stem.startswith(pred_prefix)}
        if img is None or not preds:
            continue
        specs.append(ROISpec(d.name, str(img), {k: str(v) for k, v in sorted(preds.items())},
                             str(gt) if gt else None,
                             file_names={k: f"{d.name}/{v.name}" for k, v in sorted(preds.items())}))
    if not specs:
        raise FileNotFoundError(f"No ROI folders with image.* and pred_* files found under {root}")
    return specs


def load_manifest(csv_path, base_dir=None) -> list:
    """CSV columns: roi_id, image, variant, prediction[, gt]. Paths relative to base_dir (default: CSV folder)."""
    csv_path = Path(csv_path)
    base = Path(base_dir) if base_dir else csv_path.parent
    df = pd.read_csv(csv_path)
    need = {"roi_id", "image", "variant", "prediction"}
    if not need <= set(df.columns):
        raise ValueError(f"Manifest needs columns {sorted(need)}; found {list(df.columns)}")
    specs = []
    for rid, g in df.groupby("roi_id", sort=False):
        gt = g["gt"].dropna().iloc[0] if "gt" in g and g["gt"].notna().any() else None
        specs.append(ROISpec(str(rid), str(base / g["image"].iloc[0]),
                             {r.variant: str(base / r.prediction) for r in g.itertuples()},
                             str(base / gt) if gt else None,
                             file_names={r.variant: str(r.prediction) for r in g.itertuples()}))
    return specs
