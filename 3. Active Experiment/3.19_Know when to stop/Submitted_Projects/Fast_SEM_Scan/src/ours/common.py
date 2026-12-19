"""Fixed settings, fold resolution, the training-data guard and small helpers.

Every number that shapes a model lives in SETTINGS below. The command line can
override only steps, patch and batch (for smoke tests); everything else is fixed
here and written to config.json and PREREGISTRATION.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import ndimage

from reliable_sem.core import Dataset

VIEWS = ("bse_low", "bse_high", "se_low", "se_high")
BACKGROUND, CARBIDE, IGNORE = 0, 1, 2
REPO_ROOT = Path(__file__).resolve().parents[2]

# Source of each value: "nanowire" = pipeline/bakeoff/train_unet.py unchanged,
# "plan" = fixed by the plan / planner defaults for this entry.
SETTINGS = {
    # model (nanowire)
    "encoder": "resnet34",
    "encoder_weights": "imagenet",
    "in_channels": 1,
    "classes": 1,
    # optimisation (nanowire: AdamW, lr, wd, warm-up rule, cosine, clip; plan: steps, batch)
    "steps": 4000,
    "batch": 8,
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "warmup_steps_rule": "min(500, steps // 10)",
    "schedule": "linear warm-up x cosine(pi * step / steps), multiplied, to zero at the last step",
    "grad_clip_norm": 12.0,
    "amp": "float16 autocast + GradScaler",
    "loss": "BCE + soft Dice (batch Dice, +1 smoothing), equal weight, ignore pixels excluded from both",
    # patches and sampling (plan)
    "patch": 512,
    "sampling": "per sample: region uniform, view uniform, crop position uniform",
    "scale_min": 0.8,
    "scale_max": 1.25,
    # geometric augmentation (nanowire flips; plan: all four 90-degree rotations)
    "flip_lr_p": 0.5,
    "flip_ud_p": 0.5,
    "rot90": "k uniform in {0,1,2,3}",
    # intensity augmentation (all nanowire ranges and probabilities)
    "gamma_p": 0.3,
    "gamma_min": 0.7,
    "gamma_max": 1.5,
    "contrast_min": 0.75,
    "contrast_max": 1.25,
    "brightness_abs": 0.2,
    "blur_p": 0.2,
    "blur_sigma_min": 0.5,
    "blur_sigma_max": 1.0,
    "noise_p": 0.15,
    "noise_sigma_max": 0.1,
    "intensity_inversion": False,
    # normalisation (plan; window rule explained in zscore_window)
    "normalisation": "z-score, statistics from one 1024x1024 window of the same image that contains the patch",
    "norm_window": 1024,
    "std_epsilon": 1e-6,
    # ignore band (plan)
    "band_radius_px": 2,
    "band_element": "Euclidean disk, radius 2 (13 pixels); image edges are not boundaries",
    # checkpoints and logging (nanowire every 500; plan log every 50)
    "checkpoint_every": 500,
    "log_every": 50,
    # inference (plan)
    "tta": "8 = 4 rotations x horizontal flip, mean of sigmoid probabilities",
    "threshold": 0.5,
}

# Settings the command line may override (smoke tests only).
CLI_OVERRIDABLE = ("steps", "batch", "patch")


class LeakageError(AssertionError):
    """A region outside the fold's training set was requested by the trainer."""


def warmup_steps(steps: int) -> int:
    """Nanowire rule min(500, iters // 10); floor of 1 so tiny smoke runs do not divide by zero."""
    return max(1, min(500, steps // 10))


# --------------------------------------------------------------------- folds


def parse_fold(fold: str) -> tuple[str, str]:
    kind, sep, specimen = fold.partition("_")
    if kind not in ("outer", "inner") or not sep or not specimen:
        raise ValueError(f"fold must be outer_<specimen> or inner_<specimen>, got {fold!r}")
    return kind, specimen


@dataclass(frozen=True)
class FoldSpec:
    fold: str
    kind: str
    specimen: str  # the specimen named in the fold
    train_regions: tuple
    predict_regions: tuple

    @property
    def train_rois(self) -> list[str]:
        return [r["roi"] for r in self.train_regions]

    @property
    def predict_rois(self) -> list[str]:
        return [r["roi"] for r in self.predict_regions]

    @property
    def train_specimens(self) -> set[str]:
        return {r["specimen"] for r in self.train_regions}

    @property
    def excluded_specimens(self) -> set[str]:
        return {r["specimen"] for r in self.predict_regions}


def resolve_fold(dataset: Dataset, fold: str) -> FoldSpec:
    """outer_S: train on the two specimens other than S, predict S (the starter's fold for S).
    inner_S: train on S only, predict the other two specimens (the same fold, roles swapped).
    """
    kind, specimen = parse_fold(fold)
    all_specimens = {r["specimen"] for r in dataset.regions}
    for held_out, train, test in dataset.folds():
        if held_out != specimen:
            continue
        train_regions, predict_regions = (train, test) if kind == "outer" else (test, train)
        spec = FoldSpec(fold, kind, specimen, tuple(train_regions), tuple(predict_regions))
        if spec.train_specimens & spec.excluded_specimens:
            raise LeakageError(f"{fold}: a specimen is both trained on and predicted")
        if kind == "outer" and spec.train_specimens != all_specimens - {specimen}:
            raise LeakageError(f"{fold}: outer fold must train on every other specimen")
        if kind == "inner" and spec.train_specimens != {specimen}:
            raise LeakageError(f"{fold}: inner fold must train on {specimen} only")
        return spec
    raise ValueError(f"specimen {specimen!r} not in dataset (specimens: {sorted(all_specimens)})")


class TrainingAccess:
    """The only way the trainer reads arrays. Refuses any region outside the fold's
    training set, so a held-out (or, for inner folds, non-training) specimen can never
    be loaded by training code, whatever the caller asks for."""

    def __init__(self, dataset: Dataset, spec: FoldSpec):
        self._dataset = dataset
        self.spec = spec
        self._specimen_of = {r["roi"]: r["specimen"] for r in dataset.regions}
        self._allowed = set(spec.train_rois)
        for roi in self._allowed:
            if self._specimen_of.get(roi) not in spec.train_specimens:
                raise LeakageError(f"{roi} is not a region of a training specimen of {spec.fold}")
        self.loaded: list[tuple[str, str]] = []  # audit trail (roi, what)

    def check(self, roi: str) -> None:
        specimen = self._specimen_of.get(roi)
        if roi not in self._allowed or specimen not in self.spec.train_specimens:
            raise LeakageError(
                f"refused: {roi} (specimen {specimen}) is not a training region of "
                f"{self.spec.fold} (training specimens {sorted(self.spec.train_specimens)})"
            )

    def image(self, roi: str, view: str) -> np.ndarray:
        self.check(roi)
        self.loaded.append((roi, view))
        return self._dataset.image(roi, view)

    def label(self, roi: str) -> np.ndarray:
        self.check(roi)
        self.loaded.append((roi, "label"))
        return self._dataset.label(roi)


# ------------------------------------------------------------ labels and band


def disk(radius: int) -> np.ndarray:
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    return (yy * yy + xx * xx) <= radius * radius


def boundary_band(label: np.ndarray, radius: int = 2) -> np.ndarray:
    """dilate(label) XOR erode(label) with a Euclidean disk of the given radius.

    The label is edge-padded first, so the image border is not treated as a phase
    boundary. A pixel is in the band iff a pixel of the other class lies within
    `radius` (Euclidean) inside the image.
    """
    lab = np.pad(np.asarray(label, bool), radius, mode="edge")
    fp = disk(radius)
    dilated = ndimage.binary_dilation(lab, structure=fp)
    eroded = ndimage.binary_erosion(lab, structure=fp, border_value=1)
    return (dilated ^ eroded)[radius:-radius, radius:-radius]


def training_target(label: np.ndarray, radius: int = 2, valid: np.ndarray | None = None) -> np.ndarray:
    """uint8 map: 0 background, 1 carbide, 2 ignore (boundary band, or no valid class).

    The starter's prepare() refuses any mask colour outside the seven-class palette, and
    all 48 raw masks were checked to contain none, so `valid` is None for this data; the
    argument exists so an invalid-pixel mask would be honoured if one ever appears.
    """
    y = np.asarray(label, bool).astype(np.uint8)
    y[boundary_band(label, radius)] = IGNORE
    if valid is not None:
        y[~np.asarray(valid, bool)] = IGNORE
    return y


def zscore_stats(window_uint8: np.ndarray, eps: float = 1e-6) -> tuple[float, float]:
    """Mean and std on the [0, 1] scale, as the nanowire script does (std + eps)."""
    a = np.asarray(window_uint8)
    return float(a.mean(dtype=np.float64)) / 255.0, float(a.std(dtype=np.float64)) / 255.0 + eps


def normalise_whole(image_uint8: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Inference normalisation: z-score over the whole image being predicted (the 1024 crop)."""
    mean, std = zscore_stats(image_uint8, eps)
    return ((np.asarray(image_uint8, np.float32) / 255.0 - mean) / std).astype(np.float32)


# ------------------------------------------------------------------- helpers


def run_dir(out_root, fold: str, seed: int) -> Path:
    return Path(out_root) / fold / f"seed{seed}"


def cache_dir(cache_root, fold: str, seed: int) -> Path:
    return Path(cache_root) / fold / f"seed{seed}"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def code_sha256() -> dict[str, str]:
    here = Path(__file__).resolve().parent
    return {p.name: sha256_file(p) for p in sorted(here.glob("*.py"))}


def git_state(root: Path = REPO_ROOT) -> dict:
    def run(*args):
        try:
            return subprocess.run(
                ["git", *args], cwd=root, capture_output=True, text=True, timeout=20
            ).stdout.strip()
        except Exception:  # git missing: record that, do not fail training
            return None

    head = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {"head": head, "dirty": bool(status) if status is not None else None}


def now_stamps() -> dict[str, str]:
    t = time.time()
    return {
        "local": datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds"),
        "utc": datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds"),
        "epoch": t,
    }


def versions() -> dict:
    import cv2
    import scipy
    import torch

    try:
        import segmentation_models_pytorch as smp

        smp_version = smp.__version__
    except Exception:
        smp_version = None
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "segmentation_models_pytorch": smp_version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "opencv": cv2.__version__,
    }


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    replace_with_retry(tmp, path)


def atomic_write_json(path: Path, obj) -> None:
    atomic_write_bytes(path, (json.dumps(obj, indent=2) + "\n").encode("utf-8"))


def replace_with_retry(src: Path, dst: Path, tries: int = 20) -> None:
    """os.replace, retried: on Windows a scanner may hold the target open briefly."""
    for i in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.25)


def index_sha256(data_path) -> str:
    return sha256_file(Path(data_path) / "index.json")
