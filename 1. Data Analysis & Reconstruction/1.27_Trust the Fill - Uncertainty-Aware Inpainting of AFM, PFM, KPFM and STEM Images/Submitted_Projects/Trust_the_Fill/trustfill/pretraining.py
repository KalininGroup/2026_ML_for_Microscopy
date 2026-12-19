"""Optional pretraining-only input. Never imported by the Challenge runner."""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .api import MASKS, Input, TrainingExample
from .masks import proposals

CHANNELS = {
    "mos2": ("afm_height", "topography"),
    "basno3": ("afm_height",),
    "warwick": ("stem",),
    "simulated_graphene": ("stem",),
}
WARWICK = ("dropped_pixels", "blobs", "random_lines", "scan_lines")


@dataclass(frozen=True)
class PretrainingData:
    name: str
    images: np.ndarray
    groups: dict[str, list[int]]
    source: str
    license: str

    def example(
        self,
        index: int,
        dataset: str,
        kind: str,
        seed: int,
        transform: Callable | None = None,
    ) -> TrainingExample:
        """Optionally crop/augment a training image, then mask and standardize it."""
        if dataset not in CHANNELS[self.name] or kind not in (
            WARWICK if self.name == "warwick" else MASKS
        ):
            raise ValueError(f"{self.name} does not support {dataset}/{kind}")
        image = self.images[index].copy()
        rng = np.random.default_rng(seed)
        if transform is not None:
            image = np.asarray(transform(image, rng), dtype=np.float32)
        if image.ndim != 2 or not np.isfinite(image).all():
            raise ValueError("pretraining requires a complete finite 2D image")
        replicate = int(rng.integers(5)) if kind == "cutoff" else 0
        for h, _ in proposals(kind, np.ones_like(image, dtype=bool), rng, replicate):
            if h.any() and not h.all():
                break
        else:
            raise ValueError("no usable mask on crop")
        visible = image[~h].astype(float)
        normalized = (
            (image.astype(float) - visible.mean()) / (visible.std() or 1.0)
        ).astype(np.float32)
        x = Input(np.where(h, np.nan, normalized), h.copy(), dataset, kind, {}, seed)
        return TrainingExample(x, np.where(h, normalized, np.nan), h)


def load_pretraining(path: Path) -> PretrainingData:
    """Load one processed NPZ at native resolution. Split by group before sampling."""
    path = Path(path)
    if path.stem not in CHANNELS:
        raise ValueError(f"unknown pretraining archive {path.name}")
    with np.load(path, allow_pickle=False) as archive:
        images, ids = archive["images"], archive["sample_ids"]
        source, license_name = archive["source"], archive["license"]
    if (
        images.dtype != np.float32
        or images.ndim != 3
        or not images.size
        or ids.shape != (len(images),)
        or ids.dtype.kind not in "US"
        or any(
            x.shape != () or x.dtype.kind not in "US" for x in (source, license_name)
        )
    ):
        raise ValueError("invalid processed NPZ schema")
    groups = defaultdict(list)
    for i, sample_id in enumerate(ids.astype(str)):
        if not sample_id.strip():
            raise ValueError("empty sample_id")
        groups[str(sample_id)].append(i)
    images.flags.writeable = False
    return PretrainingData(
        path.stem,
        images,
        dict(groups),
        str(source.astype(str)),
        str(license_name.astype(str)),
    )
