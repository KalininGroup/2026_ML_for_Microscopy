"""Streaming RMSE calibration on held-out measurements from calibration images."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from math import sqrt

import numpy as np
from scipy.ndimage import distance_transform_edt

from .api import Input, Prediction

_DISTANCE_EDGES = (2, 4, 8, 16, 32)
_MIN_GROUPS = 2
_RELATIVE_FLOOR = 1e-6
_FLOAT32 = np.finfo(np.float32)
_ALL_PIXELS = -1


@dataclass
class _MeanSquare:
    total: float = 0.0
    cases: int = 0

    def add(self, mean_square: float) -> None:
        self.total += mean_square
        self.cases += 1

    @property
    def value(self) -> float:
        return self.total / self.cases


def _visible_range(x: Input) -> float:
    visible = x.image[~x.mask]
    if not visible.size:
        raise ValueError("calibration requires visible measurements")
    scale = float(visible.max()) - float(visible.min())
    if not np.isfinite(scale):
        raise ValueError("visible measurement range must be finite")
    return scale or 1.0


def _distance_bins(mask: np.ndarray, selected: np.ndarray) -> np.ndarray:
    distance = distance_transform_edt(mask)[selected]
    return np.searchsorted(_DISTANCE_EDGES, distance, side="right")


def _effective_raw(
    prediction: Prediction, selected: np.ndarray, sigma_floor: float
) -> np.ndarray:
    raw = prediction.std_raw
    if raw is None or raw.shape != selected.shape:
        raise ValueError("scale calibration requires an image-shaped std_raw")
    values = raw[selected].astype(np.float64, copy=False)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(
            "raw standard deviations on missing pixels must be finite and nonnegative"
        )
    return np.maximum(values, sigma_floor)


def _root(mean_square: float) -> float:
    return max(sqrt(mean_square), _RELATIVE_FLOOR)


class Calibrator:
    """Estimate constant, distance-dependent or multiplicative uncertainty.

    Weight pixels equally within a case (and distance bin, when applicable).
    Average mean squares over repetitions, images, mask types and datasets in
    that order. Distances are Euclidean distances to the nearest visible pixel.
    Each Calibrator is fitted to one prediction configuration and rotation.
    """

    def __init__(self, kind: str) -> None:
        if kind not in {"constant", "mask", "distance", "scale"}:
            raise ValueError(f"unknown calibration kind {kind!r}")
        self.kind = kind
        self._images: dict[tuple[str, str, str], dict[int, _MeanSquare]] = {}
        self._parameters: dict | None = None
        self._groups = {}

    def update(
        self,
        x: Input,
        p: Prediction,
        truth: np.ndarray,
        holdout: np.ndarray,
        image_id: str,
        group_id: str | None = None,
    ) -> None:
        """Accumulate one case using only known target pixels in its holdout."""
        if truth.shape != x.image.shape or p.mean.shape != x.image.shape:
            raise ValueError(
                "calibration truth and prediction must match the input image shape"
            )
        if holdout.shape != x.image.shape or holdout.dtype != np.dtype(bool):
            raise ValueError(
                "calibration holdout must be an image-shaped boolean array"
            )
        if not holdout.any() or not x.mask[holdout].all():
            raise ValueError(
                "calibration holdout must be a nonempty subset of the input mask"
            )

        scale = _visible_range(x)
        error = p.mean[holdout].astype(np.float64, copy=False) - truth[holdout]
        denominator = scale
        if self.kind == "scale":
            denominator = _effective_raw(p, holdout, scale * _RELATIVE_FLOOR)
        squared = np.square(error / denominator)
        if not np.isfinite(squared).all():
            raise ValueError("calibration holdout errors must be finite")

        self._groups[x.dataset, image_id] = group_id or image_id
        image = self._images.setdefault((x.dataset, x.mask_kind, image_id), {})
        image.setdefault(_ALL_PIXELS, _MeanSquare()).add(float(squared.mean()))
        if self.kind == "distance":
            bins = _distance_bins(x.mask, holdout)
            counts = np.bincount(bins)
            totals = np.bincount(bins, weights=squared)
            for index in np.flatnonzero(counts):
                image.setdefault(int(index), _MeanSquare()).add(
                    float(totals[index] / counts[index])
                )
        self._parameters = None

    def discard(self, dataset: str) -> None:
        """Remove partial evidence before fitting a shared scale on remaining channels."""
        self._images = {k: v for k, v in self._images.items() if k[0] != dataset}
        self._groups = {k: v for k, v in self._groups.items() if k[0] != dataset}
        self._parameters = None

    def _fit(self) -> dict:
        """Reduce image-level moments to prediction parameters once per fit."""
        if self._parameters is not None:
            return self._parameters

        images_by_dataset = defaultdict(set)
        support = defaultdict(set)
        grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        cases = 0
        for (dataset, mask_kind, image_id), image in sorted(self._images.items()):
            cases += image[_ALL_PIXELS].cases
            images_by_dataset[dataset].add(image_id)
            for index, moment in image.items():
                grouped[dataset][mask_kind][index].append(moment.value)
                support[dataset, mask_kind, index].add(self._groups[dataset, image_id])

        datasets = {}
        dataset_mse = []
        for dataset, mask_groups in grouped.items():
            masks = {}
            mask_mse = []
            for mask_kind, bins in mask_groups.items():
                observations = bins[_ALL_PIXELS]
                mse = float(np.mean(observations))
                mask_mse.append(mse)
                mask = {
                    "images": len(observations),
                    "groups": len(support[dataset, mask_kind, _ALL_PIXELS]),
                    "relative_std": _root(mse),
                }
                if self.kind == "distance":
                    distances = []
                    for index in range(len(_DISTANCE_EDGES) + 1):
                        observations = bins.get(index, [])
                        distances.append(
                            {
                                "images": len(observations),
                                "groups": len(support[dataset, mask_kind, index]),
                                "relative_std": _root(float(np.mean(observations)))
                                if observations
                                else None,
                            }
                        )
                    mask["distance_bins"] = distances
                masks[mask_kind] = mask
            mse = float(np.mean(mask_mse))
            dataset_mse.append(mse)
            datasets[dataset] = {
                "images": len(images_by_dataset[dataset]),
                "groups": len(
                    {self._groups[dataset, i] for i in images_by_dataset[dataset]}
                ),
                "relative_std": _root(mse),
                "masks": masks,
            }

        single_group = sorted(
            name for name, stats in datasets.items() if stats["groups"] == 1
        )
        global_std = _root(float(np.mean(dataset_mse))) if dataset_mse else None
        parameters = {
            "kind": self.kind,
            "single_group_channels": single_group,
            "cases": cases,
            "images": sum(map(len, images_by_dataset.values())),
            "input_scale": "visible_range_or_one",
            "relative_floor": _RELATIVE_FLOOR,
            "weighting": "equal_pixels_per_case_bin_then_replicates_images_mask_types_datasets",
        }
        if self.kind == "scale":
            parameters["factor"] = global_std
        else:
            parameters.update(global_relative_std=global_std, datasets=datasets)
        if self.kind == "distance":
            parameters.update(
                distance_edges=list(_DISTANCE_EDGES), min_groups=_MIN_GROUPS
            )
        self._parameters = parameters
        return parameters

    def predict(self, x: Input, p: Prediction) -> np.ndarray:
        """Return calibrated sigma in measurement units, zero at measured pixels."""
        params = self._fit()
        if not params["cases"]:
            raise ValueError("calibration requires at least one fitted case")

        scale = _visible_range(x)
        floor = max(scale * _RELATIVE_FLOOR, float(_FLOAT32.smallest_subnormal))
        if self.kind == "scale":
            sigma = params["factor"] * _effective_raw(p, x.mask, floor)
        else:
            dataset = params["datasets"].get(x.dataset)
            relative = params["global_relative_std"]
            if dataset:
                relative = dataset["relative_std"]
            mask = dataset["masks"].get(x.mask_kind) if dataset else None
            supported = mask and mask["groups"] >= _MIN_GROUPS
            if self.kind in {"distance", "mask"} and supported:
                relative = mask["relative_std"]
            if self.kind == "distance" and supported:
                bin_std = [
                    bin_stats["relative_std"]
                    if bin_stats["groups"] >= _MIN_GROUPS
                    else relative
                    for bin_stats in mask["distance_bins"]
                ]
                relative = np.asarray(bin_std)[_distance_bins(x.mask, x.mask)]
            sigma = scale * relative

        result = np.zeros(x.image.shape, dtype=np.float64)
        result[x.mask] = np.clip(sigma, floor, _FLOAT32.max)
        return result

    @classmethod
    def from_state(cls, state: dict):
        """Restore frozen calibration parameters for offline original-image export."""
        instance = cls(state["kind"])
        instance._parameters = deepcopy(state)
        return instance

    def state(self) -> dict:
        """Return fitted parameters and calibration coverage as JSON-native values."""
        return deepcopy(self._fit())
