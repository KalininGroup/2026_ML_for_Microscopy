"""Multiscale pixel features and full-crop inference from sampled-pixel fits."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_laplace
from sklearn.ensemble import RandomForestClassifier


def pixel_features(image, view, config):
    settings = config["features"]
    normalization = config["normalization"]
    low, high = np.percentile(image, normalization["percentiles"])
    normalized = (image.astype(settings["image_feature_dtype"]) - low) / max(
        high - low, normalization["minimum_range"]
    )
    normalized = np.asarray(
        np.clip(normalized, *normalization["clip"]), dtype=settings["image_feature_dtype"]
    )
    filter_options = {
        "mode": settings["gaussian_boundary"],
        "truncate": settings["gaussian_truncate"],
    }
    scales = settings["scales_px"]
    features = np.empty((*image.shape, 6 * len(scales) + 2), dtype=normalized.dtype)
    features[..., 0] = normalized
    column = 1
    previous_blur = None
    for sigma in scales:
        blur = gaussian_filter(normalized, sigma, **filter_options)
        laplacian = sigma**2 * gaussian_laplace(normalized, sigma, **filter_options)
        dy = sigma * gaussian_filter(normalized, sigma, order=(1, 0), **filter_options)
        dx = sigma * gaussian_filter(normalized, sigma, order=(0, 1), **filter_options)
        integration_sigma = sigma * settings["structure_tensor_integration_scale_factor"]
        yy = gaussian_filter(dy * dy, integration_sigma, **filter_options)
        xx = gaussian_filter(dx * dx, integration_sigma, **filter_options)
        xy = gaussian_filter(dx * dy, integration_sigma, **filter_options)
        eigenvalue_gap = np.hypot(xx - yy, 2 * xy)
        for feature in (blur, laplacian, np.hypot(dx, dy),
                        (xx + yy + eigenvalue_gap) / 2, (xx + yy - eigenvalue_gap) / 2):
            features[..., column] = feature
            column += 1
        if previous_blur is not None:
            features[..., column] = previous_blur - blur
            column += 1
        previous_blur = blur
    features[..., column] = view.startswith("se_")
    features[..., column + 1] = view.endswith("_high")
    return features.reshape(image.size, -1)


@dataclass(frozen=True)
class Estimate:
    fraction: float
    mask: np.ndarray | None

    @classmethod
    def from_mask(cls, mask):
        return cls(float(mask.mean()), mask)


@dataclass(frozen=True)
class ForestView:
    estimate: Estimate
    probability: np.ndarray
    tree_area_sd_pp: float


class PixelForest:
    def __init__(self, config, jobs):
        self.config = config
        options = dict(config["forest"])
        options.pop("shared_across_views")
        self.jobs = min(jobs, options.pop("n_jobs_max"))
        self.model = RandomForestClassifier(**options, n_jobs=self.jobs)
        self.threshold = config["inference"]["mask_threshold"]

    def fit(self, regions, image_loader, label_loader):
        sampling = self.config["pixel_sampling"]
        rng = np.random.default_rng(sampling["seed"])
        sampled_features, sampled_labels = [], []
        for region in sorted(regions, key=lambda r: r["roi"]):
            roi = region["roi"]
            label = label_loader(roi)
            count = min(sampling["per_training_image"], label.size)
            for view in self.config["input_views"]:
                image = image_loader(roi, view)
                if image.shape != label.shape:
                    raise ValueError(f"Image and label size differ for {roi}, {view}")
                indices = np.sort(rng.choice(label.size, count, replace=False))
                sampled_features.append(pixel_features(image, view, self.config)[indices])
                sampled_labels.append(label.ravel()[indices])
        self.model.fit(np.concatenate(sampled_features), np.concatenate(sampled_labels))
        return self

    def predict(self, image, view):
        features = pixel_features(image, view, self.config)
        batch_size = self.config["inference"]["batch_pixels"]
        threshold = self.threshold
        positive = np.flatnonzero(self.model.classes_ == 1)
        trees = self.model.estimators_
        if self.model.n_classes_ == 1:
            probability = np.full(image.shape, float(positive.size))
            return ForestView(Estimate.from_mask(probability >= threshold), probability, 0.0)

        def predict_batch(batch):
            probability_sum = np.zeros(len(batch), dtype=np.float64)
            positive_counts = np.empty(len(trees), dtype=np.int64)
            for index, tree in enumerate(trees):
                probability = tree.predict_proba(batch, check_input=False)[:, positive[0]]
                probability_sum += probability
                positive_counts[index] = np.count_nonzero(probability >= threshold)
            return probability_sum / len(trees), positive_counts

        batches = (features[start:start + batch_size]
                   for start in range(0, len(features), batch_size))
        with ThreadPoolExecutor(max_workers=self.jobs) as executor:
            outputs = list(executor.map(predict_batch, batches))
        probabilities = np.concatenate([p for p, _ in outputs]).reshape(image.shape)
        tree_fractions = np.sum([n for _, n in outputs], axis=0) / image.size
        return ForestView(
            Estimate.from_mask(probabilities >= threshold),
            probabilities,
            float(100 * np.std(tree_fractions)),
        )

    def fuse(self, bse, se):
        fused = Estimate.from_mask((bse.probability + se.probability) / 2 >= self.threshold)
        risk = max(bse.tree_area_sd_pp, se.tree_area_sd_pp,
                   100 * abs(bse.estimate.fraction - se.estimate.fraction))
        return fused, risk
