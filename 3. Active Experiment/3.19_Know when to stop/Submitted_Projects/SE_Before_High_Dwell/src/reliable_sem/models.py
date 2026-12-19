"""Leak-free cross-specimen segmentation models and morphological post-processing."""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, zoom
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from skimage.morphology import remove_small_holes, remove_small_objects

from .core import iou
from .features import combine_view_features, extract_view_features


@dataclass(frozen=True)
class SegmenterPrediction:
    prob_map: np.ndarray
    mask: np.ndarray
    fraction: float
    raw_fraction: float
    threshold: float
    uncertainty_stats: dict[str, float]


def postprocess_mask(
    prob_map: np.ndarray,
    threshold: float = 0.5,
    min_area: int = 400,
    hole_area: int = 800,
) -> np.ndarray:
    """Threshold probability map and remove tiny matrix specks and interior holes."""
    raw = np.asarray(prob_map >= threshold, dtype=bool)
    if not raw.any() or raw.all():
        return raw
    obj_kwargs = (
        {"max_size": max(0, min_area - 1)}
        if "max_size" in inspect.signature(remove_small_objects).parameters
        else {"min_size": min_area}
    )
    cleaned = remove_small_objects(raw, **obj_kwargs)
    if not cleaned.any():
        return cleaned
    hole_kwargs = (
        {"max_size": max(0, hole_area - 1)}
        if "max_size" in inspect.signature(remove_small_holes).parameters
        else {"area_threshold": hole_area}
    )
    cleaned = remove_small_holes(cleaned, **hole_kwargs)
    return np.asarray(cleaned, dtype=bool)


def _upsample_prob(prob_ds: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Bilinearly upsample downsampled probability map to target (H, W)."""
    th, tw = target_hw
    dh, dw = prob_ds.shape
    if (dh, dw) == (th, tw):
        return np.clip(prob_ds, 0.0, 1.0).astype(np.float32, copy=False)
    up = zoom(prob_ds, (th / dh, tw / dw), order=1)
    return np.clip(up, 0.0, 1.0).astype(np.float32, copy=False)


def _downsample_mask(mask: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Downsample binary GT mask to feature grid via block majority or nearest."""
    th, tw = target_hw
    h, w = mask.shape
    if (h, w) == (th, tw):
        return mask.astype(bool, copy=False)
    if h % th == 0 and w % tw == 0:
        fh, fw = h // th, w // tw
        return mask.reshape(th, fh, tw, fw).mean(axis=(1, 3)) >= 0.5
    return zoom(mask.astype(np.float32), (th / h, tw / w), order=0) >= 0.5


class _SoftEnsemble:
    """Equal-weight soft-probability ensemble of regularized LogisticRegression and HGB."""

    def __init__(self, seed: int):
        self.lr = _build_estimator("logreg", seed)
        self.hgb = _build_estimator("hgb", seed)

    def fit(self, x: np.ndarray, y: np.ndarray) -> _SoftEnsemble:
        self.lr.fit(x, y)
        self.hgb.fit(x, y)
        return self

    def predict_member_probs(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.lr.predict_proba(x)[:, 1], self.hgb.predict_proba(x)[:, 1]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        p_lr, p_hgb = self.predict_member_probs(x)
        p = 0.5 * (p_lr + p_hgb)
        return np.column_stack([1.0 - p, p])


def _build_estimator(backbone: str, seed: int):
    if backbone == "logreg":
        lr_params = inspect.signature(LogisticRegression.__init__).parameters
        reg_kw = {"alpha": 20.0} if "alpha" in lr_params else {"C": 0.05}
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=500, random_state=seed, **reg_kw),
        )
    if backbone == "hgb":
        return HistGradientBoostingClassifier(
            max_depth=3,
            max_iter=120,
            learning_rate=0.05,
            min_samples_leaf=250,
            l2_regularization=20.0,
            random_state=seed,
        )
    if backbone == "rf":
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            min_samples_leaf=150,
            max_features="sqrt",
            n_jobs=-1,
            random_state=seed,
        )
    if backbone == "ensemble":
        return _SoftEnsemble(seed)
    raise ValueError(f"Unknown backbone: {backbone}")


class MultiViewSegmenter:
    """Cross-specimen pixel segmenter operating on cached or raw image views."""

    def __init__(
        self,
        views: tuple[str, ...],
        backbone: str = "hgb",
        downsample: int = 2,
        n_samples_per_roi: int = 8000,
        tune_threshold: bool = True,
        postprocess: bool = True,
        min_area: int = 400,
        hole_area: int = 800,
        seed: int = 42,
    ):
        self.views = tuple(views)
        self.backbone = backbone
        self.downsample = downsample
        self.n_samples_per_roi = n_samples_per_roi
        self.tune_threshold = tune_threshold
        self.postprocess = postprocess
        self.min_area = min_area
        self.hole_area = hole_area
        self.seed = seed
        self.threshold_ = 0.5
        self.estimator_ = None
        self.feature_names_: list[str] = []
        self.training_specimens: set[str] = set()

    def _sample_training_pixels(
        self,
        regions,
        feature_lookup,
        label_loader,
        seed_offset: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.seed + seed_offset)
        xs, ys = [], []
        for r in regions:
            feat_hwc, names = combine_view_features(feature_lookup(r["roi"]), self.views)
            self.feature_names_ = names
            dh, dw, c = feat_hwc.shape
            lbl_ds = _downsample_mask(label_loader(r["roi"]), (dh, dw))
            n_pix = dh * dw
            n_take = min(self.n_samples_per_roi, n_pix)
            idx = rng.choice(n_pix, size=n_take, replace=False)
            xs.append(feat_hwc.reshape(n_pix, c)[idx])
            ys.append(lbl_ds.ravel()[idx].astype(np.int32))
        return np.vstack(xs), np.concatenate(ys)

    def _predict_prob_from_feats(
        self, estimator, feat_hwc: np.ndarray, target_hw: tuple[int, int]
    ) -> np.ndarray:
        dh, dw, c = feat_hwc.shape
        probs = estimator.predict_proba(feat_hwc.reshape(dh * dw, c))[:, 1]
        return _upsample_prob(probs.reshape(dh, dw), target_hw)

    def fit(
        self,
        regions,
        image_loader,
        label_loader,
        feature_cache: dict[str, dict[str, np.ndarray]] | None = None,
    ) -> MultiViewSegmenter:
        self.training_specimens = {r["specimen"] for r in regions}

        def get_feats(roi: str) -> dict[str, np.ndarray]:
            if feature_cache is not None and roi in feature_cache:
                return feature_cache[roi]
            out = {}
            for v in self.views:
                arr, _, _ = extract_view_features(
                    image_loader(roi, v), downsample=self.downsample
                )
                out[v] = arr
            return out

        specimens = sorted(self.training_specimens)
        if self.tune_threshold and len(specimens) >= 2:
            oof_probs = []
            oof_labels = []
            for fold_idx, val_spec in enumerate(specimens):
                tr_regs = [r for r in regions if r["specimen"] != val_spec]
                va_regs = [r for r in regions if r["specimen"] == val_spec]
                x_tr, y_tr = self._sample_training_pixels(
                    tr_regs, get_feats, label_loader, seed_offset=fold_idx + 1
                )
                est = _build_estimator(self.backbone, self.seed + fold_idx + 1)
                est.fit(x_tr, y_tr)
                for r in va_regs:
                    lbl = label_loader(r["roi"])
                    f_hwc, _ = combine_view_features(get_feats(r["roi"]), self.views)
                    oof_probs.append(self._predict_prob_from_feats(est, f_hwc, lbl.shape))
                    oof_labels.append(lbl)

            candidates = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
            best_score = -1.0
            best_t = 0.5
            for t in candidates:
                ious = []
                for prob, lbl in zip(oof_probs, oof_labels):
                    m = (
                        postprocess_mask(prob, t, self.min_area, self.hole_area)
                        if self.postprocess
                        else (prob >= t)
                    )
                    ious.append(iou(m, lbl))
                mean_iou = float(np.mean(ious))
                # Tie-break near 0.50
                if mean_iou > best_score + 1e-6:
                    best_score = mean_iou
                    best_t = t
            self.threshold_ = best_t
        else:
            self.threshold_ = 0.5

        x_all, y_all = self._sample_training_pixels(
            regions, get_feats, label_loader, seed_offset=0
        )
        self.estimator_ = _build_estimator(self.backbone, self.seed)
        self.estimator_.fit(x_all, y_all)
        return self

    def predict_from_features(
        self,
        view_feats: dict[str, np.ndarray],
        target_hw: tuple[int, int] = (1024, 1024),
    ) -> SegmenterPrediction:
        if self.estimator_ is None:
            raise RuntimeError("Model must be fitted before predict")
        feat_hwc, _ = combine_view_features(view_feats, self.views)
        dh, dw, c = feat_hwc.shape
        if isinstance(self.estimator_, _SoftEnsemble):
            p_lr_ds, p_hgb_ds = self.estimator_.predict_member_probs(
                feat_hwc.reshape(dh * dw, c)
            )
            p_lr = _upsample_prob(p_lr_ds.reshape(dh, dw), target_hw)
            p_hgb = _upsample_prob(p_hgb_ds.reshape(dh, dw), target_hw)
            prob_map = 0.5 * (p_lr + p_hgb)
            model_disagree_pp = (
                0.5
                * abs(
                    float((p_lr >= self.threshold_).mean())
                    - float((p_hgb >= self.threshold_).mean())
                )
                * 100.0
            )
        else:
            prob_map = self._predict_prob_from_feats(self.estimator_, feat_hwc, target_hw)
            model_disagree_pp = 0.0

        raw_mask = prob_map >= self.threshold_
        raw_fraction = float(raw_mask.mean())
        mask = (
            postprocess_mask(prob_map, self.threshold_, self.min_area, self.hole_area)
            if self.postprocess
            else raw_mask
        )
        fraction = float(mask.mean())

        # Label-free uncertainty / stability diagnostics for downstream stopping
        p_clip = np.clip(prob_map, 1e-6, 1.0 - 1e-6)
        entropy = -(p_clip * np.log2(p_clip) + (1.0 - p_clip) * np.log2(1.0 - p_clip))
        uncertain_pix_frac = float(((prob_map > 0.30) & (prob_map < 0.70)).mean())
        calib_band_pp = 0.5 * uncertain_pix_frac * 100.0
        f_plus = float((prob_map >= min(0.95, self.threshold_ + 0.05)).mean())
        f_minus = float((prob_map >= max(0.05, self.threshold_ - 0.05)).mean())
        # Rough perimeter proxy on 2x subsampled mask for speed
        m_sub = mask[::2, ::2]
        perim = float(np.count_nonzero(binary_dilation(m_sub) ^ m_sub))
        area = float(np.count_nonzero(m_sub))
        uncertainty_stats = {
            "mean_entropy": float(entropy.mean()),
            "uncertain_pix_frac": uncertain_pix_frac,
            "calib_band_pp": calib_band_pp,
            "model_disagree_pp": float(model_disagree_pp),
            "thresh_sens_pp": abs(f_plus - f_minus) * 100.0,
            "postproc_delta_pp": abs(fraction - raw_fraction) * 100.0,
            "perim_area_ratio": perim / max(area, 1.0),
        }
        return SegmenterPrediction(
            prob_map=prob_map,
            mask=mask,
            fraction=fraction,
            raw_fraction=raw_fraction,
            threshold=self.threshold_,
            uncertainty_stats=uncertainty_stats,
        )

    def predict(
        self, images_by_view: dict[str, np.ndarray]
    ) -> SegmenterPrediction:
        view_feats = {}
        target_hw = None
        for v in self.views:
            img = images_by_view[v]
            target_hw = img.shape
            arr, _, _ = extract_view_features(img, downsample=self.downsample)
            view_feats[v] = arr
        assert target_hw is not None
        return self.predict_from_features(view_feats, target_hw=target_hw)
