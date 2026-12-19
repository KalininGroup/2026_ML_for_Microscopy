"""Epistemic inter-specimen spread and cross-detector uncertainty quantification."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .core import iou
from .features import extract_view_features
from .models import MultiViewSegmenter, SegmenterPrediction


@dataclass(frozen=True)
class StageAssessment:
    stage: str
    views_used: tuple[str, ...]
    prediction: SegmenterPrediction
    risk_pp: float
    calibrated_risk_pp: float | None
    calib_band_pp: float
    model_disagree_pp: float
    thresh_sens_pp: float
    epistemic_std_pp: float
    det_disagree_pp: float
    det_mask_disagree: float
    dwell_shift_pp: float
    perim_area_ratio: float


class FoldModelBundle:
    """Models and inter-specimen epistemic ensembles fitted strictly on training specimens."""

    def __init__(
        self,
        backbone: str = "logreg",
        downsample: int = 2,
        n_samples_per_roi: int = 8000,
        tune_threshold: bool = False,
        postprocess: bool = True,
        min_area: int = 400,
        hole_area: int = 800,
        seed: int = 42,
    ):
        self.backbone = backbone
        self.downsample = downsample
        self.n_samples_per_roi = n_samples_per_roi
        self.tune_threshold = tune_threshold
        self.postprocess = postprocess
        self.min_area = min_area
        self.hole_area = hole_area
        self.seed = seed

        self.held_out_specimen: str | None = None
        self.training_specimens: set[str] = set()
        self.models: dict[str, MultiViewSegmenter] = {}
        self.sub_models: dict[str, list[MultiViewSegmenter]] = {}
        self._calibrators: dict[str, tuple[StandardScaler, Ridge]] = {}

    def _make_seg(
        self, views: tuple[str, ...], tune_threshold: bool, seed_offset: int = 0
    ) -> MultiViewSegmenter:
        return MultiViewSegmenter(
            views=views,
            backbone=self.backbone,
            downsample=self.downsample,
            n_samples_per_roi=self.n_samples_per_roi,
            tune_threshold=tune_threshold,
            postprocess=self.postprocess,
            min_area=self.min_area,
            hole_area=self.hole_area,
            seed=self.seed + seed_offset,
        )

    def fit(
        self,
        held_out_specimen: str,
        train_regions,
        image_loader,
        label_loader,
        feature_cache: dict[str, dict[str, np.ndarray]] | None = None,
    ) -> FoldModelBundle:
        self.held_out_specimen = held_out_specimen
        self.training_specimens = {r["specimen"] for r in train_regions}
        if held_out_specimen in self.training_specimens:
            raise ValueError("Held-out specimen leaked into training regions")
        if len(self.training_specimens) < 2:
            raise ValueError("Need >= 2 training specimens for epistemic ensemble")

        view_specs = {
            "bse_low": ("bse_low",),
            "se_low": ("se_low",),
            "low_fused": ("bse_low", "se_low"),
            "bse_high": ("bse_high",),
            "high_fused": ("bse_low", "se_low", "bse_high"),
        }
        for key, views in view_specs.items():
            self.models[key] = self._make_seg(views, self.tune_threshold).fit(
                train_regions, image_loader, label_loader, feature_cache=feature_cache
            )

        # Inter-specimen sub-models (1 specimen each) for epistemic spread & inner-CV risk calibration
        specimens = sorted(self.training_specimens)
        self.sub_models = {k: [] for k in ("bse_low", "se_low", "low_fused", "high_fused")}
        for s_idx, spec in enumerate(specimens):
            spec_regs = [r for r in train_regions if r["specimen"] == spec]
            for key in self.sub_models:
                sub = self._make_seg(
                    view_specs[key], tune_threshold=False, seed_offset=100 + s_idx
                ).fit(spec_regs, image_loader, label_loader, feature_cache=feature_cache)
                self.sub_models[key].append(sub)

        # Fit inner-CV Ridge risk calibrators strictly on training specimens (OOF predictions)
        self._fit_inner_calibrators(
            specimens, train_regions, image_loader, label_loader, feature_cache
        )
        return self

    def _get_roi_feats(
        self,
        roi: str,
        views: tuple[str, ...],
        image_loader,
        feature_cache: dict[str, dict[str, np.ndarray]] | None,
    ) -> dict[str, np.ndarray]:
        if feature_cache is not None and roi in feature_cache:
            return {v: feature_cache[roi][v] for v in views}
        out = {}
        for v in views:
            arr, _, _ = extract_view_features(
                image_loader(roi, v), downsample=self.downsample
            )
            out[v] = arr
        return out

    def _fit_inner_calibrators(
        self,
        specimens: list[str],
        train_regions,
        image_loader,
        label_loader,
        feature_cache: dict[str, dict[str, np.ndarray]] | None,
    ) -> None:
        s1_feats, s1_errs = [], []
        s2_feats, s2_errs = [], []
        for val_idx, val_spec in enumerate(specimens):
            # Predict held-in validation specimen using sub-models from other training specimen(s)
            other_idx = [i for i in range(len(specimens)) if i != val_idx]
            val_regs = [r for r in train_regions if r["specimen"] == val_spec]
            for r in val_regs:
                roi = r["roi"]
                truth = label_loader(roi)
                ref_frac = float(truth.mean())
                feats = self._get_roi_feats(
                    roi, ("bse_low", "se_low"), image_loader, feature_cache
                )
                # OOF Stage 1
                m1 = self.sub_models["bse_low"][other_idx[0]]
                p1 = m1.predict_from_features(feats, target_hw=truth.shape)
                s1_feats.append(
                    [
                        p1.uncertainty_stats["thresh_sens_pp"],
                        p1.uncertainty_stats["mean_entropy"],
                        p1.uncertainty_stats["perim_area_ratio"],
                    ]
                )
                s1_errs.append(abs(p1.fraction - ref_frac) * 100.0)

                # OOF Stage 2
                m_se = self.sub_models["se_low"][other_idx[0]]
                m_fus = self.sub_models["low_fused"][other_idx[0]]
                p_se = m_se.predict_from_features(feats, target_hw=truth.shape)
                p_fus = m_fus.predict_from_features(feats, target_hw=truth.shape)
                det_dis = abs(p1.fraction - p_se.fraction) * 100.0
                s2_feats.append(
                    [
                        p_fus.uncertainty_stats["thresh_sens_pp"],
                        det_dis,
                        1.0 - iou(p1.mask, p_se.mask),
                    ]
                )
                s2_errs.append(abs(p_fus.fraction - ref_frac) * 100.0)

        for key, x_list, y_list in (
            ("stage1", s1_feats, s1_errs),
            ("stage2", s2_feats, s2_errs),
        ):
            x = np.asarray(x_list, dtype=np.float64)
            y = np.asarray(y_list, dtype=np.float64)
            scaler = StandardScaler().fit(x)
            ridge = Ridge(alpha=5.0, random_state=self.seed).fit(scaler.transform(x), y)
            self._calibrators[key] = (scaler, ridge)

    def _calibrate(self, key: str, vec: list[float]) -> float | None:
        if key not in self._calibrators:
            return None
        scaler, ridge = self._calibrators[key]
        val = float(ridge.predict(scaler.transform([vec]))[0])
        return max(0.0, val)

    def assess_stage1(
        self, observed_feats: dict[str, np.ndarray], target_hw: tuple[int, int]
    ) -> StageAssessment:
        pred = self.models["bse_low"].predict_from_features(
            observed_feats, target_hw=target_hw
        )
        sub_fracs = [
            m.predict_from_features(observed_feats, target_hw=target_hw).fraction
            for m in self.sub_models["bse_low"]
        ]
        epistemic_std_pp = float(np.std(sub_fracs) * 100.0)
        calib_band_pp = pred.uncertainty_stats["calib_band_pp"]
        model_disagree_pp = pred.uncertainty_stats["model_disagree_pp"]
        thresh_sens_pp = pred.uncertainty_stats["thresh_sens_pp"]
        perim_area = pred.uncertainty_stats["perim_area_ratio"]
        # High perimeter/area (>0.10) exposes thin etched boundary trenches without interior fill
        trench_risk_pp = max(0.0, (perim_area - 0.10) * 150.0)
        risk_pp = float(
            np.sqrt(
                calib_band_pp**2
                + epistemic_std_pp**2
                + model_disagree_pp**2
                + trench_risk_pp**2
            )
        )
        cal = self._calibrate(
            "stage1",
            [thresh_sens_pp, pred.uncertainty_stats["mean_entropy"], perim_area],
        )
        return StageAssessment(
            stage="stage1_bse_low",
            views_used=("bse_low",),
            prediction=pred,
            risk_pp=risk_pp,
            calibrated_risk_pp=cal,
            calib_band_pp=calib_band_pp,
            model_disagree_pp=model_disagree_pp,
            thresh_sens_pp=thresh_sens_pp,
            epistemic_std_pp=epistemic_std_pp,
            det_disagree_pp=0.0,
            det_mask_disagree=0.0,
            dwell_shift_pp=0.0,
            perim_area_ratio=perim_area,
        )

    def assess_stage2(
        self, observed_feats: dict[str, np.ndarray], target_hw: tuple[int, int]
    ) -> StageAssessment:
        pred_bse = self.models["bse_low"].predict_from_features(
            observed_feats, target_hw=target_hw
        )
        pred_se = self.models["se_low"].predict_from_features(
            observed_feats, target_hw=target_hw
        )
        pred_fused = self.models["low_fused"].predict_from_features(
            observed_feats, target_hw=target_hw
        )
        sub_fracs = [
            m.predict_from_features(observed_feats, target_hw=target_hw).fraction
            for m in self.sub_models["low_fused"]
        ]
        epistemic_std_pp = float(np.std(sub_fracs) * 100.0)
        det_disagree_pp = abs(pred_bse.fraction - pred_se.fraction) * 100.0
        det_mask_disagree = 1.0 - iou(pred_bse.mask, pred_se.mask)
        calib_band_pp = pred_fused.uncertainty_stats["calib_band_pp"]
        model_disagree_pp = pred_fused.uncertainty_stats["model_disagree_pp"]
        thresh_sens_pp = pred_fused.uncertainty_stats["thresh_sens_pp"]
        risk_pp = float(
            np.sqrt(
                calib_band_pp**2
                + epistemic_std_pp**2
                + model_disagree_pp**2
            )
        )
        cal = self._calibrate(
            "stage2", [thresh_sens_pp, det_disagree_pp, det_mask_disagree]
        )
        return StageAssessment(
            stage="stage2_low_fused",
            views_used=("bse_low", "se_low"),
            prediction=pred_fused,
            risk_pp=risk_pp,
            calibrated_risk_pp=cal,
            calib_band_pp=calib_band_pp,
            model_disagree_pp=model_disagree_pp,
            thresh_sens_pp=thresh_sens_pp,
            epistemic_std_pp=epistemic_std_pp,
            det_disagree_pp=det_disagree_pp,
            det_mask_disagree=det_mask_disagree,
            dwell_shift_pp=0.0,
            perim_area_ratio=pred_fused.uncertainty_stats["perim_area_ratio"],
        )

    def assess_stage3(
        self, observed_feats: dict[str, np.ndarray], target_hw: tuple[int, int]
    ) -> StageAssessment:
        pred_se = self.models["se_low"].predict_from_features(
            observed_feats, target_hw=target_hw
        )
        pred_low_fused = self.models["low_fused"].predict_from_features(
            observed_feats, target_hw=target_hw
        )
        pred_bse_high = self.models["bse_high"].predict_from_features(
            observed_feats, target_hw=target_hw
        )
        pred_high_fused = self.models["high_fused"].predict_from_features(
            observed_feats, target_hw=target_hw
        )
        sub_fracs = [
            m.predict_from_features(observed_feats, target_hw=target_hw).fraction
            for m in self.sub_models["high_fused"]
        ]
        epistemic_std_pp = float(np.std(sub_fracs) * 100.0)
        det_disagree_high_pp = abs(pred_bse_high.fraction - pred_se.fraction) * 100.0
        det_mask_disagree = 1.0 - iou(pred_bse_high.mask, pred_se.mask)
        dwell_shift_pp = abs(pred_low_fused.fraction - pred_high_fused.fraction) * 100.0
        calib_band_pp = pred_high_fused.uncertainty_stats["calib_band_pp"]
        model_disagree_pp = pred_high_fused.uncertainty_stats["model_disagree_pp"]
        thresh_sens_pp = pred_high_fused.uncertainty_stats["thresh_sens_pp"]
        risk_pp = float(
            np.sqrt(
                calib_band_pp**2
                + epistemic_std_pp**2
                + model_disagree_pp**2
            )
        )
        return StageAssessment(
            stage="stage3_high_fused",
            views_used=("bse_low", "se_low", "bse_high"),
            prediction=pred_high_fused,
            risk_pp=risk_pp,
            calibrated_risk_pp=None,
            calib_band_pp=calib_band_pp,
            model_disagree_pp=model_disagree_pp,
            thresh_sens_pp=thresh_sens_pp,
            epistemic_std_pp=epistemic_std_pp,
            det_disagree_pp=det_disagree_high_pp,
            det_mask_disagree=det_mask_disagree,
            dwell_shift_pp=dwell_shift_pp,
            perim_area_ratio=pred_high_fused.uncertainty_stats["perim_area_ratio"],
        )

    def assess_single_view(
        self, view: str, observed_feats: dict[str, np.ndarray], target_hw: tuple[int, int]
    ) -> StageAssessment:
        if view == "bse_low":
            return self.assess_stage1(observed_feats, target_hw)
        pred = self.models[view].predict_from_features(
            observed_feats, target_hw=target_hw
        )
        calib_band_pp = pred.uncertainty_stats["calib_band_pp"]
        model_disagree_pp = pred.uncertainty_stats["model_disagree_pp"]
        thresh_sens_pp = pred.uncertainty_stats["thresh_sens_pp"]
        perim_area = pred.uncertainty_stats["perim_area_ratio"]
        risk_pp = float(
            np.sqrt(
                calib_band_pp**2
                + model_disagree_pp**2
                + max(0.0, (perim_area - 0.10) * 150.0) ** 2
            )
        )
        return StageAssessment(
            stage=f"single_{view}",
            views_used=(view,),
            prediction=pred,
            risk_pp=risk_pp,
            calibrated_risk_pp=None,
            calib_band_pp=calib_band_pp,
            model_disagree_pp=model_disagree_pp,
            thresh_sens_pp=thresh_sens_pp,
            epistemic_std_pp=0.0,
            det_disagree_pp=0.0,
            det_mask_disagree=0.0,
            dwell_shift_pp=0.0,
            perim_area_ratio=perim_area,
        )
