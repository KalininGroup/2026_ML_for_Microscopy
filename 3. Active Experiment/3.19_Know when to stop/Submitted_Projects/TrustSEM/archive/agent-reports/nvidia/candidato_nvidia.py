"""Candidato D: modelo de riesgo supervisado (Nemotron).
Ridge regression en features (stability, noise, contrast) con LOO cross-fit.
Cross-fit entre especímenes cuando hay >=2; LOO dentro del espécimen si solo 1.
Secuencia: bse_low -> (si riesgo alto) se_low solo como señal -> bse_high (siempre accept).
"""
import numpy as np
from reliable_sem.core import ThresholdModel, normalize, otsu
from sklearn.linear_model import Ridge


class Metodo:
    def fit(self, entrenamiento):
        specimens = sorted({r["specimen"] for r in entrenamiento.regions})
        self.final_model = ThresholdModel("otsu").fit(entrenamiento.regions, entrenamiento.image, entrenamiento.label)

        if len(specimens) >= 2:
            self._fit_cross_specimen(entrenamiento, specimens)
        else:
            self._fit_loo_single_specimen(entrenamiento)

    def _fit_cross_specimen(self, entrenamiento, specimens):
        all_features = []
        all_errors = []

        for held_out in specimens:
            train_regions = [r for r in entrenamiento.regions if r["specimen"] != held_out]
            val_regions = [r for r in entrenamiento.regions if r["specimen"] == held_out]
            if not train_regions:
                continue

            model = ThresholdModel("otsu").fit(train_regions, entrenamiento.image, entrenamiento.label)

            for r in val_regions:
                img = entrenamiento.image(r["roi"], "bse_low")
                pred = model.predict(img, "bse_low")
                truth = float(entrenamiento.label(r["roi"]).mean())
                error = abs(pred.fraction - truth)

                feat = self._compute_features_simple(img, pred)
                all_features.append(feat)
                all_errors.append(error)

        if not all_features:
            self._init_fallback()
            return

        self._fit_ridge_and_tau(np.asarray(all_features), np.asarray(all_errors))

    def _fit_loo_single_specimen(self, entrenamiento):
        regions = entrenamiento.regions
        n = len(regions)
        if n < 3:
            self._init_fallback()
            return

        all_features = []
        all_errors = []

        for i in range(n):
            train_regions = [regions[j] for j in range(n) if j != i]
            val_region = regions[i]

            model = ThresholdModel("otsu").fit(train_regions, entrenamiento.image, entrenamiento.label)

            img = entrenamiento.image(val_region["roi"], "bse_low")
            pred = model.predict(img, "bse_low")
            truth = float(entrenamiento.label(val_region["roi"]).mean())
            error = abs(pred.fraction - truth)

            feat = self._compute_features_simple(img, pred)
            all_features.append(feat)
            all_errors.append(error)

        self._fit_ridge_and_tau(np.asarray(all_features), np.asarray(all_errors))

    def _fit_ridge_and_tau(self, X, y):
        self.center = X.mean(0)
        self.scale = np.maximum(X.std(0), 1e-5)
        X_norm = (X - self.center) / self.scale
        X_design = np.column_stack([np.ones(len(X)), X_norm])

        ridge = Ridge(alpha=10.0, fit_intercept=False, solver="cholesky")
        ridge.fit(X_design, y)
        self.coef = ridge.coef_

        tau_candidates = np.linspace(0.05, 0.20, 16)
        best_tau = 0.12
        best_score = float("inf")
        for tau in tau_candidates:
            accept = (X_design @ self.coef) <= tau
            if accept.sum() == 0:
                continue
            mae = np.mean(np.abs(y[accept]))
            coverage = accept.mean()
            score = mae + 0.3 * (1 - coverage)
            if score < best_score:
                best_score = score
                best_tau = tau
        self.tau = best_tau
        self._has_ridge = True

    def _init_fallback(self):
        self.center = np.zeros(3)
        self.scale = np.ones(3)
        self.coef = np.array([0.15, 1.0, 1.2, -0.5])
        self.tau = 0.10
        self._has_ridge = False

    def _compute_features_simple(self, img, pred):
        stability = pred.features[0]
        noise = pred.features[1]
        contrast = pred.features[2]
        return np.array([stability, noise, contrast])

    def _compute_features(self, img, pred, view):
        return self._compute_features_simple(img, pred)

    def _predict_error(self, features):
        x = np.r_[1, (np.asarray(features) - self.center) / self.scale]
        return max(0.0, float(x @ self.coef))

    def _should_accept_early(self, features):
        return self._predict_error(features) <= self.tau

    def decidir(self, replay):
        obs = replay.request("bse_low")
        pred = self.final_model.predict(obs.image, "bse_low")
        features = self._compute_features(obs.image, pred, "bse_low")

        if self._should_accept_early(features):
            return {"fraction": pred.fraction, "accept": True, "risk": self._predict_error(features)}

        # se_low solo como señal de desacuerdo
        obs_se = replay.request("se_low")
        pred_se = self.final_model.predict(obs_se.image, "se_low")
        features_se = self._compute_features(obs_se.image, pred_se, "se_low")

        # Si se_low también indica riesgo alto, ir a bse_high
        # En cualquier caso, bse_high es el estimador final
        obs_high = replay.request("bse_high")
        pred_high = self.final_model.predict(obs_high.image, "bse_high")
        features_high = self._compute_features(obs_high.image, pred_high, "bse_high")

        return {"fraction": pred_high.fraction, "accept": True, "risk": self._predict_error(features_high)}
