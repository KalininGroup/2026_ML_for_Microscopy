"""Candidato A: TrustSEM, versión original conservada tras dos ensayos internos.

Riesgo en unidades de fracción, heurístico y no calibrado. SE nunca aporta
al estimador de fracción; su desacuerdo solo puede impedir la aceptación.
"""

from reliable_sem.core import ThresholdModel, normalize, otsu


class Metodo:
    TOLERANCIA = 0.05
    DELTA = 0.05

    def fit(self, entrenamiento):
        # Ambos modelos eligen polaridades solo con las máscaras de entrenamiento.
        self.otsu_model = ThresholdModel("otsu").fit(
            entrenamiento.regions, entrenamiento.image, entrenamiento.label
        )
        self.fitted_model = ThresholdModel("fitted").fit(
            entrenamiento.regions, entrenamiento.image, entrenamiento.label
        )
        return self

    def _medir(self, image, view):
        a = normalize(image)
        threshold = otsu(a)
        _, bright = self.otsu_model.parameters[view]
        fitted_threshold, fitted_bright = self.fitted_model.parameters[view]
        fraction = float(((a > threshold) == bright).mean())
        fitted_fraction = float(((a > fitted_threshold) == fitted_bright).mean())
        # Máxima desviación desde la fracción nominal, no ancho entre extremos.
        sensitivity = max(
            abs(float(((a > threshold + delta) == bright).mean()) - fraction)
            for delta in (-self.DELTA, self.DELTA)
        )
        risk = max(abs(fraction - fitted_fraction), sensitivity)
        return fraction, float(risk)

    def decidir(self, replay):
        fraction, risk = self._medir(replay.request("bse_low").image, "bse_low")
        if risk <= self.TOLERANCIA:
            return {"fraction": fraction, "accept": True, "risk": risk}

        # SE es exclusivamente una señal de desacuerdo con la medición BSE final.
        se_image = replay.request("se_low").image
        se_fraction = self.otsu_model.predict(se_image, "se_low").fraction
        fraction, risk = self._medir(replay.request("bse_high").image, "bse_high")
        risk = float(max(risk, abs(fraction - se_fraction)))
        return {
            "fraction": fraction,
            "accept": bool(risk <= self.TOLERANCIA),
            "risk": risk,
        }
