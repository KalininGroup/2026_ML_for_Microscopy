# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Working example using the starter's Otsu predictor (baseline). It is not a solution; it only exercises the bench."""
from reliable_sem.core import ThresholdModel


class Metodo:
    def fit(self, entrenamiento):
        self.modelo = ThresholdModel("otsu").fit(entrenamiento.regions, entrenamiento.image, entrenamiento.label)

    def decidir(self, replay):
        obs = replay.request("bse_low")
        p = self.modelo.predict(obs.image, obs.view)
        return {"fraction": p.fraction, "accept": True, "risk": p.features[0]}
