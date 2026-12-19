# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
"""Candidate TEMPLATE for the test bench benchmark/harness.py.

Copy this file to borradores/<tu_nombre>/candidato_<tu_nombre>.py and change only what you need.
This example works as is: it predicts the training mean fraction and accepts everything.

RULES (the harness enforces them wherever it can):
  * fit() may only read images and labels from `entrenamiento` (other regions raise PermissionError).
  * decidir() only receives a Replay: request views with replay.request("bse_low" | "bse_high" | "se_low" | "se_high").
    Each requested view costs (dwell × pixels) and is logged; there are no labels and no specimen name.
  * Return dict(fraction=float in [0,1], accept=bool, risk=optional float).
  * It is forbidden to use any file on disk other than those the harness gives you, and to tune anything on the held-out specimen.
"""
import numpy as np


class Metodo:
    def fit(self, entrenamiento):
        # entrenamiento.regions: list of dicts with 'roi', 'specimen', 'views', 'crop_yxhw'
        # entrenamiento.image(roi, vista) -> np.ndarray uint8 1024x1024
        # entrenamiento.label(roi)        -> np.ndarray bool 1024x1024
        # entrenamiento.pliegues_internos() -> (specimen, inner training set, inner validation set)
        self.media = float(np.mean([entrenamiento.label(r["roi"]).mean() for r in entrenamiento.regions]))

    def decidir(self, replay):
        # replay.available -> {'bse_low': dwell_s, ...}; replay.cost -> accumulated cost
        # obs = replay.request("bse_low"); obs.image -> np.ndarray uint8
        return {"fraction": self.media, "accept": True, "risk": 0.0}
