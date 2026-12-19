"""Damage-type classifier (classes 1-4) applied to the scan fingerprint.

A multinomial logistic regression trained offline with scikit-learn on
fingerprint v3 (team.fingerprint.V3_NAMES) and exported to plain numbers in
classifier_params.json by tools/export_logreg.py. Here it is applied with
NumPy only, exactly as scikit-learn does it:
  z = (x - mean) / scale            (StandardScaler)
  s = z @ coef.T + intercept        (one score per class 1..4)
  p = softmax(s)                    (LogisticRegression.predict_proba, >2 classes)

The JSON also carries alarm_tau: the threshold the scorer computes for the
current alarm, so the detector can tell when it has fired.

NumPy only, deterministic. No scikit-learn or SciPy needed at run time.
"""

import json
from pathlib import Path

import numpy as np

from team.fingerprint import V3_NAMES

PARAMS_FILE = Path(__file__).with_name("classifier_params.json")


class Classifier:
    """Logistic-regression classifier built from the exported params dict."""

    def __init__(self, params):
        names = list(params["names"])
        if names != list(V3_NAMES):
            raise ValueError(
                "classifier_params.json was trained on a different fingerprint: its 'names' "
                f"({len(names)} entries) do not match team.fingerprint.V3_NAMES "
                f"({len(V3_NAMES)} entries). Re-run tools/export_logreg.py.")
        self.version = params.get("version", "")
        self.names = names
        self.classes = np.asarray(params["classes"], dtype=int)
        self.mean = np.asarray(params["mean"], dtype=np.float64)
        self.scale = np.asarray(params["scale"], dtype=np.float64)
        self.coef = np.asarray(params["coef"], dtype=np.float64)
        self.intercept = np.asarray(params["intercept"], dtype=np.float64)
        self.alarm_tau = float(params["alarm_tau"])
        k, n = len(self.classes), len(names)
        if self.coef.shape != (k, n) or self.intercept.shape != (k,) \
                or self.mean.shape != (n,) or self.scale.shape != (n,):
            raise ValueError("classifier_params.json: array shapes do not match names/classes")

    def predict_proba(self, fp):
        """Probabilities over self.classes (1..4). 1-D input -> (4,), 2-D (rows, 28) -> (rows, 4)."""
        x = np.asarray(fp, dtype=np.float64)
        one = x.ndim == 1
        X = np.atleast_2d(x)
        z = (X - self.mean) / self.scale
        s = z @ self.coef.T + self.intercept
        s = s - s.max(axis=1, keepdims=True)      # stable softmax
        e = np.exp(s)
        p = e / e.sum(axis=1, keepdims=True)
        return p[0] if one else p


def load_classifier(path=None):
    """Classifier from the params JSON (default PARAMS_FILE), or None if the file is missing."""
    path = Path(path) if path is not None else PARAMS_FILE
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return Classifier(json.load(f))
