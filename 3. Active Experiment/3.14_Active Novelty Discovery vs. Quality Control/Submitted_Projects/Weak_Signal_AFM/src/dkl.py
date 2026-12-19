"""Deep kernel learning (gpax viDKL) with the same fit/predict interface as sampling.GPModel.

gpax 0.1.9 does not import with numpyro 0.20.1 or newer, so load_gpax() applies two fixes:
1. gpax needs haiku_module and random_haiku_module, which newer numpyro removed.
   They are loaded from numpyro 0.20.0 and put back.
2. numpyro 0.22 checks the GP kernel matrix by default and rejects gpax's float32 one. The check is turned off.
"""
import hashlib
import importlib.util
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

COMPAT_URL = "https://raw.githubusercontent.com/pyro-ppl/numpyro/0.20.0/numpyro/contrib/module.py"
COMPAT_SHA256 = "a861091ac35166993c675cd8aea7356b74e7c01c9c8f502b706e6245ef05cb0c"


def load_gpax():
    import numpyro
    import numpyro.contrib.module as current

    if not hasattr(current, "random_haiku_module"):
        source = urllib.request.urlopen(COMPAT_URL, timeout=60).read()
        if hashlib.sha256(source).hexdigest() != COMPAT_SHA256:
            raise RuntimeError("the numpyro 0.20.0 helper file is not the expected one; not loading it")
        path = Path(tempfile.mkdtemp()) / "numpyro_haiku_compat.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location("numpyro_haiku_compat", path)
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        current.haiku_module, current.random_haiku_module = old.haiku_module, old.random_haiku_module
    numpyro.enable_validation(False)
    import gpax

    return gpax


class DKLModel:
    """Neural network + Gaussian process. Slower than GPModel: it trains again after every new point."""

    def __init__(self, steps=100, learning_rate=0.05, latent_dim=2, seed=0):
        self._gpax = load_gpax()
        self.steps, self.learning_rate, self.latent_dim = steps, learning_rate, latent_dim
        self._fit_key, self._predict_key = self._gpax.utils.get_keys(seed)

    def fit(self, x, y):
        self._mean, self._std = float(np.mean(y)), float(np.std(y)) or 1.0
        self._model = self._gpax.viDKL(x.shape[1], self.latent_dim)
        self._model.fit(
            self._fit_key, np.asarray(x, dtype="float32"), np.asarray((y - self._mean) / self._std, dtype="float32"),
            num_steps=self.steps, step_size=self.learning_rate, progress_bar=False, print_summary=False,
        )

    def predict(self, x):
        mean, variance = self._model.predict(self._predict_key, np.asarray(x, dtype="float32"))
        mean, variance = np.asarray(mean, dtype=float).ravel(), np.asarray(variance, dtype=float).ravel()
        return mean * self._std + self._mean, np.sqrt(np.clip(variance, 0, None)) * self._std
