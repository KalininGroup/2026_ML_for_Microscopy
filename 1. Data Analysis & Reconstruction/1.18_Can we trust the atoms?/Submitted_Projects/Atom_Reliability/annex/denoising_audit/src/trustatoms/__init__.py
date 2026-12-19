"""Trustworthy atoms — experimentos de desruido y auditoria (reto 1.18).

Modulos extraidos de ``notebooks/01_denoising_y_auditoria.ipynb``:

- :mod:`trustatoms.dataset`  — escalera de ruido (parejas ruido <-> noise-00)
- :mod:`trustatoms.models`   — DenoiseResUNet y AtomNAFNet
- :mod:`trustatoms.train`    — bucle de entrenamiento (Charbonnier + gradiente)
- :mod:`trustatoms.audit`    — trust score, detecciones fantasma, cobertura
- :mod:`trustatoms.evaluate` — inferencia y comparacion (requiere ``atoms_challenge``)

Todos los submodulos se importan bajo demanda para que ``import trustatoms``
no arrastre torch/sklearn/atoms_challenge.
"""

__all__ = ["dataset", "models", "train", "audit", "evaluate"]


def __getattr__(name):
    if name in __all__:
        import importlib

        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
