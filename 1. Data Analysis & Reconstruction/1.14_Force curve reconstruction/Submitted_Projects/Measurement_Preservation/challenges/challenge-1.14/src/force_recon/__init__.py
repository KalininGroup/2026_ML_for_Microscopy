"""Force-curve reconstruction scientific engine for Challenge 1.14 (AFM WaveMode NMA).

Public API (also reused by the optional AFM TRIAD workbench):
    from force_recon import sampling, models, metrics, data, pipeline
    model = models.fit_pca(training_curves_nN, 16)
    mask = sampling.make_mask(S, k, "importance", model["basis"])
    pred = models.reconstruct("pca", test_curves_nN, mask, model, rank=16, ridge=1e-4)
"""
from . import data, metrics, models, pipeline, sampling

__version__ = "1.0.0"
__all__ = ["data", "metrics", "models", "pipeline", "sampling"]
