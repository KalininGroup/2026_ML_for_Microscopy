"""Find the point of contact on an AFM retraction curve."""

__author__ = "William W. Hyatt II"
__version__ = "1.2.2"


def predictor(*, method="xgb", device="cpu", models=None, review_policy="standard"):
    """Load the models once so they can be used for multiple sets of curves."""
    from .inference import MODELS, predictor as load
    return load(MODELS if models is None else models, device=device, method=method,
                review_policy=review_policy)
