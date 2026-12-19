"""Mean of the folded probability histogram, for a given pixel coverage."""
import numpy as np


def folded_mean(prob, coverage):
    """Smallest possible mean of the folded probabilities at a given coverage.

    Probabilities are folded around 0.5, so 0.1 and 0.9 both become 0.1:
    0 = the model is certain, 0.5 = it cannot decide. The `coverage` percent of
    pixels with the lowest folded values are averaged, which minimizes the mean.

    Parameters
    ----------
    prob : array_like
        Probability mask, values in [0, 1].
    coverage : float
        Percentage of pixels to consider, in (0, 100].

    Returns
    -------
    float
        Between 0 and 0.5; smaller is better.
    """
    prob = np.asarray(prob, dtype=np.float64).ravel()
    if not 0 < coverage <= 100:
        raise ValueError(f"coverage must be a percentage in (0, 100], got {coverage}.")
    if prob.size == 0 or not np.isfinite(prob).all() or prob.min() < 0 or prob.max() > 1:
        raise ValueError("prob must contain only values between 0 and 1.")

    folded = np.minimum(prob, 1 - prob)
    k = max(1, round(coverage / 100 * folded.size))
    return float(np.partition(folded, k - 1)[:k].mean())
