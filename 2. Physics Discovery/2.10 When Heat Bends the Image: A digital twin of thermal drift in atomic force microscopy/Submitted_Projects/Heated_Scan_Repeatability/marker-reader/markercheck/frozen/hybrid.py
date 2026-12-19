"""Numerical excerpts from Study 12B hybrid.py. See sources.json."""

import numpy as np

def _prior(original):
    """A single prior over bend and marker histories, shared by all arms."""
    if original.shape != (100, 5):
        raise ValueError("Expected the learned 100-curve by 5-creep bank")
    # 20 sign, pole and magnitude combinations for each of five timing bins.
    diffuse = np.array([.35, .115, .07, .115, .35])
    p = .50 * np.exp(original) + .30 * np.repeat(diffuse / 20., 20)[:, None] * diffuse
    p[40:60, 2] += .20 / 20.
    return np.log(p)
