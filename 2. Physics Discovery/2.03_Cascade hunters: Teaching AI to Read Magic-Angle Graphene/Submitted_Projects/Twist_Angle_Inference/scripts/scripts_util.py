"""Helpers shared between the diagnostic scripts."""
import numpy as np


def debias_bias_axis(didv, bias, nu, axes):
    """Undo V -> V - dE0 - gamma_tip*nu by resampling each column onto the corrected energy."""
    out = np.empty_like(didv)
    for j, n in enumerate(nu):
        out[:, j] = np.interp(bias + axes.de0 + axes.gamma_tip * n, bias, didv[:, j])
    return out
