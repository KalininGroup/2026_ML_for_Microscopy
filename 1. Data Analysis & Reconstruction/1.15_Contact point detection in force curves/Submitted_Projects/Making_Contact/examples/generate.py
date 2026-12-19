# Author: William W. Hyatt II

"""Generate six synthetic retraction curves for the demo."""

from pathlib import Path

import numpy as np
import pandas as pd


def curve(seed):
    """Simulate a noisy retraction curve with one or two force minima."""
    rng = np.random.default_rng(308 + seed)
    t = np.arange(1, 307, dtype=float)
    location = rng.integers(85, 165)
    strength = rng.uniform(.4, 10)
    baseline = rng.uniform(.003, .046) * np.maximum(location - t, 0)**1.27
    width = rng.uniform(6, 40)
    second = 0 if seed % 3 == 0 else rng.uniform(.1, 1.2)
    y = baseline - strength * np.exp(-0.5 * ((t - location - 6) / width)**2)
    y -= second * strength * np.exp(-0.5 * ((t - location - 50) / 12)**2)
    return y + rng.normal(0, .008 + (seed % 4) * .024, len(t))


if __name__ == "__main__":
    samples = np.arange(1, 307)
    signals = np.stack([curve(seed) for seed in (0, 1, 4, 7, 20, 64)])
    data = pd.DataFrame(dict(curve_id=np.repeat(np.arange(1, 7), 306),
                             point_index=np.tile(samples, 6),
                             x_nm=np.tile(700 - 2 * samples, 6),
                             force_nN=signals.ravel()))
    data.to_csv(Path(__file__).with_name("retractions.csv"), index=False,
                lineterminator="\n", float_format="%.8f")
