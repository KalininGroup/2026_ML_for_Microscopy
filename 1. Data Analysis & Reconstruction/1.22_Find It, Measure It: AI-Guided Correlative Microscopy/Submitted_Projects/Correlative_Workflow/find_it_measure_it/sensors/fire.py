"""FIRE: relative stiffness, without calibration."""

import numpy as np

from find_it_measure_it.core import Channel

STIFFNESS_FLOOR = 1.0  # stiffness without calibration can come out zero or negative, and then there is no log


def log_stiffness(channel: Channel) -> np.ndarray:
    """log(max(stiffness, 1)); NaN outside the mask."""
    return np.where(channel.mask, np.log(np.maximum(channel.data, STIFFNESS_FLOOR)), np.nan)
