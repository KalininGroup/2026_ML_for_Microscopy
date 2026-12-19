"""Convert the public ORNL PbTiO3 relaxation grid into hysteresis loops for an external check.

Source: Vasudevan, R. (2021), https://doi.org/10.13139/ORNLNCCS/1782490. The calibration follows the
notebook published with the 2021 Smoky Mountains Data Challenge, without its constant amplitude factor.
h5py is needed here only and is not part of the pinned project environment.

    python scripts/prepare_ornl.py <file.h5> data/external/ornl-1782490/loops.npz
"""

from hashlib import file_digest
from pathlib import Path
import sys

import h5py
import numpy as np


SHAPE = (60, 60, 16)
PHASE_OFFSET = -1.80
SETTLED = 64  # The first half of the 128 off-field readings holds most of the relaxation.


def convert(source, target):
    with h5py.File(source, "r") as file:
        channel = file["Measurement_000/Channel_000"]
        _, bias, field = channel["Raw_Data-SHO_Fit_000/Spectroscopic_Values"][()]
        central = channel["Raw_Data"][:, 1::3]  # Middle one of the three excitation frequencies.
    response = np.abs(central) * np.cos(np.angle(central) - PHASE_OFFSET)
    written = bias[field == 1].reshape(SHAPE[2], -1)
    if not np.all(written == written[:, :1]) or not np.isfinite(response).all():
        raise ValueError("Unexpected bias program or invalid readings")
    settled = response[:, field == 0].reshape(*SHAPE, -1)[..., SETTLED:]
    with Path(source).open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    # The interleaved halves are two estimates of the same loop, so their difference is measured noise.
    np.savez_compressed(target, voltage=written[:, 0], loops=settled.mean(-1), half_a=settled[..., ::2].mean(-1),
                        half_b=settled[..., 1::2].mean(-1), source_sha256=digest)


if __name__ == "__main__":
    convert(*sys.argv[1:])
