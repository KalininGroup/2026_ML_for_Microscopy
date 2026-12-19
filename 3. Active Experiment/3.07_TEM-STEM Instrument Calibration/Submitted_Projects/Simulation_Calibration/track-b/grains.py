"""Average intensities over independent sets of in-plane orientations."""

import json
import subprocess
import numpy as np
from study import angular, polar


def measure(frames, reference, radius):
    if frames.shape != (257, 256, 256) or not np.array_equal(frames[0], reference):
        raise ValueError("The unmodified simulation must reproduce the kit image")
    if not np.isfinite(frames).all() or frames.min() < 0:
        raise ValueError("Invalid intensity")
    batches = frames[1:].reshape(8, 32, 256, 256)
    return {
        str(n): [
            float(angular(polar(a), radius))
            for a in batches[:, :n].mean(axis=1, dtype=float)
        ]
        for n in (1, 4, 16, 32)
    }


def run_grains(folder, reference, radius):
    buf = subprocess.check_output(
        ["node", "grains.mjs", str(folder / "gold.profile.json"), "256"]
    )
    values = measure(
        np.frombuffer(buf, np.float32).reshape(-1, 256, 256), reference, radius
    )
    (folder / "grains.json").write_text(json.dumps(values, indent=2, allow_nan=False))
    return values
