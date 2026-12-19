"""Shared checks and synthetic inputs for the offline tests."""

import json
from dataclasses import replace

import numpy as np

from trustfill.adapters import checked_prediction
from trustfill.api import DATASETS, Input, Prediction, Reconstructor


def assert_masked_prediction(
    predict: Reconstructor,
    x: Input,
    *,
    hidden=1e30,
    repeat_seed=None,
    metadata_keys=None,
) -> Prediction:
    """Compare raw predictions before the runner can restore measured pixels."""
    image, mask = x.image.copy(), x.mask.copy()
    payload = np.where(mask, hidden, image)
    seed = x.seed if repeat_seed is None else repeat_seed
    altered = replace(x, image=payload.copy(), seed=seed)

    p = predict(x)
    repeat = predict(altered)
    np.testing.assert_array_equal(x.image, image)
    np.testing.assert_array_equal(x.mask, mask)
    np.testing.assert_array_equal(altered.image, payload)
    np.testing.assert_array_equal(p.mean[~mask], image[~mask])
    np.testing.assert_array_equal(p.mean, repeat.mean)
    if metadata_keys is None:
        np.testing.assert_equal(p.metadata, repeat.metadata)
    else:  # Timed solvers only promise deterministic decisions, not timings.
        for key in metadata_keys:
            np.testing.assert_equal(p.metadata[key], repeat.metadata[key])
    json.dumps(p.metadata, allow_nan=False)
    assert np.isfinite(checked_prediction(x, p).mean).all()
    return p


def write_cutoff_source(source, *, noise_seed=None):
    """Five images per channel, with the last three scan lines missing."""
    source.mkdir()
    rng = np.random.default_rng(noise_seed) if noise_seed is not None else None
    for channel in DATASETS:
        meta, arrays = [], {}
        for i in range(5):
            name = f"{channel}_{i:04d}"
            if rng is None:
                truth = np.arange(400, dtype=np.float32).reshape(20, 20) + i
            else:
                truth = rng.normal(size=(24, 25)).astype(np.float32)
            truth[-3:] = np.nan
            arrays[name + "__masked"] = truth
            arrays[name + "__mask"] = np.isnan(truth)
            meta.append({"id": name, "mask_kind": "cutoff"})
        np.savez(source / f"{channel}.npz", **arrays)
        (source / f"{channel}_manifest.json").write_text(json.dumps(meta))
