"""Fast replay scoring for parameter sweeps: PSNR on unscanned pixels with the organizer's formula
(10*log10(range^2 / MSE), range = max-min of the true frame).  Final numbers always come from the
organizer evaluator; this only avoids its SSIM / spectrum cost inside sweeps."""
from __future__ import annotations

import numpy as np

from . import data, replay as RP


def psnr_replay(frames, names, policy, reconstructor, fraction):
    out = []

    def score(t, rec, std, mask):
        X = frames[t]
        mse = float(((X - rec)[mask] ** 2).mean())
        rng = float(X.max() - X.min()) or 1.0
        return dict(PSNR=10 * np.log10(rng ** 2 / mse) if mse > 0 else np.inf)

    res = RP.replay(frames, names, policy, reconstructor, fraction, score)
    return np.array([r["PSNR"] for r in res])


def load_sequences(splits, segment=None):
    """{id: (frames, names)}; long sequences can be cut into segments of `segment` frames."""
    out = {}
    for s, recs in data.sequences(tuple(splits)).items():
        frames = [np.array(data.load(r["name"])) for r in recs]
        names = [r["name"] for r in recs]
        if segment and len(frames) > 1.5 * segment:
            for i in range(0, len(frames), segment):
                if len(frames) - i >= segment // 2:
                    out[f"{s}[{i}:{i + segment}]"] = (frames[i:i + segment], names[i:i + segment])
        else:
            out[s] = (frames, names)
    return out
