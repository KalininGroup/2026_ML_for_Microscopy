"""Experimental dose ladder (POST-FREEZE stress test; evaluation only, nothing is tuned on it).

Real experimental images at reduced electron dose are emulated by binomial thinning of the
estimated counts: N = I / g (g = Poisson gain estimated from the image itself, label-free),
N' ~ Binomial(round(N), f), I' = N' * g / f (same mean intensity). This keeps the real
structure, support, scan distortions and references, but creates genuinely hard images, so
image-level confidence and the trust flags can be tested on real structure. Caveat: if the
experimental images were pre-filtered, the estimated gain (and hence the absolute dose) is
approximate; the ladder is ordinal.
"""

import numpy as np
from atoms_challenge.data import save_dataset

from trustatoms.data import PREPARED, load_split
from trustatoms.denoisers import estimate_gain

FRACTIONS = [1.0, 0.3, 0.1, 0.03, 0.01, 0.003]


def main():
    rng = np.random.default_rng(2026)
    samples = []
    for r, im, xy in load_split("experimental", "test"):
        g, c = estimate_gain(im)
        lo = np.percentile(im, 0.1)
        n = np.maximum(np.round((im - min(lo, 0)) / max(g, 1e-9)), 0).astype(np.int64)
        for f in FRACTIONS:
            thinned = rng.binomial(n, f) if f < 1 else n
            img = thinned * g / f + min(lo, 0)
            samples.append(dict(image_id=f"{r['image_id']}-dose{f:g}".replace(".", "p"), image=img, xy=xy,
                                group_id=r["image_id"], split="test", domain="experimental-dose-thinned",
                                noise_level=f"dose-{f:g}", pixel_size_nm="", source=r["source"]))
    save_dataset(samples, PREPARED / "experimental-dose", {
        "dataset": "ParticleLocSeg experimental, binomially thinned dose ladder (derived)",
        "fractions": FRACTIONS, "seed": 2026, "note": "post-freeze stress test; see scripts/make_dose_ladder.py"})
    print("wrote", len(samples), "images")


if __name__ == "__main__":
    main()
