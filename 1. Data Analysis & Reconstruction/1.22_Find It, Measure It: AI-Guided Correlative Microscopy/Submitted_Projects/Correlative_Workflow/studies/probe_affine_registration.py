"""Registration between channels: the choice between rigid and affine by blocks via
out-of-fit correlation, on the saved height ← AFM trace bridge, with retrace confirming. For brass and polymer:
1. the two out-of-fit scores from register_pair and the choice;
2. r in the σ 1.5 to 20 px band, by resampling onto the fixed grid, for rigid, affine of all blocks and the adopted.
   This is the probe recipe that measured, in the polymer, 0.681 for rigid and 0.604 for affine.
usage, from the project root: python -m studies.probe_affine_registration "<Datasets>"
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from find_it_measure_it.imaging import band_pass, pearson
from find_it_measure_it.ingestion import load
from find_it_measure_it.core import Scene, Transform
from find_it_measure_it.registration import SCALES, BLOCK_RADIUS, ROTATIONS_DEG, resample, register_pair
from find_it_measure_it.polymer_registration import SCALES as POLYMER_SCALES

# in brass, the stage scales; in polymer, those from the probe, because there the AFM comes out about 3% larger
SCALES_BY_SAMPLE = {"brass": SCALES, "polymer": POLYMER_SCALES}


def r_in_search_band(scene: Scene, t: Transform) -> float:
    """Pearson r between the fixed and the moving transformed by t onto the fixed grid, both in the band-pass
    σ 1.5 to 20 px, within the moving coverage eroded by 10 px and inside the fixed mask."""
    fixed = scene.channels[t.fixed]
    g = resample(scene.channels[t.moving], t, fixed)
    m = np.isfinite(g)
    return pearson(
        band_pass(g, m, 1.5, 20),
        band_pass(fixed.data, fixed.mask, 1.5, 20),
        ndi.binary_erosion(m, iterations=10) & fixed.mask,
    )


if __name__ == "__main__":
    for sample, scales in SCALES_BY_SAMPLE.items():
        scene = load(sample, Path(sys.argv[1]))
        t = register_pair(
            scene,
            "saved_height",
            "afm_trace",
            "height",
            scales,
            ROTATIONS_DEG,
            np.random.default_rng(0),
            confirming="afm_retrace",
        )
        d = t.diag
        r = {
            name: r_in_search_band(scene, replace(t, A=np.asarray(A)))
            for name, A in (("rigid", d["A_rigid"]), ("affine", d["A_affine"]), ("adotado", t.A))
        }
        print(f"{sample}: scales {scales}, rotations from {ROTATIONS_DEG[0]:g}° to {ROTATIONS_DEG[-1]:g}°")
        print(
            f"   out-of-fit scores (block band, average of the two parities): "
            f"rigid {d['r_outside']['rigid']:.4f}, affine {d['r_outside']['affine']:.4f} "
            f"-> adopted the {'affine' if d['affine_adopted'] else 'rigid'}"
        )
        print(
            f"   r in the σ 1.5 to 20 px band by resampling: rigid {r['rigid']:.3f}, affine {r['affine']:.3f}, "
            f"adotado {r['adotado']:.3f}"
        )
        print(f"   block agreement {d['block_agreement']:.3f} in {len(d['blocks'])} blocks; z {d['z']:.1f}")
        sigma = float(np.median([b["sigma_um"] for b in d["blocks"]]))
        reach = BLOCK_RADIUS * float(np.mean(scene.channels["saved_height"].px_um)) * d["working_k"]
        print(
            f"   median block deviation {sigma:.3f} µm (2σ {2 * sigma:.3f} µm) against the search reach of each "
            f"block, {BLOCK_RADIUS} working px: {reach:.3f} µm"
        )
