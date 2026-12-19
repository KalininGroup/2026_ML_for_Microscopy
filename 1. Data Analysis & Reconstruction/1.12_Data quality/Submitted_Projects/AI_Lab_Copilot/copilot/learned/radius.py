"""Track T: the official tip radius (max of cap and plateau radius) read from a dense tip map.

    conda run -n microhack python -m copilot.learned.radius        # self-check

`map_radius` compares the map with round caps and flat-topped (plateau) cones and returns the radius of the closest
one: mean |difference| over the top DEPTH_NM, averaged over the pixels where either tip reaches that high. The
curvature at the apex cannot do this: a fractured tip is flat on top and its official radius is the plateau's.

`radius_after_change` is for lines after a known or alarmed tip change. The network is not told that the tip
changed; where the window shows nothing it draws the nominal 2 nm tip. A map radius below UNINFORMED_NM is therefore
read as "no information" and replaced by FALLBACK_NM, the constant that track A uses after the split.
Numbers (simulation): results/track_t/t2_radius_rmse.json. Meant for blunting and fracture only; debris and double
tips are not described by one radius.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from copilot.contracts import TipParams, render_tip

DEPTH_NM = 15.0
UNINFORMED_NM = 4.0
FALLBACK_NM = 18.0
HALF_ANGLE_DEG = 15.0
SHARP_NM = 2.0          # cap radius of the plateau candidates (the nominal probe)


@lru_cache(maxsize=8)
def _candidates(pixel_nm: float, half: tuple[int, int]):
    """(effective radii, depths below the apex (n, rows, columns), clipped at DEPTH_NM)."""
    tips = [TipParams(float(r), HALF_ANGLE_DEG) for r in range(2, 61)]
    tips += [TipParams(SHARP_NM, HALF_ANGLE_DEG, float(a)) for a in range(3, 61)]
    depth = np.stack([-render_tip(t, pixel_nm, half) for t in tips]).astype(np.float32)
    return np.array([t.effective_radius_nm for t in tips]), np.minimum(depth, DEPTH_NM)


def map_radius(kernel: np.ndarray, pixel_nm: float) -> float:
    """Effective radius (nm) of a tip map (nm, <= 0, apex 0 at the centre, odd shape)."""
    half = (kernel.shape[0] // 2, kernel.shape[1] // 2)
    radii, cand = _candidates(float(pixel_nm), half)
    own = np.minimum(-np.asarray(kernel, np.float32), DEPTH_NM)
    count = ((own < DEPTH_NM) | (cand < DEPTH_NM)).sum((1, 2))
    return float(radii[(np.abs(own - cand).sum((1, 2)) / np.maximum(count, 1)).argmin()])


def radius_after_change(kernel: np.ndarray, pixel_nm: float) -> float:
    """`map_radius` for a line after a tip change, FALLBACK_NM where the map still looks like the nominal tip."""
    r = map_radius(kernel, pixel_nm)
    return FALLBACK_NM if r < UNINFORMED_NM else r


def _self_check() -> None:
    half = (40, 72)
    for px in (1.0, 5.0):
        for tip in (TipParams(2.0), TipParams(12.0), TipParams(30.0), TipParams(2.0, 15.0, 10.0),
                    TipParams(2.0, 15.0, 25.0)):
            got = map_radius(render_tip(tip, px, half), px)
            assert abs(got - tip.effective_radius_nm) <= 1.0, (px, tip, got)
    print("ok   caps and plateaus of 2 to 30 nm recovered within 1 nm at 1 and 5 nm/px")
    assert radius_after_change(render_tip(TipParams(2.0), 1.0, half), 1.0) == FALLBACK_NM
    assert radius_after_change(render_tip(TipParams(25.0), 1.0, half), 1.0) != FALLBACK_NM
    print("ok   nominal-looking map after a change -> fallback; blunt map keeps its own radius")
    print("all checks passed")


if __name__ == "__main__":
    _self_check()
