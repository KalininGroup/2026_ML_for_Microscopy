"""Synthetic checks of hack.features.errormaps_3d: each check fires where it should and not elsewhere."""

import numpy as np
import pandas as pd
import pytest

from hack.features import errormaps_3d as E
from hack.features.cryoet_objects import object_table
from hack.features.cryoet_wall import normalise
from hack.features.structure import fragment_map

SHAPE = (12, 96, 96)
CY, CX, R = 48.0, 48.0, 12.0


def _ring(cy=CY, cx=CX, r=R, half=1.5, slices=range(2, 10)) -> np.ndarray:
    yy, xx = np.mgrid[:SHAPE[1], :SHAPE[2]]
    plane = np.abs(np.hypot(yy - cy, xx - cx) - r) <= half
    out = np.zeros(SHAPE, bool)
    out[list(slices)] = plane
    return out


@pytest.fixture(scope="module")
def cryo():
    rng = np.random.default_rng(0)
    image = 1.0 + 0.05 * rng.standard_normal(SHAPE).astype(np.float32)
    image[_ring()] -= 0.5  # a dark wall
    z = normalise(image)
    lab, _, slices = object_table(_ring())
    levels = E.own_levels(z, lab, slices[slices["fits"]])
    cands = pd.DataFrame({"z": [6], "y": [int(CY)], "x": [int(CX)], "radius": [R], "strength": [2.0]})
    return z, levels, cands


def test_label_on_the_wall_is_clean(cryo):
    z, levels, cands = cryo
    assert levels is not None
    flags = E.cryoet_maps(z, _ring(), cands, levels)
    for check in ["precision", "completeness", "oversized", "fit_fail", "missed_ring", "fragment"]:
        assert not flags[check].any(), check


def test_label_off_the_wall_fails_precision(cryo):
    z, levels, cands = cryo
    flags = E.cryoet_maps(z, _ring(cx=CX + 5), cands, levels)
    assert flags["precision"][_ring(cx=CX + 5)].mean() > 0.9


def test_missing_arc_fails_completeness(cryo):
    z, levels, cands = cryo
    yy, xx = np.mgrid[:SHAPE[1], :SHAPE[2]]
    arc = (np.arctan2(yy - CY, xx - CX) >= 0) & (np.arctan2(yy - CY, xx - CX) < np.pi / 2)
    label = _ring() & ~arc[None]
    flags = E.cryoet_maps(z, label, cands, levels)
    hit = flags["completeness"]
    assert hit.any()
    assert not (hit & label).any()  # only unlabelled voxels are flagged
    assert (hit & _ring() & arc[None]).sum() > 0.5 * (_ring() & arc[None]).sum()
    assert not flags["missed_ring"].any()  # the ring still has a label on 3/4 of it


def test_unlabelled_strong_ring_is_missed(cryo):
    z, levels, cands = cryo
    label = _ring(cy=20, cx=20, r=10)  # another object, far from the dark ring
    flags = E.cryoet_maps(z, label, cands, levels)
    assert flags["missed_ring"][6, int(CY), int(CX + R)]
    assert not flags["missed_ring"][6, int(CY), int(CX)]  # the centre of the ring is not part of it


def test_fragments_and_small_holes():
    mask = np.zeros((30, 60, 60), bool)
    mask[2:5, 2:5, 2:5] = True  # a fragment of 27 voxels
    mask[10:19, 5:14, 5:14] = True  # a block with a one-voxel hole
    mask[14, 9, 9] = False
    mask[5:25, 30:50, 30:50] = True  # a box with a large cavity (14^3 = 2744 voxels)
    mask[8:22, 33:47, 33:47] = False
    flagged = fragment_map(mask, 500, max_hole=500) > 0
    assert flagged[3, 3, 3] and flagged[14, 9, 9]
    assert not flagged[15, 40, 40]  # the large cavity
    assert not flagged[12, 7, 7] and not flagged[6, 40, 40]  # the blocks themselves are objects
    assert (fragment_map(mask, 500) > 0)[15, 40, 40]  # without max_hole every hole counts, as before


def test_placenta_weak_edge():
    rng = np.random.default_rng(1)
    image = np.zeros((6, 64, 96), np.float32)
    image[:, :, 48:] = 1.0
    image += 0.02 * rng.standard_normal(image.shape).astype(np.float32)
    prep = E.prepare("placenta", image)
    on_step = np.zeros(image.shape, bool)
    on_step[:, :, :48] = True
    off_step = np.zeros(image.shape, bool)
    off_step[:, :, :40] = True
    good = E.maps("placenta", prep, on_step)
    bad = E.maps("placenta", prep, off_step)
    assert not good["weak_edge"].any()
    assert bad["weak_edge"][E.boundary(off_step)].all()
    assert E.count(bad).max() == 1 and not bad["fragment"].any()
