"""Checks of hack.common.damage on synthetic cryo-ET masks. Run: uv run --with pytest pytest tests/test_damage.py"""

import numpy as np
from scipy import ndimage as ndi

from hack.common.damage import EXAM_KINDS, KINDS, damage

SHAPE = (20, 96, 192)
FULL = np.ones((3, 3, 3), bool)


def ring(mask, cy, cx, r, z, thick=3):
    yy, xx = np.ogrid[:SHAPE[1], :SHAPE[2]]
    d = np.abs(np.hypot(yy - cy, xx - cx) - r) <= thick / 2
    mask[z] |= d
    return mask


def components(mask):
    return ndi.label(mask, FULL)[1]


def test_merge_joins_two_vesicles_not_a_speck():
    mask = ring(ring(np.zeros(SHAPE, bool), 48, 40, 12, slice(4, 12)), 48, 80, 12, slice(6, 14))
    mask[9, 48, 150] = True  # a speck, nearer to nothing but present
    mask[9, 20, 20:23] = True  # and a tiny fragment
    out = damage(mask, "merge_vesicles", 1, np.random.default_rng(0))
    lab, n = ndi.label(out, FULL)
    assert n == components(mask) - 1  # the two rings became one object
    assert lab[9, 48, 28] == lab[9, 48, 92] and lab[9, 48, 28] != lab[9, 48, 150]
    assert (out & ~mask)[:, :, 140:].sum() == 0 and (out & ~mask)[:, :30, :30].sum() == 0


def test_merge_needs_a_shared_slice():
    mask = ring(ring(np.zeros(SHAPE, bool), 48, 40, 12, slice(0, 8)), 48, 80, 12, slice(10, 18))
    out = damage(mask, "merge_vesicles", 4, np.random.default_rng(0))
    assert (out == mask).all()


def test_merge_each_vesicle_once():
    mask = np.zeros(SHAPE, bool)
    for cx in (25, 60, 95, 130, 165):
        ring(mask, 48, cx, 12, slice(5, 13))
    out = damage(mask, "merge_vesicles", 4, np.random.default_rng(1))
    assert components(out) == 3  # 5 vesicles, at most 2 disjoint pairs: 2 merged objects + 1 left alone


# ---------- exam damages (T031) ----------

def two_rings():
    return ring(ring(np.zeros(SHAPE, bool), 48, 40, 12, slice(4, 12)), 48, 120, 12, slice(6, 14))


def fibsem_label():
    lab = np.full((120, 160), 2, np.uint8)  # lamella
    lab[:20] = 0  # background
    lab[20:30] = 1  # GIS
    lab[60:70, 40:120] = 4  # a vacuum window
    lab[90:93, 20:140] = 3  # a crack
    return lab


def test_exam_names_never_in_training():
    for ds, exam in EXAM_KINDS.items():
        train = set().union(*(set(k) for k in KINDS[ds].values()))
        assert not set(exam) & train, ds


def test_every_exam_kind_changes_the_label():
    rng = np.random.default_rng(0)
    for ds, exam in EXAM_KINDS.items():
        label = fibsem_label() if ds == "fibsem" else two_rings()
        for kind, levels in exam.items():
            for level in levels:
                out = damage(label, kind, level, rng, pixel_nm=10.0 if ds == "fibsem" else None)
                assert out.shape == label.shape and out.dtype == label.dtype
                assert not np.array_equal(out, label), (ds, kind, level)


def test_jitter_keeps_the_voxel_count_and_stays_near_the_boundary():
    mask = two_rings()
    out = damage(mask, "boundary_jitter", 2, np.random.default_rng(0))
    assert out.sum() == mask.sum()
    assert (out ^ mask).sum() > 0.05 * mask.sum()
    far = ndi.distance_transform_edt(~mask) > 4 * 2 + 3
    assert not (out & far).any()


def test_class_dropped_empties_one_box_only():
    mask = two_rings()
    out = damage(mask, "class_dropped", 0.1, np.random.default_rng(3))
    assert not (out & ~mask).any()
    gone = mask & ~out
    assert gone.any()
    zz, yy, xx = np.nonzero(gone)
    assert not out[:, yy.min():yy.max() + 1, xx.min():xx.max() + 1].any()


def test_filled_ring_adds_only_inside_vesicles():
    mask = two_rings()
    out = damage(mask, "filled_ring", 1.0, np.random.default_rng(0))
    added = out & ~mask
    assert not (mask & ~out).any() and added.any()
    assert added[8, 48, 40] and added[8, 48, 120]  # both centres filled
    assert not added[:, :, 70:90].any()  # nothing between the vesicles


def test_fibsem_class_drops_remove_the_class():
    lab = fibsem_label()
    gis = damage(lab, "class_dropped_gis", 1.0, np.random.default_rng(0), pixel_nm=10.0)
    vac = damage(lab, "class_dropped_vacuum", 1.0, np.random.default_rng(0), pixel_nm=10.0)
    assert not (gis == 1).any() and (gis[lab == 1] == 2).all() and (gis[lab != 1] == lab[lab != 1]).all()
    assert not (vac == 4).any() and (vac[lab == 4] == 0).all() and (vac[lab != 4] == lab[lab != 4]).all()
