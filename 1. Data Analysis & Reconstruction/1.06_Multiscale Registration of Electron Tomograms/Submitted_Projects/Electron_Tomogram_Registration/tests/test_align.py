"""Alignment must recover a known transform on synthetic data (run: pytest tests/)."""

import numpy as np
import pytest

from hackathon_alignment.align import align_volumes, corner_distance, coarse_search_2d, rotation_zyx
from hackathon_alignment.synthetic import make_synthetic_pair


def test_rotation_is_orthonormal():
    R = rotation_zyx(37, 4, -3)
    assert np.allclose(R @ R.T, np.eye(3))
    assert np.isclose(np.linalg.det(R), 1)


def test_coarse_search_finds_rotated_patch():
    rng = np.random.default_rng(1)
    from scipy.ndimage import affine_transform, gaussian_filter

    from hackathon_alignment.align import rot2d

    img = gaussian_filter(rng.standard_normal((200, 220)), 2)
    R, center = rot2d(50), np.array([90.0, 120.0])
    c = np.array([31.5, 31.5])
    patch = affine_transform(img, R, offset=center - R @ c, output_shape=(64, 64), order=1)
    out = coarse_search_2d(img, patch, np.arange(0, 360, 2))
    assert abs(out["angle"] - 50) <= 2
    assert np.linalg.norm(out["center_yx"] - center) <= 1.5


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(seed=0),
        dict(seed=3, angle_deg=211.0, tilt_deg=(-2.0, 2.5), center_low=(20.0, 90.0, 75.0)),
    ],
)
def test_align_recovers_known_transform(kwargs):
    low, high, M_true = make_synthetic_pair(**kwargs)
    res = align_volumes(low, high, 0.275, n_restarts=3, verbose=False)
    err = corner_distance(res.matrix, M_true, high.shape)
    assert err < 1.0, f"corner error {err:.2f} low voxels"
    assert res.ncc > 0.5
    assert res.stability_max_vox < 1.0


def test_matrix_works_with_organiser_scoring():
    """Our matrix must score better than a shifted one in the starter-code metric."""
    from hackathon_alignment.compare import check_correlations_3d

    low, high, _ = make_synthetic_pair(seed=0)
    res = align_volumes(low, high, 0.275, n_restarts=0, verbose=False)
    good, _ = check_correlations_3d(low.copy(), (high.copy(), res.matrix))
    shifted = res.matrix.copy()
    shifted[:3, 3] += (0, 5, 5)
    bad, _ = check_correlations_3d(low.copy(), (high.copy(), shifted))
    assert good > bad


def test_constrained_alignment_recovers_known_transform():
    """With a rough prior on rotation/scale, the position search must find the truth."""
    from hackathon_alignment.align import align_volumes_constrained

    low, high, M_true = make_synthetic_pair(seed=5, scale=0.275 * 1.03, angle_deg=1.0,
                                            tilt_deg=(0.5, -0.5), center_low=(22.0, 95.0, 60.0))
    prior = {"angle": 2.0, "tilt_y": 0.0, "tilt_x": 0.0, "rel_scale": 1.025}
    res = align_volumes_constrained(low, high, 0.275, prior, n_restarts=2, verbose=False)
    err = corner_distance(res.matrix, M_true, high.shape)
    assert err < 1.0, f"corner error {err:.2f} low voxels"
    assert abs(res.relative_scale - 1.03) < 0.01
    assert res.extra["candidate_margin"] > 0.05


def test_shared_parameters_ignores_unstable_and_outlier_fits():
    from hackathon_alignment.align import shared_parameters

    def fit(angle, scale, stab=0.1, conv=1.0):
        return dict(in_plane_angle_deg=angle, relative_scale=scale, tilt_y_deg=0.3, tilt_x_deg=-0.2,
                    stability_median_vox=stab, converged_fraction=conv)

    results = {"a": fit(359.5, 1.03), "b": fit(0.5, 1.035), "c": fit(1.0, 1.034),
               "outlier": fit(90.0, 1.03), "unstable": fit(200.0, 0.9, stab=5, conv=0.0)}
    p = shared_parameters(results)
    assert sorted(p["used"]) == ["a", "b", "c"]
    assert p["rejected_as_outliers"] == ["outlier"]
    assert min(p["angle"], 360 - p["angle"]) < 1.0
    assert abs(p["rel_scale"] - 1.034) < 1e-9
    assert shared_parameters(results, exclude="c")["used"] == ["a", "b"]


def test_exported_volumes_line_up(tmp_path):
    """Exports with the true matrix must match their counterparts; a shifted matrix must not."""
    import mrcfile

    from hackathon_alignment.align import bandpass, ncc
    from hackathon_alignment.export import Mosaic, high_in_low_frame, low_in_high_frame, physical_transform, write_mrc

    low, high, M = make_synthetic_pair(seed=0)
    bad = M.copy()
    bad[:3, 3] += (0, 4, 4)

    def score_low_in_high(Mx):
        return ncc(bandpass(low_in_high_frame(low, high.shape, Mx), 4, 20), bandpass(high, 4, 20))

    def score_high_in_low(Mx):
        crop, s = high_in_low_frame(high, Mx, low.shape)
        ref = low[s[0]:s[0] + crop.shape[0], s[1]:s[1] + crop.shape[1], s[2]:s[2] + crop.shape[2]]
        ok = np.isfinite(crop)
        return ncc(crop[ok], ref[ok])

    assert score_low_in_high(M) > 0.5 > score_low_in_high(bad)
    assert score_high_in_low(M) > 0.5 > score_high_in_low(bad)

    crop, start = high_in_low_frame(high, M, low.shape)
    mos = Mosaic(low)
    mos.add(crop, start, 1)
    assert mos.labels.sum() > 0 and np.isfinite(mos.result()).all()

    write_mrc(tmp_path / "x.mrc", crop.astype(np.float32), 40.0, (start * 40.0)[::-1])
    with mrcfile.open(tmp_path / "x.mrc") as m:
        assert float(m.voxel_size.x) == 40.0 and float(m.header.origin.x) == start[2] * 40.0

    P = np.asarray(physical_transform(M, [11.0] * 3, [40.0] * 3)["angstrom_zyx"])
    p_high = np.array([10.0, 20.0, 30.0])  # voxel
    assert np.allclose(P[:3, :3] @ (p_high * 11) + P[:3, 3], (M[:3, :3] @ p_high + M[:3, 3]) * 40)


def test_occupied_area_excludes_position():
    """With the true position marked occupied, the fused search must place it elsewhere."""
    from hackathon_alignment.align import align_volumes_constrained

    low, high, M_true = make_synthetic_pair(seed=5, scale=0.275 * 1.03, angle_deg=1.0, tilt_deg=(0.5, -0.5),
                                            center_low=(22.0, 95.0, 60.0))
    prior = {"angle": 1.0, "tilt_y": 0.0, "tilt_x": 0.0, "rel_scale": 1.03}
    free = align_volumes_constrained(low, high, 0.275, prior, n_restarts=0, verbose=False, evidence="fused")
    assert corner_distance(free.matrix, M_true, high.shape) < 1.0
    true_yx = (M_true @ np.r_[(np.asarray(high.shape) - 1) / 2, 1])[1:3]
    blocked = align_volumes_constrained(low, high, 0.275, prior, n_restarts=0, verbose=False, evidence="fused",
                                        occupied_yx=[true_yx])
    assert corner_distance(blocked.matrix, M_true, high.shape) > 5.0


def test_mind_descriptor_is_contrast_invariant():
    """MIND describes local structure: the same image with inverted, rescaled contrast gives the same descriptor."""
    from scipy.ndimage import gaussian_filter

    from hackathon_alignment.channels import mind

    img = gaussian_filter(np.random.default_rng(0).normal(size=(96, 96)), 2)
    a, b = mind(img), mind(-3.0 * img + 7.0)
    assert a.shape == (4, 96, 96)
    assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.99


def test_ngf_peaks_at_true_pose():
    """NGF agreement is highest where the volumes line up, and ignores the contrast sign."""
    from scipy.ndimage import gaussian_filter

    from hackathon_alignment.align import _sample, ngf_similarity

    vol = gaussian_filter(np.random.default_rng(1).normal(size=(24, 64, 64)), 1.5)
    tmpl = -vol[4:20, 16:48, 16:48]  # inverted contrast
    c = (np.asarray(tmpl.shape, float) - 1) / 2
    A, t = np.eye(3), np.array([4.0, 16.0, 16.0]) + c
    valid = np.ones(tmpl.shape, bool)
    s = [ngf_similarity(_sample(vol, A, t + np.array([0, 0, dx]), c, tmpl.shape), tmpl, valid) for dx in (0, 2, 5)]
    assert s[0] > s[1] > s[2] and s[0] > 2 * s[2]
    perfect = ngf_similarity(_sample(vol, A, t, c, tmpl.shape), tmpl, valid, eta=0.0)
    assert perfect > 0.99  # without the noise floor, parallel gradients score 1


def test_constrained_alignment_with_mind_and_ngf():
    """The joint fit with the MIND channel and the NCC + NGF objective still recovers a known transform."""
    from hackathon_alignment.align import align_volumes_constrained

    low, high, M_true = make_synthetic_pair(seed=5, scale=0.275 * 1.03, angle_deg=1.0, tilt_deg=(0.5, -0.5),
                                            center_low=(22.0, 95.0, 60.0))
    prior = {"angle": 1.0, "tilt_y": 0.0, "tilt_x": 0.0, "rel_scale": 1.03}
    res = align_volumes_constrained(low, high, 0.275, prior, n_restarts=0, verbose=False, evidence="fused",
                                    channels=("intensity", "membrane", "mind"), ngf_weight=0.5)
    assert corner_distance(res.matrix, M_true, high.shape) < 1.0
    assert res.extra["objective_calibration"] is not None and np.isfinite(res.extra["ngf_3d"])


def test_wedge_mask_removes_the_kz_cone():
    """The common-wedge weight keeps the kx axis and removes the kz axis (tilt about y)."""
    from hackathon_alignment.align import wedge_filter, wedge_mask

    W = wedge_mask((16, 16, 16), 55.0)
    assert W[0, 0, 4] == 1.0 and W[4, 0, 0] == 0.0
    z, x = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    stripes_z = np.broadcast_to(np.cos(2 * np.pi * 3 * z / 16)[:, None, :], (16, 16, 16))  # varies along z only
    stripes_x = np.broadcast_to(np.cos(2 * np.pi * 3 * x / 16)[:, None, :], (16, 16, 16))  # varies along x only
    assert np.abs(wedge_filter(stripes_z, W)).max() < 1e-4
    assert np.allclose(wedge_filter(stripes_x, W), stripes_x, atol=1e-4)


def test_constrained_alignment_with_wedge_and_multistart():
    """Wedge-aware scoring, several starts and coarse-to-fine restarts still recover a known transform."""
    from hackathon_alignment.align import align_volumes_constrained

    low, high, M_true = make_synthetic_pair(seed=6, scale=0.275 * 1.03, angle_deg=1.0, tilt_deg=(0.5, -0.5),
                                            center_low=(22.0, 70.0, 90.0))
    prior = {"angle": 1.0, "tilt_y": 0.0, "tilt_x": 0.0, "rel_scale": 1.03}
    res = align_volumes_constrained(low, high, 0.275, prior, n_restarts=2, verbose=False, evidence="fused",
                                    channels=("intensity", "membrane", "mind"), ngf_weight=0.5,
                                    wedge_tilt=55.0, n_starts=3, restart_continuation=True)
    assert corner_distance(res.matrix, M_true, high.shape) < 1.0
    assert res.extra["n_starts"] == 3 and res.extra["ncc_wedge"] is not None
    assert res.stability_median_vox < 1.0


def test_outside_penalty_scores_hanging_boxes_lower():
    """With the outside counted as no match, a box hanging out of the volume scores below the
    same box fully inside, and the constrained fit still recovers a known transform."""
    from hackathon_alignment.align import _score, align_volumes_constrained, bandpass, downsample, standardize

    low, high, M_true = make_synthetic_pair(seed=7, scale=0.275, angle_deg=0.0, tilt_deg=(0.0, 0.0),
                                            center_low=(14.0, 70.0, 90.0))
    tm = standardize(bandpass(downsample(high, np.full(3, 0.275)), 1.0, 10.0))
    vol = standardize(bandpass(np.asarray(low, np.float32), 1.0, 10.0))
    c = (np.asarray(tm.shape, float) - 1) / 2
    A = np.eye(3)
    t_true = M_true[:3, :3] @ ((np.asarray(high.shape) - 1) / 2) + M_true[:3, 3]
    inside = _score(vol, tm, A, t_true, c, pad=True)
    t_out = t_true.copy()
    t_out[0] = 4.0  # ~70% of the box inside the volume, the rest above its top
    assert _score(vol, tm, A, t_out, c, pad=True) < _score(vol, tm, A, t_out, c, pad=False)
    assert _score(vol, tm, A, t_out, c, pad=True) < inside

    prior = {"angle": 0.0, "tilt_y": 0.0, "tilt_x": 0.0, "rel_scale": 1.0}
    res = align_volumes_constrained(low, high, 0.275, prior, n_restarts=2, verbose=False, evidence="fused",
                                    channels=("intensity", "membrane", "mind"), ngf_weight=0.5,
                                    outside_penalty=True)
    assert corner_distance(res.matrix, M_true, high.shape) < 1.0
    assert res.extra["outside_penalty"] and res.extra["inside_fraction"] > 0.99


def test_partial_outside_penalty_interpolates():
    """A partial weight scores a hanging box between no penalty and the full penalty."""
    from hackathon_alignment.align import _score, bandpass, downsample, standardize

    low, high, M_true = make_synthetic_pair(seed=7, scale=0.275, angle_deg=0.0, tilt_deg=(0.0, 0.0),
                                            center_low=(14.0, 70.0, 90.0))
    tm = standardize(bandpass(downsample(high, np.full(3, 0.275)), 1.0, 10.0))
    vol = standardize(bandpass(np.asarray(low, np.float32), 1.0, 10.0))
    c = (np.asarray(tm.shape, float) - 1) / 2
    t = M_true[:3, :3] @ ((np.asarray(high.shape) - 1) / 2) + M_true[:3, 3]
    t[0] = 4.0
    full, half, none = (_score(vol, tm, np.eye(3), t, c, pad=p) for p in (1.0, 0.5, 0.0))
    assert full < half < none


def test_learned_check_only_demotes_reliable():
    from hackathon_alignment.learned import apply_learned_check

    no, yes = {"agree": False}, {"agree": True}
    assert apply_learned_check("reliable", no) == "uncertain"
    assert apply_learned_check("reliable", yes) == "reliable"
    assert apply_learned_check("reliable", None) == "reliable"  # check skipped (no torch)
    assert apply_learned_check("uncertain", no) == "uncertain"
    assert apply_learned_check("unreliable", no) == "unreliable"


def test_learned_check_measures_distance_to_placed_box():
    pytest.importorskip("torch")
    from hackathon_alignment.learned import PairModel, learned_check

    rng = np.random.default_rng(0)
    low2d = rng.normal(size=(96, 96)).astype(np.float32)
    high = rng.normal(size=(4, 24, 24)).astype(np.float32)
    M = np.eye(4)
    M[:3, 3] = [0, 30, 40]  # box centre (11.5, 11.5) -> (41.5, 51.5) in the low image
    prior = {"angle": 0.0, "rel_scale": 1.0}
    chk = learned_check(PairModel(8, 32, "cpu"), low2d, high, 1.0, prior, (1, 1, 1), M, angle_halfwidth=0.0)
    assert np.allclose(chk["placed_yx"], [41.5, 51.5])
    assert np.isclose(chk["dist_vox"], np.hypot(*np.subtract(chk["learned_peak_yx"], chk["placed_yx"])))
    assert chk["agree"] == (chk["dist_vox"] <= chk["tol_vox"])


@pytest.mark.parametrize("variant", ["slab", "spectral", "mind3d", "membrane3d", "specimen", "patch", "joint"])
def test_depth_variants_recover_known_transform(variant):
    """Every depth-bottleneck variant still recovers a known transform on the synthetic pair."""
    from hackathon_alignment.align import align_volumes_constrained

    low, high, M_true = make_synthetic_pair(seed=5, scale=0.275 * 1.03, angle_deg=1.0, tilt_deg=(0.5, -0.5),
                                            center_low=(22.0, 95.0, 60.0))
    prior = {"angle": 1.0, "tilt_y": 0.0, "tilt_x": 0.0, "rel_scale": 1.03}
    kw = {"slab": {"channels": ("intensity", "membrane", "mind", "slab")},
          "spectral": {"spectral_match": True}, "mind3d": {"mind3d_weight": 0.33},
          "membrane3d": {"membrane3d_weight": 0.33}, "specimen": {"specimen": True},
          "patch": {"patch": True},
          "joint": {"extra_highs": [high + 0.3 * np.random.default_rng(1).standard_normal(high.shape).astype(np.float32)]}}
    kw = {"channels": ("intensity", "membrane", "mind"), "ngf_weight": 0.5} | kw[variant]
    res = align_volumes_constrained(low, high, 0.275, prior, n_restarts=0, verbose=False, evidence="fused", **kw)
    assert corner_distance(res.matrix, M_true, high.shape) < 1.5


def test_transfer_fit_recovers_known_blur():
    """The physics forward model finds a z blur applied to a copy of the template."""
    from scipy.ndimage import gaussian_filter

    from hackathon_alignment.depth_ideas import fit_transfer

    rng = np.random.default_rng(0)
    t = gaussian_filter(rng.standard_normal((40, 96, 96)), 0.7)
    m = gaussian_filter(t, (2.0, 0.0, 0.0)) + 0.02 * rng.standard_normal(t.shape)
    fit = fit_transfer(t, m, tilts=(None,))
    assert 1.4 < fit["sz"] < 2.6 and fit["sxy"] < 0.6


def test_patch_ncc_is_one_for_identical_volumes():
    from hackathon_alignment.depth_ideas import patch_grid, patch_ncc

    v = np.random.default_rng(0).standard_normal((10, 40, 40))
    assert abs(patch_ncc(v, v, np.ones(v.shape, bool), patch_grid(v)) - 1.0) < 1e-9


def test_patch_check_agrees_for_identical_volumes():
    from scipy.ndimage import gaussian_filter

    from hackathon_alignment.patch_check import agreement, apply_patch_check, patch_shifts

    rng = np.random.default_rng(0)
    med = gaussian_filter(rng.normal(size=(40, 120, 120)), 1.5).astype(np.float32)
    high = med[10:30, 20:100, 20:100].copy()
    M = np.eye(4)
    M[:3, 3] = [10, 20, 20]
    res = patch_shifts(med, high, M, (1.0, 1.0, 1.0), radius=2)
    ag = agreement(res, 4.0)
    assert ag["n_patches"] == 16 and ag["disagreement_nm"] < 0.5
    assert apply_patch_check("reliable", ag) == "reliable"
    assert apply_patch_check("reliable", {"disagreement_nm": 9.0}) == "uncertain"
    assert apply_patch_check("uncertain", {"disagreement_nm": 0.0}) == "uncertain"


def test_uncertainty_label_rule():
    from hackathon_alignment.uncertainty import apply_uncertainty_check

    assert apply_uncertainty_check("reliable", 3.0) == "reliable"
    assert apply_uncertainty_check("reliable", 5.0) == "uncertain"
    assert apply_uncertainty_check("reliable", float("inf")) == "uncertain"
    assert apply_uncertainty_check("unreliable", 1.0) == "unreliable"


def test_membrane3d_finds_a_dark_sheet():
    from scipy.ndimage import gaussian_filter

    from hackathon_alignment.depth_ideas import membrane3d

    v = gaussian_filter(np.random.default_rng(0).standard_normal((30, 40, 40)), 1.0) * 0.1
    v[15] -= 2.0  # a dark plane at z = 15
    m = membrane3d(gaussian_filter(v, 0.7))[0]
    assert m.shape == v.shape and np.argmax(m.mean(axis=(1, 2))) in (14, 15, 16)
