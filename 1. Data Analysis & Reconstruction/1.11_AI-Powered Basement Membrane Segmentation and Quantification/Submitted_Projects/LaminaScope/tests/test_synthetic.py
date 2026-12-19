"""Ground-truth checks on synthetic images. Run with ``python -m pytest tests`` or ``python tests/test_synthetic.py``."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from laminascope.analysis import analyse  # noqa: E402
from laminascope.config import Params  # noqa: E402
from laminascope.synthetic import Band, arc_length, demo_scene, line, polyline, render  # noqa: E402
from laminascope.trace import skeletonize, trace_mask  # noqa: E402


EXP = Params(experimental_flags=True, split_layers=True)      # the experimental rules, switched on


def kinds(res):
    return [f.kind for f in res.flags]


def straight(thickness, px=4.0, length=3000.0, **kw):
    H, W = int(900 / px), int((length + 600) / px)
    band = Band(line((450, 300), (450, 300 + length)), thickness, **kw)
    return render((H, W), px, [band], seed=3), band


def test_skeleton_is_thin_and_connected():
    m = np.zeros((60, 200), bool)
    m[25:36, 10:190] = True
    sk = skeletonize(m)
    assert sk.sum() >= 150 and sk.sum() <= 200
    assert sk.sum(0).max() == 1                       # one pixel wide everywhere


def test_thickness_is_recovered_across_sizes_and_scales():
    for px in (3.0, 4.0, 6.0, 10.0):
        for true in (60.0, 100.0, 160.0):
            (img, mask), _ = straight(true, px)
            res = analyse(img, mask, px)
            got = res.summary["thickness_median_nm"]
            tol = max(8.0, 1.5 * px)
            assert abs(got - true) <= tol, f"px {px}: true {true} nm, measured {got:.1f} nm"
            assert res.summary["measured_fraction_pct"] > 85, (px, true, res.summary["measured_fraction_pct"])


def test_brush_width_does_not_set_the_thickness():
    """The same 100 nm membrane annotated with a narrow and a wide brush must measure the same."""
    got = []
    for brush in (50.0, 80.0, 130.0):
        (img, mask), _ = straight(100.0, 4.0, brush_nm=brush)
        got.append(analyse(img, mask, 4.0).summary["thickness_median_nm"])
    assert max(got) - min(got) <= 8.0, got
    assert all(abs(g - 100.0) <= 8.0 for g in got), got


def test_one_sided_membrane_is_measured_to_the_band_edge():
    (img, mask), _ = straight(110.0, 4.0, membranes=(True, False))
    res = analyse(img, mask, 4.0)
    assert abs(res.summary["thickness_median_nm"] - 110.0) <= 14.0, res.summary["thickness_median_nm"]


def test_dark_band_without_membranes_is_measured_at_half_depth():
    """SBF-SEM-like picture: the lamina is one dark, noisy band with soft flanks."""
    px = 7.0
    for true in (70.0, 110.0):
        band = Band(line((500, 300), (500, 4300)), true, membranes=(False, False), brush_nm=70.0)
        img, mask = render((145, 660), px, [band], seed=21, noise=22.0, background=110.0, band_grey=78.0, blur_nm=8.0)
        res = analyse(img, mask, px)
        assert res.summary["appearance"] == "dark_band", res.summary["appearance"]
        assert abs(res.summary["thickness_median_nm"] - true) <= 16.0, (true, res.summary["thickness_median_nm"])
        assert res.summary["measured_fraction_pct"] > 70, res.summary["measured_fraction_pct"]


def test_thickening_and_thinning_are_flagged_where_they_are():
    px = 4.0
    c = line((450, 300), (450, 4800))
    s = arc_length(c)
    th = np.full(len(c), 100.0)
    th[(s > 1000) & (s < 1600)] = 190.0
    th[(s > 2800) & (s < 3400)] = 48.0
    img, mask = render((225, 1300), px, [Band(c, th)], seed=5)
    res = analyse(img, mask, px)
    thick = [f for f in res.flags if f.kind == "thickening"]
    thin = [f for f in res.flags if f.kind == "thinning"]
    assert len(thick) == 1 and len(thin) == 1, kinds(res)
    assert 900 <= thick[0].s0_nm <= 1150 and 1450 <= thick[0].s1_nm <= 1700, (thick[0].s0_nm, thick[0].s1_nm)
    assert 2700 <= thin[0].s0_nm <= 2950 and 3250 <= thin[0].s1_nm <= 3500, (thin[0].s0_nm, thin[0].s1_nm)
    assert abs(thick[0].value - 190.0) <= 15 and abs(thin[0].value - 48.0) <= 12, (thick[0].value, thin[0].value)


def test_gap_is_found_measured_and_lowers_continuity():
    px = 4.0
    c = line((450, 300), (450, 4300))
    img, mask = render((225, 1150), px, [Band(c, 100.0, gaps_nm=[(1800, 2200)])], seed=6)
    res = analyse(img, mask, px)
    gaps = [f for f in res.flags if f.kind == "gap"]
    assert len(gaps) == 1, kinds(res)
    assert abs(gaps[0].length_nm - 400.0) <= 60.0, gaps[0].length_nm
    expect = 100.0 * 3600.0 / 4000.0
    assert abs(res.summary["continuity_pct"] - expect) <= 2.5, res.summary["continuity_pct"]
    assert abs(res.summary["gaps_per_10um"] - 2.5) <= 0.3, res.summary["gaps_per_10um"]


def test_gap_next_to_a_branch_point_is_found():
    """A trace with a branch point at one end must still have its free end checked for a gap."""
    px = 4.0
    bands = [Band(line((300, 300), (300, 5300)), 100.0, gaps_nm=[(3000, 3400)]), Band(line((300, 1800), (1100, 2500)), 100.0)]
    for seed in (10, 11, 12):
        res = analyse(*render((350, 1400), px, bands, seed=seed), px)
        gaps = [f for f in res.flags if f.kind == "gap"]
        assert len(gaps) == 1 and abs(gaps[0].x * px - 3500) <= 120 and abs(gaps[0].length_nm - 400) <= 70, \
            (seed, [(f.kind, round(f.x * px), round(f.length_nm)) for f in res.flags])


def test_unpainted_stretch_with_a_visible_band_is_not_a_gap():
    px = 4.0
    c = line((450, 300), (450, 4300))
    img, mask = render((225, 1150), px, [Band(c, 100.0, unpainted_nm=[(1800, 2200)])], seed=7)
    res = analyse(img, mask, px)
    assert "gap" not in kinds(res), kinds(res)
    assert res.summary["bridged_detector_misses"] == 1
    assert res.summary["continuity_pct"] > 99.0


def test_membrane_leaving_the_image_is_not_a_gap():
    px = 4.0
    img, mask = render((225, 800), px, [Band(line((450, -200), (450, 3600)), 100.0)], seed=8)
    res = analyse(img, mask, px)
    assert "gap" not in kinds(res) and res.summary["continuity_pct"] > 99.0, (kinds(res), res.summary["continuity_pct"])


def test_deposit_is_flagged():
    px = 4.0
    c = line((450, 300), (450, 3300))
    img, mask = render((225, 900), px, [Band(c, 110.0, deposits=[(1500, 70)])], seed=9)
    res = analyse(img, mask, px, EXP)
    dep = [f for f in res.flags if f.kind == "deposit"]
    assert len(dep) == 1, kinds(res)
    assert abs(0.5 * (dep[0].s0_nm + dep[0].s1_nm) - 1500) <= 80
    clean = analyse(*render((225, 900), px, [Band(c, 110.0)], seed=9), px, EXP)
    assert "deposit" not in kinds(clean), kinds(clean)


def test_branching_is_flagged():
    px = 4.0
    bands = [Band(line((300, 300), (300, 3300)), 100.0), Band(line((300, 1800), (1100, 2500)), 100.0)]
    img, mask = render((350, 900), px, bands, seed=10)
    res = analyse(img, mask, px)
    br = [f for f in res.flags if f.kind == "branching"]
    assert len(br) == 1, kinds(res)
    assert abs(br[0].x * px - 1800) <= 150 and abs(br[0].y * px - 300) <= 120, (br[0].y * px, br[0].x * px)
    straight_res = analyse(*render((350, 900), px, bands[:1], seed=10), px)
    assert "branching" not in kinds(straight_res)


def test_infolding_is_flagged_and_straight_is_not():
    px = 4.0
    fold = polyline([(900, 300), (900, 1500), (450, 1680), (900, 1860), (900, 3200)], round_nm=40.0)
    img, mask = render((300, 880), px, [Band(fold, 100.0)], seed=11)
    res = analyse(img, mask, px)
    inf = [f for f in res.flags if f.kind == "infolding"]
    assert len(inf) >= 1, kinds(res)
    assert all(1100 <= f.x * px <= 2250 for f in inf), [f.x * px for f in inf]
    (img2, mask2), _ = straight(100.0, px)
    assert "infolding" not in kinds(analyse(img2, mask2, px))


def test_three_layers_are_flagged_two_are_not():
    px = 4.0
    three = [Band(line((400 + 230 * k, 300), (400 + 230 * k, 2700)), 90.0) for k in range(3)]
    res3 = analyse(*render((320, 750), px, three, seed=12), px, EXP)
    assert "multilayer" in kinds(res3), kinds(res3)
    assert res3.summary["max_layers"] == 3
    res2 = analyse(*render((320, 750), px, three[:2], seed=12), px, EXP)
    assert "multilayer" not in kinds(res2), kinds(res2)
    assert res2.summary["max_layers"] == 2 and res2.summary["length_two_layers_pct"] > 80


def test_extra_line_inside_the_band_is_flagged_as_reduplication():
    px = 4.0
    c = line((450, 300), (450, 3300))
    res = analyse(*render((225, 900), px, [Band(c, 130.0, inner_line=[(1200, 1900)])], seed=13), px, EXP)
    red = [f for f in res.flags if f.kind == "reduplication"]
    assert len(red) == 1, kinds(res)
    assert 1100 <= red[0].s0_nm <= 1350 and 1750 <= red[0].s1_nm <= 2000, (red[0].s0_nm, red[0].s1_nm)
    clean = analyse(*render((225, 900), px, [Band(c, 130.0)], seed=13), px, EXP)
    assert "reduplication" not in kinds(clean)


def test_lamina_rara_and_densa_are_split_only_when_visible():
    px = 3.0
    c = line((450, 300), (450, 3300))
    img, mask = render((300, 1200), px, [Band(c, 120.0, layered=True, rara_nm=24.0)], seed=14, noise=6.0)
    res = analyse(img, mask, px, EXP)
    assert res.summary["layers_resolved_pct"] > 60, res.summary["layers_resolved_pct"]
    assert abs(res.summary["rara_nm_median"] - 24.0) <= 9.0, res.summary["rara_nm_median"]
    assert abs(res.summary["densa_nm_median"] - 72.0) <= 16.0, res.summary["densa_nm_median"]
    plain = analyse(*render((300, 1200), px, [Band(c, 120.0)], seed=14, noise=6.0), px, EXP)
    assert plain.summary["layers_resolved_pct"] < 10, plain.summary["layers_resolved_pct"]
    coarse = analyse(*render((120, 480), 7.5, [Band(c, 120.0, layered=True, rara_nm=24.0)], seed=14), 7.5, EXP)
    assert not coarse.summary["layers_attempted"] and np.isnan(coarse.summary["rara_nm_median"])


def test_stack_follows_a_tilted_membrane_and_corrects_its_thickness():
    from laminascope.volume import analyse_stack
    px, dz, true, move = 5.0, 70.0, 100.0, 50.0
    tilt = np.degrees(np.arctan2(move, dz))
    apparent = true / np.cos(np.radians(tilt))
    imgs, mask0 = [], None
    for k in range(5):
        band = Band(line((500 + move * k, 300), (500 + move * k, 3300)), apparent)
        img, mask = render((240, 720), px, [band], seed=30 + k)
        imgs.append(img)
        mask0 = mask if k == 0 else mask0
    vol = analyse_stack(imgs, px, 0, mask0, Params(z_spacing_nm=dz))
    assert abs(vol.summary["tilt_median_deg"] - tilt) <= 5.0, (tilt, vol.summary["tilt_median_deg"])
    assert abs(vol.summary["thickness_apparent_median_nm"] - apparent) <= 10.0, vol.summary["thickness_apparent_median_nm"]
    assert abs(vol.summary["thickness_corrected_median_nm"] - true) <= 9.0, vol.summary["thickness_corrected_median_nm"]
    last = vol.slices[4].trace.paths[0]
    assert abs(np.median(last.yx[:, 0]) * px - (500 + 4 * move)) <= 12.0, np.median(last.yx[:, 0]) * px
    assert vol.summary["measured_fraction_pct"] > 85


def test_stack_tells_a_hole_from_a_one_slice_dropout():
    from laminascope.volume import analyse_stack
    px = 5.0
    imgs, mask0 = [], None
    for k in range(5):
        gaps = ([(900, 1300)] if k in (1, 2, 3) else []) + ([(2300, 2600)] if k == 2 else [])
        img, mask = render((180, 720), px, [Band(line((450, 300), (450, 3300)), 100.0, gaps_nm=gaps)], seed=40 + k)
        imgs.append(img)
        mask0 = mask if k == 0 else mask0
    vol = analyse_stack(imgs, px, 0, mask0, Params())
    assert vol.summary["n_gaps_persistent"] == 1 and vol.summary["n_gaps_single_slice"] == 1, \
        (vol.summary["n_gaps_persistent"], vol.summary["n_gaps_single_slice"], vol.summary["gap_runs"])
    hole = [g for g in vol.summary["gap_runs"] if g["n_slices"] >= 2][0]
    assert hole["n_slices"] == 3 and hole["first_slice"] == 1 and abs(hole["length_nm"] - 400) <= 90, hole
    assert [f.kind for f in vol.slices[2].flags].count("gap") == 1
    assert vol.summary["n_gaps_confirmed"] == 1


def test_discovery_separates_two_kinds_of_membrane():
    from laminascope.discover import discover
    px = 4.0
    bands = [Band(line((400, 300), (400, 5300)), 70.0), Band(line((1100, 300), (1100, 5300)), 170.0)]
    res = analyse(*render((380, 1400), px, bands, seed=50), px)
    d = discover([res], Params())
    assert d.n_clusters >= 2 and len(d.windows) >= 24, (d.n_clusters, len(d.windows))
    thin = d.windows[d.windows.thickness_nm < 110].cluster
    thick = d.windows[d.windows.thickness_nm >= 110].cluster
    assert len(set(thin) & set(thick)) == 0, (sorted(set(thin)), sorted(set(thick)))


def test_off_centre_annotation_gives_the_same_thickness():
    """A band drawn 25 nm to one side of the membrane must measure like a centred one."""
    px = 4.0
    c = line((450, 300), (450, 3300))
    img, _ = render((225, 900), px, [Band(c, 110.0)], seed=60)
    got = []
    for off in (0.0, 25.0, -25.0):
        _, mask = render((225, 900), px, [Band(line((450 + off, 300), (450 + off, 3300)), 110.0, brush_nm=80.0)], seed=60)
        got.append(analyse(img, mask, px).summary["thickness_median_nm"])
    assert all(abs(g - 110.0) <= 9.0 for g in got), got


def test_dark_body_beside_the_band_is_not_a_deposit():
    """An organelle lying against the lamina, outside the two boundaries, must not be flagged."""
    px = 4.0
    c = line((450, 300), (450, 3300))
    img, mask = render((225, 900), px, [Band(c, 110.0)], seed=61)
    yy, xx = np.mgrid[0:225, 0:900]
    body = np.hypot(yy * px - (450 + 55 + 70), xx * px - 1500) <= 60          # centre 70 nm outside the boundary
    img = np.where(body, 45, img).astype(np.uint8)
    res = analyse(img, mask, px, EXP)
    assert "deposit" not in kinds(res), [(f.kind, f.note) for f in res.flags]


def test_segmentation_fills_the_band_between_the_edges():
    from laminascope.segment import MEASURED, mask_agreement, refined_mask, segmentation_stats
    px = 4.0
    (img, mask), _ = straight(100.0, px, brush_nm=160.0)             # annotated much wider than the membrane
    res = analyse(img, mask, px)
    seg = refined_mask(res)
    true_area = 3000.0 * 100.0 / 1e6
    st = segmentation_stats(seg, px)
    assert abs(st["area_measured_um2"] - true_area) <= 0.12 * true_area, (st, true_area)
    assert (seg == MEASURED).sum() < 0.8 * mask.sum()                 # the segmentation is the membrane, not the brush
    a = mask_agreement(seg > 0, mask, px)
    assert a["centreline_recall"] > 0.9 and a["centreline_precision"] > 0.9, a
    other = np.roll(mask, 60, 0)                                      # a mask 240 nm away shares no centre line
    assert mask_agreement(other, mask, px)["centreline_recall"] < 0.1


def test_median_range_narrows_with_more_membrane():
    px = 4.0
    widths = {}
    for length in (1500.0, 9000.0):
        c = line((450, 300), (450, 300 + length))
        th = 100.0 + 25.0 * np.sin(np.arange(len(c)) / 130.0)
        img, mask = render((225, int((length + 600) / px)), px, [Band(c, th)], seed=62)
        s = analyse(img, mask, px).summary
        assert s["thickness_median_ci_low_nm"] <= s["thickness_median_nm"] <= s["thickness_median_ci_high_nm"], s
        widths[length] = s["thickness_median_ci_high_nm"] - s["thickness_median_ci_low_nm"]
    assert widths[9000.0] < widths[1500.0], widths


def test_erased_stretch_is_reported_by_the_validation_check():
    from laminascope.validate import erase_check
    px = 4.0
    img, mask = render((300, 1500), px, [Band(line((600, 300), (600, 5700)), 100.0)], seed=63)
    out = erase_check(img, mask, px, Params(), n_max=2)
    assert out["n"] >= 1 and out["found"] == out["n"], out
    assert all(abs(x - 400.0) <= 150.0 for x in out["lengths_nm"]), out


def test_explanations_cover_every_flag_and_trust_notes_react():
    from laminascope.analysis import FLAG_KINDS
    from laminascope.explain import FLAG_EXPLAIN, next_step, trust_notes
    assert set(FLAG_KINDS) <= set(FLAG_EXPLAIN) and all(all(part for part in FLAG_EXPLAIN[k]) for k in FLAG_KINDS)
    good = {"measured_fraction_pct": 80, "thickness_median_nm": 100, "n_independent_windows": 40,
            "continuity_pct": 100, "continuity_lower_bound_pct": 97, "traced_length_um": 20, "appearance": "between_lines"}
    assert all(lv == "good" for lv, _ in trust_notes(good, 4.0))
    poor = dict(good, measured_fraction_pct=15, continuity_lower_bound_pct=50, n_independent_windows=4)
    levels = [lv for lv, _ in trust_notes(poor, 30.0)]
    assert levels.count("poor") == 2 and "care" in levels, levels
    assert "open" in next_step(False, False, False, False, False, 0).lower()
    assert "Measure" in next_step(True, True, True, False, False, 0)


def test_folder_batch_and_organ_table():
    import tempfile
    from PIL import Image
    from laminascope.batch import analyse_folder, organ_text
    d = tempfile.mkdtemp()
    for k, true in enumerate((80.0, 140.0)):
        img, mask = render((225, 900), 4.0, [Band(line((450, 300), (450, 3300)), true)], seed=70 + k)
        Image.fromarray(img).save(os.path.join(d, f"im{k}.png"))
        rgb = np.stack([img] * 3, -1)
        rgb[mask] = (220, 60, 60)
        Image.fromarray(rgb).save(os.path.join(d, f"im{k}_Basallamina.png"))
    ds = analyse_folder(d, organ="kidney (glomerulus)", sample="s1")
    assert len(ds.rows) == 0 and len(ds.skipped) == 2 and "pixel size" in ds.skipped[0][1]     # PNG carries no scale
    assert "No images" in organ_text(ds.rows)


def test_experimental_rules_are_on_by_default_marked_and_can_be_switched_off():
    from laminascope.analysis import EXPERIMENTAL, FLAG_LABEL
    from laminascope.explain import metric_table
    img, mask, _ = demo_scene()
    res = analyse(img, mask, 4.0)
    assert {"deposit", "multilayer", "reduplication", "gap", "thickening", "thinning", "branching", "infolding"} <= set(kinds(res))
    assert all(FLAG_LABEL[k].endswith("*") for k in EXPERIMENTAL) and not any(FLAG_LABEL[k].endswith("*") for k in FLAG_LABEL if k not in EXPERIMENTAL)
    table = {label: value for _, label, value, _ in metric_table(res)}
    for label in ("Reduplication*", "Multilamination*", "Deposit*"):
        assert table[label][0].isdigit() and not table[label].startswith("0"), (label, table[label])
    assert table["Lamellation*"] == "none found" and "per 100 µm" in table["Gaps"] and table["Continuity"].startswith("at least")
    assert not res.summary["layers_attempted"] and "Lamina densa*" not in table          # rara / densa stay off
    off = analyse(img, mask, 4.0, Params(experimental_flags=False))
    assert not set(EXPERIMENTAL) & set(kinds(off)), sorted(set(kinds(off)))
    assert {label: v for _, label, v, _ in metric_table(off)}["Deposit*"] == "switched off (Settings)"


def test_lamellation_is_flagged_where_strands_split_and_rejoin():
    px = 4.0
    upper = polyline([(700, 300), (700, 1500), (520, 1900), (520, 2500), (700, 2900), (700, 4200)], round_nm=30.0)
    lower = polyline([(700, 1500), (880, 1900), (880, 2500), (700, 2900)], round_nm=30.0)
    res = analyse(*render((350, 1130), px, [Band(upper, 90.0), Band(lower, 90.0)], seed=80), px)
    lam = [f for f in res.flags if f.kind == "lamellation"]
    assert len(lam) == 1 and lam[0].value == 2, [(f.kind, f.note) for f in res.flags]
    assert abs(lam[0].x * px - 2200) <= 250 and abs(lam[0].y * px - 700) <= 150, (lam[0].x * px, lam[0].y * px)
    assert "multilayer" not in kinds(res)                           # the two strands are not counted as layers
    branch = [Band(line((300, 300), (300, 3300)), 100.0), Band(line((300, 1800), (1100, 2500)), 100.0)]
    assert "lamellation" not in kinds(analyse(*render((350, 900), px, branch, seed=10), px))


def test_given_reference_thickness_flags_an_evenly_thick_membrane():
    (img, mask), _ = straight(170.0)
    own = analyse(img, mask, 4.0)
    assert "thickening" not in kinds(own) and not own.summary["reference_given"]
    ref = analyse(img, mask, 4.0, Params(reference_thickness_nm=100.0))
    thick = [f for f in ref.flags if f.kind == "thickening"]
    assert thick and ref.summary["reference_given"] and sum(f.length_nm for f in thick) > 2000, kinds(ref)


def test_pattern_groups_do_not_use_how_clearly_a_stretch_was_seen():
    from laminascope.discover import DESCRIBED, QUALITY, SHAPE, discover
    assert set(QUALITY) <= set(DESCRIBED) and not set(QUALITY) & set(SHAPE)
    px = 4.0
    bands = [Band(line((400, 300), (400, 5300)), 100.0), Band(line((1100, 300), (1100, 5300)), 100.0)]
    res = analyse(*render((380, 1400), px, bands, seed=51), px)
    win = discover([res], Params()).windows
    assert len(win) >= 24
    spoiled = win.copy()                          # same membranes, but pretend half were seen far less clearly
    half = spoiled.index % 2 == 0
    spoiled.loc[half, "boundary_clarity"] = 0.5
    spoiled.loc[half, "resolved_fraction"] = 0.55
    spoiled.loc[half, "membrane_sides"] = 0.0
    a = discover([], Params(), windows=win.drop(columns=["cluster", "outlier", "outlier_score", "pc1", "pc2"]))
    b = discover([], Params(), windows=spoiled.drop(columns=["cluster", "outlier", "outlier_score", "pc1", "pc2"]))
    assert a.n_clusters == b.n_clusters and (a.windows["cluster"].to_numpy() == b.windows["cluster"].to_numpy()).all()


def test_no_scale_no_measurement():
    (img, mask), _ = straight(100.0)
    for bad in (None, 0, -1):
        try:
            analyse(img, mask, bad)
        except ValueError:
            continue
        raise AssertionError("analyse accepted an image without a pixel size")


def test_empty_mask_gives_an_empty_result():
    (img, mask), _ = straight(100.0)
    res = analyse(img, np.zeros_like(mask), 4.0)
    assert res.summary["n_traces"] == 0 and len(res.flags) == 0 and len(res.sites) == 0


def test_demo_scene_contains_every_pattern():
    img, mask, truth = demo_scene()
    res = analyse(img, mask, 4.0, EXP)
    found = set(kinds(res))
    for k in ("gap", "thickening", "thinning", "branching", "infolding", "deposit", "multilayer", "reduplication"):
        assert k in found, f"{k} missing from {sorted(found)}"


def test_trace_orders_points_along_the_membrane():
    (img, mask), _ = straight(100.0)
    tr = trace_mask(mask, 4.0, Params())
    assert len(tr.paths) == 1
    p = tr.paths[0]
    assert abs(p.length_nm - 3000.0) <= 120.0, p.length_nm
    assert np.all(np.diff(p.s_nm) > 0)


if __name__ == "__main__":
    import time
    import traceback
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.time()
            try:
                fn()
                print(f"PASS  {name}  ({time.time() - t0:.1f}s)")
            except Exception as e:
                failed += 1
                print(f"FAIL  {name}: {e}")
                if not isinstance(e, AssertionError):
                    traceback.print_exc()
    print(f"\n{failed} failed")
    sys.exit(1 if failed else 0)
