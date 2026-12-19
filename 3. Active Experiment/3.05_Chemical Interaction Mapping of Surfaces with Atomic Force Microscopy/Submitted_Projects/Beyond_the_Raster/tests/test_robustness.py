"""Matched replay and score audits; no external data or TipVoxel checkout needed."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from afm.experiment import protocol
from afm.policy import CANDIDATES
from afm.reconstruct import LEVELS, reconstruct
from afm.reference import grid
from afm.robustness import blend_curves, far_shape, replay, split_model
from afm.setup import COMMIT, RESULTS, ROOT, SHA, Instrument


def test_blend_recovers_power_law_and_constrains_repulsive_tail():
    knots = np.ones((len(LEVELS), 2))
    far = LEVELS >= 4.5
    knots[far, 0] = -2 * (LEVELS[far] / 4.5)**-2.25
    z = np.array([0., 1.5, 3., 6., 9., 18., 30.])
    spline, blend = blend_curves(knots, z)
    np.testing.assert_allclose(blend[:3], spline[:3])
    power = -2 * (z[3:] / 4.5)**-2.25
    np.testing.assert_allclose(blend[3], (spline[3] + [power[0], 0.]) / 2)
    np.testing.assert_allclose(blend[4:, 0], power[1:])
    np.testing.assert_array_equal(blend[4:, 1], 0.)


def test_corner_fit_ignores_local_feature_and_preserves_total():
    xy = np.array([[1, 1], [1, 19], [19, 1], [19, 19], [9, 10]])
    field = 1. + 0.01*xy[:, 0] - 0.005*xy[:, 1]
    bulk = np.array([[-0.6], [-0.2]]) * field
    total = bulk.copy()
    total[:, -1] -= [0.1, 0.02]
    for mode in ("tilted", "range"):
        parts = split_model(total, xy, mode, field)
        np.testing.assert_allclose(parts["bulk"], bulk)
        np.testing.assert_allclose(parts["apex"] + parts["bulk"], total)
    with pytest.raises(ValueError, match="positive"):
        split_model(total, xy, "range", -field)


def test_far_fit_recovers_fractional_tilt_and_ignores_other_levels():
    xy = np.tile(CANDIDATES, (len(LEVELS), 1))
    z = np.repeat(LEVELS, len(CANDIDATES))
    u = (xy[:, 0] - 9.95)/9.45
    df = -(1 + z/10) * (1 + 0.04*u)
    df[(z < 4.5) | (z > 16)] *= -100
    coeff = far_shape(xy, z, df)
    np.testing.assert_allclose(coeff, [0.04, 0, 0, 0, 0], rtol=0.01, atol=1e-12)


def test_replay_has_primary_control_and_identical_near_splines():
    probe = Instrument(2080, 28520, 0.4)
    xy = np.array([[1, 1], [1, 19], [19, 1], [19, 19], [10, 10]], float)
    log = [SimpleNamespace(x=x, y=y, z=z, dwell=0.135, drive=-(3+x/10)*np.exp(-z/4))
           for z in LEVELS for x, y in xy]
    heights = protocol()["heights_A"]
    site_z = np.arange(301)/10
    out, curves = replay(log, xy, heights, probe, [0, 4], site_z)
    expected = reconstruct(log, xy, heights, probe)["total"]
    for name in ("cubic", "tilted"):
        np.testing.assert_allclose(out[name]["total"], expected, atol=1e-12, rtol=0)
    for maps in out.values():
        np.testing.assert_allclose(maps["apex"] + maps["bulk"], maps["total"])
    near = site_z <= 3.
    np.testing.assert_array_equal(curves["makima"][near], curves["wang"][near])


def test_withheld_sites_are_scoring_pixels_outside_the_entire_design():
    spec = json.loads((ROOT / "robustness.json").read_text(encoding="utf-8"))
    sites = np.asarray(spec["validation_sites_A"])
    assert len(np.unique(sites, axis=0)) == 9
    assert cdist(sites, CANDIDATES).min() >= 0.60
    np.testing.assert_allclose(cdist(sites, grid(protocol())).min(axis=1), 0, atol=1e-10)


def test_saved_replays_match_primary_scores_and_pair_before_averaging():
    report = json.loads((RESULTS / "robustness.json").read_text(encoding="utf-8"))
    spec = json.loads((ROOT / "robustness.json").read_text(encoding="utf-8"))
    assert report["spec"] == spec
    assert (report["tipvoxel"], report["data_sha256"]) == (COMMIT, SHA)
    primary = json.loads((RESULTS / "trials.json").read_text(encoding="utf-8"))
    fixed = {(r["dataset"], r["scenario"], r["seed"], pt["seconds"]): pt
             for r in primary if r["method"] == "fixed" for pt in r["curve"]}
    keys = {f"{s}/{c}" for s in spec["surfaces"] for c in spec["scenarios"]}
    assert report["groups"].keys() == report["trials"].keys() == keys
    p = protocol()
    for key, rows in report["trials"].items():
        surface, scenario = key.split("/")
        seeds = spec["structured_seeds"] if surface == "structured" else p["held_out_seeds"]
        assert [r["seed"] for r in rows] == seeds[:p["scenarios"][scenario]["seeds"]]
        for i, seconds in enumerate(spec["seconds"]):
            summary = report["groups"][key]["curve"][i]
            for row in rows:
                pt = row["curve"][i]
                count = round(seconds/p["fast_packet_s"])*p["packet_count"]
                assert (pt["seconds"], pt["n"]) == (seconds, count)
                assert pt["models"].keys() == spec["models"].keys()
                if surface != "structured":
                    source = fixed[surface, scenario, row["seed"], seconds]
                    for metric in ("total", "near_contrast", "hit"):
                        assert pt["models"]["cubic"][metric] == pytest.approx(source[metric])
                if surface == "real":
                    assert all("apex" not in m and "bulk" not in m for m in pt["models"].values())
            models = [row["curve"][i]["models"] for row in rows]
            assert summary["paired_minus_cubic"].keys() == set(spec["models"]) - {"cubic"}
            for name, paired in summary["paired_minus_cubic"].items():
                metrics = models[0][name].keys() - {"hit", "apex_change", "bulk_change"}
                for metric in metrics:
                    diff = np.array([m[name][metric] - m["cubic"][metric] for m in models])
                    assert paired[metric] == pytest.approx(diff.mean())
                    if len(rows) > 1:
                        assert paired[metric+"_sd"] == pytest.approx(diff.std(ddof=1))
                    else:
                        assert metric+"_sd" not in paired
