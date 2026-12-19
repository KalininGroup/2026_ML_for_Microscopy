"""Check the standalone handout without a kernel, network or the original HDF5."""
import base64
import gzip
import json

import numpy as np
import pytest

from afm.decision import region_weights
from afm.experiment import protocol
from afm.reference import grid
from afm.setup import RESULTS, ROOT, SHA


@pytest.fixture(scope="module")
def data():
    html = (ROOT / "submission" / "CoPc_Explorer.html").read_text(encoding="utf-8")
    assert "<script src=" not in html and "connect-src 'none'" in html
    for name in ("reader.js", "replay.js", "evidence.js", "app.js", "style.css"):
        assert (ROOT / "viewer" / name).read_text(encoding="utf-8") in html
    tag = '<script id="copc" type="application/json">'
    return json.loads(html.split(tag, 1)[1].split("</script>", 1)[0])


def test_embedded_planes_match_profiles_and_field_statistics(data):
    assert data["hash"] == SHA
    heights = data["heights"]
    assert len(heights) == 38 and heights == sorted(set(heights))
    assert len(data["channels"]) == 2
    for ch in data["channels"]:
        lanes = np.frombuffer(gzip.decompress(base64.b64decode(ch["planes"])), dtype="u1")
        stack = lanes.reshape(4, -1).T.copy().view("<f4").reshape(38, 200, 200)
        assert len(ch["sigma"]) == len(heights)
        for i, key in [(100, "center"), (20, "corner")]:
            np.testing.assert_array_equal(stack[:, i, i], np.array(ch[key])[heights])
        fields = stack.reshape(len(heights), -1).astype(float)
        observed = [f(fields, axis=1) for f in (np.min, np.max, np.mean, np.std)]
        np.testing.assert_allclose(observed, np.array(ch["stats"])[:, heights], atol=1e-12)


def test_replay_fields_match_region_differences_and_scored_prefixes(data):
    """Decode the handout independently, including the modulo-65536 predictor."""
    replay = data["replay"]
    p = protocol()
    assert replay["seeds"] == p["held_out_seeds"]
    assert replay["heights"] == p["heights_A"]
    xy = grid(p)
    np.testing.assert_allclose(replay["axis"], xy[:64, 0])
    f = replay["fields"]
    lanes = np.frombuffer(gzip.decompress(base64.b64decode(f["binary"])), dtype="u1")
    encoded = lanes.reshape(2, -1).T.copy().view("<u2").reshape(-1, 64, 64)
    for axis in (1, 2):
        encoded = encoded.cumsum(axis=axis, dtype=np.uint16)
    planes = encoded.reshape(-1, 4096) * np.array(f["step"])[:, None] + np.array(f["offset"])[:, None]
    fields = planes.reshape(-1, 5, 4096)
    dense = fields[0]
    assert np.isfinite(fields).all()
    scans = fields[2:].reshape(9, 6, 3, 5, 4096)
    assert np.all(scans[:, :, 2] > 0)
    w = region_weights(xy)[[1, 2, 0, 3]].T
    np.testing.assert_allclose(dense @ w, replay["reference"], atol=.01)
    np.testing.assert_allclose(scans[:, :, 0] @ w, replay["deltas"], atol=.01)

    points = np.array(replay["points"])
    assert points.shape == (900, 4)
    assert np.shape(replay["observed"]) == (6, 900, 2)
    curve = data["study"]["groups"]["fixed"]["curve"]
    for i, row in enumerate(curve):
        assert points[:row["n"], 3].sum() == 1000 * row["seconds"]
        error = scans[i, :, 0] - dense
        contrast = error[:, :3] - error[:, :3].mean(axis=-1, keepdims=True)
        for key, delta in (("total", error), ("near_contrast", contrast)):
            rmse = np.sqrt(np.mean(delta**2, axis=(1, 2)))
            np.testing.assert_allclose(rmse, [s[key] for s in replay["scores"][i]], atol=.01)
            np.testing.assert_allclose(rmse.mean(), row[key], atol=.01)
        widths = 2 * 1.95996398454 * scans[i, :, 2].mean(axis=(0, 2))
        np.testing.assert_allclose(widths, row["width"], atol=.02)


def test_replay_sites_and_signals_match_archived_measurements(data):
    import csv
    with gzip.open(ROOT / "viewer" / "fixed_scan.csv.gz", "rt", encoding="ascii") as stream:
        rows = list(csv.DictReader(stream))
    replay = data["replay"]
    path = [[float(r[k]) for k in ("x_A", "y_A", "z_A", "dwell_s")] for r in rows]
    np.testing.assert_allclose(np.array(replay["points"])/[1, 1, 1, 1000], path, atol=1e-10)
    for seed, observed in zip(replay["seeds"], replay["observed"], strict=True):
        signals = [[float(r[f"drive_Hz_{seed}"]), 1000 * float(r[f"phase_rad_{seed}"])] for r in rows]
        np.testing.assert_allclose(observed, signals, atol=5.1e-6, rtol=0)


def test_explorer_uses_current_results(data):
    assert data["evidence"] == json.loads((RESULTS/"evidence.json").read_text(encoding="utf-8"))
    for key in ("decision", "balance", "robustness", "mismatch", "reuse"):
        result = json.loads((RESULTS / f"{key}.json").read_text(encoding="utf-8"))
        if key not in ("decision", "balance"):
            result.pop("trials")
        assert result == data["study"][key]
    metrics = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    for method, group in data["study"]["groups"].items():
        assert group == metrics["groups"]["real/noisy/"+method]


def test_balance_threshold_sensitivity_uses_joint_trial_outcomes(data):
    study = data["study"]
    sweep = study["balance"]
    for k in sweep["protocol"]["slots"]:
        rows = [r for r in sweep["trials"] if r["slots"] == k]
        assert len(rows) == sweep["summary"][str(k)]["n"]
        for limit in (study["targets"]["near_contrast"], 12.75):
            passed = [r for r in rows if r["total"] <= study["targets"]["total"]
                      and r["near_contrast"] <= limit and r["near_contrast"] < study["flat"]]
            joint = sum(r["gaps"]["ring"]*sweep["reference_meV"]["ring"] > 0 for r in passed)
            if limit == study["targets"]["near_contrast"]:
                assert joint == sweep["summary"][str(k)]["joint"]
                assert len(passed) == sweep["summary"][str(k)]["passed"]
            elif sweep["summary"][str(k)]["local_reads"] == 36:
                assert joint == 12


def test_feedback_replay_ranks_candidates_and_conditions_on_prior_choices(data):
    e = data["evidence"]
    plans = e["plans"]
    assert len(plans) == 12
    trial = next(r for r in data["study"]["decision"]["trials"]
                 if r["method"] == "active" and r["seed"] == e["seed"])
    for plan in plans:
        i = plan["after"]//100-1
        assert plan["gap_meV"] == pytest.approx(trial["curve"][i]["gaps"]["ring"])
        allowed = None
        picks = []
        for step in plan["steps"]:
            rows = np.array(step["candidates"])
            assert step["best"] == int(rows[:, 2].argmax())
            assert np.all(rows[:,2] >= 0)
            pool = set(map(tuple,rows[:,:2]))
            if allowed is not None:
                assert pool == allowed
            winner = tuple(rows[step["best"],:2])
            picks.append(winner)
            allowed = pool - {winner}
        assert len(set(picks)) == 4
        if not i:
            later = next(p for p in plans if p["height"]==plan["height"] and p["after"]==200)
            np.testing.assert_allclose(later["paid"], plan["paid"]+plan["general"]+picks, atol=1e-10)


def test_spectroscopy_channels_and_derived_quantities(data):
    s = data["evidence"]["spectra"]
    indices = np.rint(np.array(s["z"])*100).astype(int)
    assert indices[0] == 0 and indices[-1] < 3000 and (np.diff(indices)>0).all()
    assert s["sites"] == {"Center":[10,10],"Annulus":[12,10],"Corner":[2,2]}
    for field, channel, factor in [("df",0,1), ("current",1,1000)]:
        for j, name in [(0,"center"),(2,"corner")]:
            np.testing.assert_allclose(s["dense"][field][j],
                                       np.array(data["channels"][channel][name])[indices]*factor)
    for key in ("dense", "fixed", "active"):
        assert ("current" in s[key]) == (key=="dense")
        for v in s[key].values():
            assert np.shape(v) == (3,len(indices)) and np.isfinite(v).all()
        # At 1 to 4 Å, a centered derivative of U in meV/Å gives pN.
        force = -1.602176634*np.gradient(s[key]["energy"],s["z"],axis=1)
        np.testing.assert_allclose(force[:,20:81], np.array(s[key]["force"])[:,20:81], atol=1.)


def test_grid_and_height_sensitivity_reproduces_frozen_results(data):
    d, a = data["study"]["decision"], data["evidence"]["audit"]
    assert a["offsets"][0] == [0,0] and len(a["offsets"]) == 13
    assert a["upper_A"][-1] == 30. and 5. in a["upper_A"]
    for key in ("file","score"):
        row = a[key]
        assert row["integral"][-1] == pytest.approx(row["reference"][0])
        assert row["reference"][0] > 0
        for method in d["protocol"]["methods"]:
            for n, source in [("200", d["intermediate"][method]["10"]), ("300",d["summary"][method])]:
                values = row["methods"][method][n]
                assert values["agrees"][0] == source["ring"]["sign_correct"]
                if key=="score":
                    assert values["mean"][0] == pytest.approx(source["ring"]["mean"])
                    assert values["mae"][0] == pytest.approx(source["ring"]["mae"])
