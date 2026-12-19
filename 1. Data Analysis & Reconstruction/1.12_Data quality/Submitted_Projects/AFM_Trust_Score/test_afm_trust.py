import h5py
import numpy as np
import pytest

from afm_trust import load_nhf, score
from claude_judge import Diagnosis, Judge, blind_set
from simulate import scan, surface


def test_noise_is_rejected_and_surface_accepted():
    g = np.random.default_rng(0)
    assert score(g.standard_normal((256, 256)), g.standard_normal((256, 256)))["score"] < 5
    assert score(*scan(surface(rng=0), rng=20))["score"] > 90


def test_noise_and_roughness_are_measured():
    z = surface(rms=0.15, corr_px=10, rng=1)
    r = score(*scan(z, noise=0.15, rng=21))
    assert r["noise_rms"] == pytest.approx(0.15, rel=0.05)
    assert r["signal_rms"] == pytest.approx(score(*scan(z, noise=0, rng=21))["signal_rms"], rel=0.05)


def test_units_and_mirroring_do_not_matter():
    f, b = scan(surface(rng=2), rng=22)
    assert score(f * 1e-9, b * 1e-9)["score"] == pytest.approx(score(f, b)["score"])
    r = score(f, b[:, ::-1])
    assert r["mirrored"] and r["score"] == pytest.approx(score(f, b)["score"], abs=1)


def test_missing_lines_lower_the_score():
    f, b = scan(surface(rng=3), rng=23)
    full = score(f, b)["score"]
    f[200:] = np.nan
    assert score(f, b)["score"] < full
    with pytest.raises(ValueError):
        score(np.full((64, 64), np.nan), np.zeros((64, 64)))


def write_nhf(path, f, b):
    """Minimal version-2 file with the layout NSFopen expects."""
    with h5py.File(path, "w") as h:
        h.attrs["nsf_file_version_major"], h.attrs["nsf_file_version_minor"] = 2, 0
        m = h.create_group("group_0000")
        m.attrs.update(group_type="image_line_based", measurement_name="Image",
                       rect_axis_size=f.shape, rect_axis_range=(5e-7, 5e-7))
        for i, (name, z) in enumerate((("Forward", f), ("Backward", b))):
            s = m.create_group(f"subgroup_{i:04d}")
            s.attrs["segment_name"] = name
            lo, hi = z.min() * 1e-9, z.max() * 1e-9
            raw = np.round((z * 1e-9 - lo) / (hi - lo) * (2 ** 32 - 2)).astype("u4")
            d = s.create_dataset("dataset_0000", data=raw.ravel(), fillvalue=2 ** 32 - 1)
            d.attrs.update(signal_name="Z-Axis", signal_calibration_min=lo, signal_calibration_max=hi,
                           signal_calibration_unit="meter (m)")


def test_reads_nhf(tmp_path):
    f, b = scan(surface(128, rng=4), rng=24)
    write_nhf(tmp_path / "Bob_A_1.nhf", f, b)
    s = load_nhf(tmp_path / "Bob_A_1.nhf")
    assert (s["name"], s["unit"], s["channel"]) == ("Bob_A_1", "nm", "Z-Axis")
    assert s["pixel_nm"] == pytest.approx(500 / 128)
    np.testing.assert_allclose(s["forward"], f, atol=1e-6)
    np.testing.assert_allclose(s["backward"], b, atol=1e-6)


class FakeClient:
    """Stands in for the API: returns a fixed answer and records the request."""
    def __init__(self):
        self.messages, self.calls = self, []

    def parse(self, **kw):
        self.calls.append(kw)
        u = type("U", (), {"input_tokens": 2000, "output_tokens": 300})
        d = Diagnosis(main_problem="noise", confidence="high", evidence="e", next_action="a", usable_for_roughness=False)
        return type("M", (), {"usage": u, "parsed_output": d, "stop_reason": "end_turn"})


def test_judge_caches_and_does_not_leak_the_score(tmp_path):
    c = FakeClient()
    j = Judge(client=c, cache=tmp_path / "c.json")
    rs = [r for _, r in blind_set(1)][:2]
    assert [d["main_problem"] for d in j.look_many(rs)] == ["noise"] * 2
    assert j.cost == pytest.approx(0.028)
    Judge(client=c, cache=tmp_path / "c.json").look_many(rs)
    assert len(c.calls) == 2
    text = c.calls[0]["messages"][0]["content"][1]["text"]
    assert "score" not in text.lower() and not any(ch.isdigit() for ch in text)


def test_agent_runs_within_limits():
    from agent import GAIN, SPEED, NextScan, compare

    class Operator(FakeClient):
        def parse(self, **kw):
            m = super().parse(**kw)
            m.parsed_output = NextScan(diagnosis="d", reason="r", speed=999, gain=-1)
            return m
    j = Judge(client=Operator(), cache="/dev/null/none")
    j.save = lambda: None
    duel, log, errors = compare(j, seeds=[0], budget=6)
    assert not errors and len(duel) == 1 and len(log) == 6
    assert log.speed.iloc[-1] == SPEED[1] and log.gain.iloc[-1] == GAIN[0]


def test_tip_check_separates_blunt_tip_from_slow_feedback_and_noise():
    from afm_trust import tip_check
    from experiments import worn_tip
    z = surface(384, rms=0.17, corr_px=8, rng=5)
    ref = score(*scan(z, noise=0.05, rng=25))
    assert tip_check(score(*worn_tip(ref, 1.0, 100)), ref)["verdict"] == "tip may be blunter"
    assert tip_check(score(*scan(z, noise=0.05, slow_feedback=6, rng=26)), ref)["verdict"] == "feedback too slow"
    assert tip_check(score(*scan(z, noise=0.15, line_jumps=0.1, rng=27)), ref)["verdict"] == "no widening"


def test_blunt_matches_direct_dilation():
    from scipy.ndimage import grey_dilation
    from experiments import blunt
    z = surface(64, rng=6)
    h = int(np.ceil(np.sqrt(2 * 50 * np.ptp(z)) / 1.0))
    y, x = np.mgrid[-h:h + 1, -h:h + 1]
    np.testing.assert_allclose(blunt(z, 1.0, 50), grey_dilation(z, structure=-(x ** 2 + y ** 2) / 100))
