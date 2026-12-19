"""Tests that need no simulator: the measuring tools on data with known answers, the formulas, and the referee's own rules."""
import json
from pathlib import Path
import numpy as np
import pytest
from twin_referee import measure as M, physics as P
from twin_referee.laws import LAWS
from twin_referee.referee import Ledger, Referee, out_of_scope, verdict

rng = np.random.default_rng(0)


def spots(scale):
    """A diffraction pattern with spots of known strength on a smooth background."""
    n = 256
    y, x = np.mgrid[:n, :n]
    p = 50 * np.exp(-np.hypot(y - 127.5, x - 127.5) / 60)
    for i, (dy, dx) in enumerate(((50, 0), (0, 50), (-50, 0), (0, -50), (50, 50), (-50, -50))):
        p = p + scale[i % len(scale)] * 1000 * np.exp(-((y - 127.5 - dy) ** 2 + (x - 127.5 - dx) ** 2) / (2 * 1.3**2))
    return p


def test_formulas_match_textbook_values():
    assert [round(100 * P.wavelength(k), 2) for k in (80, 200, 300)] == [4.18, 2.51, 1.97]
    assert P.knock_on_barn(80) == 0 and 10 < P.knock_on_barn(200) < 20
    assert P.debye_waller(0.0, 293, 1000) == 1 and P.debye_waller(0.5, 293, 1000) < 1
    assert 90 < P.malis_mfp(200, 14, 20) < 130


def test_spot_ratio_is_right_to_one_percent():
    a, b = spots([1.0]), spots([0.8])
    s = [q for q in M.find_spots(a, 0.005, 0.2, 0.45) if M.spot_sum(a, q[0], q[1]) > 1000]      # the rest is background
    assert len(s) == 6
    r = sum(M.spot_sum(b, i, j) for i, j, _ in s) / sum(M.spot_sum(a, i, j) for i, j, _ in s)
    assert r == pytest.approx(0.8, abs=0.01)


def test_noise_follows_poisson():
    clean = 1 + 0.2 * np.sin(np.arange(224) / 5)[None, :] * np.ones((224, 1))
    for n in (4, 100):
        a, b = rng.poisson(clean * n) / n, rng.poisson(clean * n) / n
        assert M.repeat_noise(a, b) == pytest.approx(1 / np.sqrt(n), rel=0.03)


@pytest.mark.parametrize("df,kV,Cs", [(1500, 200, 0.0), (2000, 300, 1.2e7), (1000, 80, 0.0)])
def test_thon_rings_give_back_the_defocus(df, kV, Cs):
    n, px, lam = 256, 0.9, P.wavelength(kV)
    k = np.fft.fftfreq(n, px)
    k2 = k[:, None] ** 2 + k[None, :] ** 2
    chi = np.pi * lam * -df * k2 + 0.5 * np.pi * Cs * lam**3 * k2**2
    im = 1 + np.fft.ifft2(np.fft.fft2(rng.normal(0, 0.05, (n, n))) * 2 * np.sin(chi)).real
    z, match = M.fit_defocus(im, px, lam, Cs)
    assert z == pytest.approx(df, rel=0.03) and match > 0.5


def test_probe_blur_grows_with_energy_spread():
    c = [P.lattice_contrast(P.probe(80, 30, 0, 0, P.focal_spread(80, 3, dE)), 0.36) for dE in (0.3, 1, 3)]
    assert c[0] > c[1] > c[2]


def test_verdict_needs_the_whole_error_range_outside():
    assert verdict(1.0, 0.1, (0.5, 2)) == "holds"
    assert verdict(0.2, 0.1, (0.5, 2)) == "BROKEN"
    assert verdict(0.45, 0.1, (0.5, 2)) == "undecided"
    assert verdict(float("nan"), 0.1, (0.5, 2)) == "could not measure"


def test_every_standard_experiment_is_in_scope():
    for law in LAWS.values():
        assert len(law.panel) >= 2 and law.cites
        for s in law.panel:
            assert out_of_scope(law, s) is None, (law.id, s)


def test_thick_crystals_are_refused_for_the_heating_law():
    assert "valid" in out_of_scope(LAWS["heating"], dict(specimen="sto", thickness_nm=80, kV=200, T_hot=1000))




def test_a_changed_log_shows(tmp_path):
    log = Ledger(tmp_path / "a.jsonl")
    for i in range(3):
        log.add("look", settings={"i": i})
    assert log.intact() and Ledger(tmp_path / "a.jsonl").intact()
    rows = (tmp_path / "a.jsonl").read_text().splitlines()
    r = json.loads(rows[1])
    r["settings"] = {"i": 99}
    (tmp_path / "a.jsonl").write_text("\n".join([rows[0], json.dumps(r), rows[2]]) + "\n")
    assert not Ledger(tmp_path / "a.jsonl").intact()
    (tmp_path / "a.jsonl").write_text("\n".join([rows[0], rows[2]]) + "\n")
    assert not Ledger(tmp_path / "a.jsonl").intact()


def test_one_broken_experiment_is_not_enough(tmp_path, monkeypatch):
    import twin_referee.referee as R
    from dataclasses import replace
    fake = replace(LAWS["damage_threshold"], run=lambda tem, mode, dose: dict(value=1.0, err=0.01, measured="", expected=""))
    monkeypatch.setitem(R.LAWS, "damage_threshold", fake)
    ref = Referee(None, Ledger(tmp_path / "b.jsonl"), budget=2)
    one = ref.propose("damage_threshold", dict(mode="tem", dose=4000), "first look")
    assert ref.run(one["proposal"])["verdict"] == "BROKEN" and ref.summary()["damage_threshold"] == "broken once"
    assert "refused" in ref.run(one["proposal"])
    two = ref.propose("damage_threshold", dict(mode="stem", dose=4000), "confirm")
    ref.run(two["proposal"])
    assert ref.summary()["damage_threshold"] == "BROKEN"
    three = ref.propose("damage_threshold", dict(mode="stem", dose=5000), "over budget")
    assert "budget" in ref.run(three["proposal"])["refused"]


def test_the_chatbot_record_matches_the_page_data():
    """docs/court/record.js and proxy/lib/record.js, which Claude answers from, must be rebuilt whenever the page's data changes."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_record", Path(__file__).resolve().parent.parent / "scripts" / "make_record.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    files, entries = mod.build()
    for path, text in files.items():
        assert path.read_text() == text, f"{path.name} is out of date: run python scripts/make_record.py"
    assert len({e["id"] for e in entries}) == len(entries)
