"""Warm start from recorded settings: off by default, one write when the recorded knobs are right, normal align otherwise."""

from microscopy import align, challenges, config, recorded
from microscopy.instrument.fake import FakeInstrument

CID = "um-lens-diameter"


def _fresh():
    inst = FakeInstrument.for_challenge(CID, 1, scored=True)
    inst.ledger = type(inst.ledger)(sink=inst.ledger.sink)
    return inst


def test_off_by_default():
    assert config.USE_RECORDED_SETTINGS is False
    assert recorded.settings(CID) is None


def test_table_covers_all_challenges(monkeypatch):
    monkeypatch.setattr(config, "USE_RECORDED_SETTINGS", True)
    for cid in challenges.challenge_ids():
        s = recorded.settings(cid)
        assert s is not None and set(s["column"]) == {"gtX", "gtY", "gsX", "gsY", "apX", "apY", "scX", "scY"}
        assert all(abs(v) <= 1 for v in s["column"].values())


def test_right_knobs_take_one_write(monkeypatch):
    cold = _fresh()
    align.solve(cold, challenges.briefing(CID))
    found = {k: cold.s.c[k] for k in ("gtX", "gtY", "gsX", "gsY", "apX", "apY", "scX", "scY")}
    monkeypatch.setattr(recorded, "settings", lambda cid: {"column": found})
    warm = _fresh()
    res = align.solve(warm, challenges.briefing(CID))
    assert warm.ledger.writes == 1 < cold.ledger.writes
    assert res.debug["panel"]["gun_pct"] >= 98


def test_wrong_knobs_fall_back_to_aligning(monkeypatch):
    wrong = dict.fromkeys(("gtX", "gtY", "gsX", "gsY", "apX", "apY", "scX", "scY"), 0.3)
    monkeypatch.setattr(recorded, "settings", lambda cid: {"column": wrong})
    inst = _fresh()
    res = align.solve(inst, challenges.briefing(CID))
    assert inst.ledger.writes > 1
    assert res.debug["panel"]["gun_pct"] >= 98


def test_only_verified_targets_are_reused(monkeypatch):
    from microscopy import locate

    monkeypatch.setattr(config, "USE_RECORDED_SETTINGS", True)
    assert locate._recorded_target("um-lens-diameter").keys() == {"x", "y", "focus"}
    assert locate._recorded_target("um-pic-spiral-pitch") is None  # that run went to the wrong structure
    monkeypatch.setattr(config, "USE_RECORDED_SETTINGS", False)
    assert locate._recorded_target("um-lens-diameter") is None
