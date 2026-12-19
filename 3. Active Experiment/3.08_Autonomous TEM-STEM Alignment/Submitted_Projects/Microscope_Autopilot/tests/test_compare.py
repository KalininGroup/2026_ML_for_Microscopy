"""Offline test for the routed-vs-pinned comparison: fake client, mock board."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submissions"))

from autopilot.evals.compare import compare, render  # noqa: E402
from test_foundry import FakeFoundryClient  # noqa: E402


def test_compare_three_conditions_on_mock_board(tmp_path):
    client = FakeFoundryClient()
    rows = compare(
        "mock", [1, 2], out_root=tmp_path / "evals", n_strategies=2, n_candidates=1,
        rounds=1, client=client,
        conditions={"auto": None, "pinned-small": "fake-small", "pinned-large": "fake-large"},
    )
    assert len(rows) == 3
    by = {r["condition"]: r for r in rows}
    assert by["auto"]["best_mean_score"] > 80 and by["auto"]["model_calls"] >= 2
    # pinned conditions requested the pinned id (the fake client echoes every call's model)
    pinned_models = {c["model"] for c in client.calls}
    assert "fake-small" in pinned_models and "fake-large" in pinned_models and "auto" in pinned_models
    # ledgers exist and the table renders with a row per condition
    for r in rows:
        assert Path(r["ledger"]).exists()
        assert Path(r["leaderboard_json"]).exists()
    table = render(rows)
    assert table.count("\n") == 4  # header, separator, 3 rows
    assert "pinned-small" in table and "not priced" in table
