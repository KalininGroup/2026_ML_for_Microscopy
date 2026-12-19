"""An observation can run without opening any unrequested test image or withheld label."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import numpy as np
import pytest
from common import DATA, PAPER, read_csv, read_json
from field_replay import PREDICTIONS, Dataset
from observe import check_starter, decide_region, run

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("pool", ["compact", "expanded"])
def test_observation_access(pool: str) -> None:
    """Compare every first-stage decision to the archived full-ledger scores."""
    check_starter()
    source = read_csv(PAPER / f"study/results-v2/aloe_pair-{pool}/roi_results.csv")
    targets = [r for r in source if r["policy"] == "select_10.5"]
    assert len(targets) == 12
    accessed: list[str] = []

    class Guard(Dataset):
        def label(self, roi: str) -> np.ndarray:
            """Allow calibration labels only on permitted fields."""
            assert not roi.startswith(row["specimen"] + "_")
            return super().label(roi)

        def image(self, roi: str, view: str) -> np.ndarray:
            """Record each image requested for calibration and measurement."""
            if roi.startswith(row["specimen"] + "_"):
                assert roi == row["roi"]
                assert view == row["requested"].split(";")[len(accessed)]
                accessed.append(view)
            return super().image(roi, view)

    data = Guard(DATA / "starter")
    for row in targets:
        accessed.clear()
        report, record = decide_region(data, row["roi"], pool, "select", 10.5, PREDICTIONS)
        assert accessed == row["requested"].split(";")
        assert report.accepted == (row["accepted"] == "True")
        assert record["mask"] == row["mask"]
        assert record["risk_pp"] == float(row["risk_pp"])
        assert record["cost_proxy"] == float(row["cost_proxy"])
        assert (record["issued_fraction"] is None) == (not report.accepted)


def test_seal_before_optional_reveal(tmp_path: Path) -> None:
    """Require a written candidate even if all later reference access fails."""
    root = tmp_path / "field"

    class Recording(Dataset):
        def label(self, roi: str) -> np.ndarray:
            """Require a saved decision before revealing the tracing."""
            assert (root / "decision.json").is_file()
            assert (root / "candidate.npy").is_file()
            return super().label(roi)

    data = Recording(DATA / "starter")
    rec = run(
        data, "AsCast_Overview_Nital", "compact", "fuse_low", 10.5, PREDICTIONS, root, reveal=True
    )
    mask = np.load(root / "candidate.npy")
    assert mask.shape == (1024, 1024)
    assert mask.mean() == rec["issued_fraction"]
    digest = hashlib.sha256((root / "decision.json").read_bytes()).hexdigest()
    assert digest == read_json(root / "evaluation.json")["decision_sha256"]
    assert rec["requested"] == ["bse_low", "se_low"]
    with pytest.raises(ValueError, match="new output"):
        run(data, "AsCast_Overview_Nital", "compact", "low", 10.5, PREDICTIONS, root)
