"""Check specimen identity and the source of each segmentation before scoring."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import subset
from common import DATA, read_json
from field_replay import PREDICTIONS, Dataset
from integrity import check_frames, references, verify_identity


def group() -> tuple[str, str]:
    """Run on a prepared ensemble when available, including in the compact release."""
    for arm in ("aloe_pair", "aloe_base"):
        if (PREDICTIONS / f"{arm}-compact-train01/index.json").exists():
            return arm, "compact"
    pytest.skip("No trained model present")


def test_mask_replacement_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """The correct region name cannot make a different crop a valid tracing."""
    if not (DATA / "starter/index.json").is_file():
        pytest.skip("Original data required")
    dataset = Dataset(DATA / "starter")
    refs = references(DATA, dataset)
    swapped = dataset.regions[1]["roi"]
    monkeypatch.setattr(dataset, "label", lambda _name: refs[swapped])
    with pytest.raises(ValueError, match="Scoring mask"):
        references(DATA, dataset)


def test_image_replacement_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catch the same defect for an altered input, even when it is a future view."""
    arm, pool = group()
    dataset = Dataset(DATA / "starter")
    cached = dataset.image(dataset.regions[0]["roi"], "bse_low")
    monkeypatch.setattr(dataset, "image", lambda _roi, _view: cached)
    with pytest.raises(ValueError, match="starter pixels"):
        check_frames(PREDICTIONS, dataset, arm, pool)


@pytest.fixture(scope="module")
def subset_ledger(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Rebuild the decisions from the prediction index used in this checkout."""
    arm, pool = group()
    fresh = tmp_path_factory.mktemp("subset") / "ledger"
    subset.run(DATA, PREDICTIONS, fresh, arm, pool)
    return dict(read_json(fresh / "manifest.json"))


@pytest.mark.parametrize(
    ("field", "bad", "error"),
    [
        ("training", {}, "Missing cache"),
        ("arm", "fake", "Wrong arm"),
        ("pool", "expanded", "Wrong arm"),
        ("rule", "unknown", "Wrong subset"),
    ],
)
def test_bad_provenance(subset_ledger: dict[str, Any], field: str, bad: Any, error: str) -> None:
    """A rule or training-set rename invalidates the run."""
    arm, pool = group()
    manifest = subset_ledger
    verify_identity(manifest, arm, pool, "subset", PREDICTIONS)
    with pytest.raises(ValueError, match=error):
        verify_identity({**manifest, field: bad}, arm, pool, "subset", PREDICTIONS)
