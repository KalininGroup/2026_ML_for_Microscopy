"""Make failures in replay information order, charges or image-to-mask matching observable."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor/starter/src"))

from common import VIEWS, dump, sha
from controller import CAPS, FIXED, HIGH, LOW, SE, SH, decide, fixed
from decision import fit_policy
from measure import Cached, Estimate, expand, key
from reliable_sem.core import Replay


def dummy(view: str) -> np.ndarray:
    """Different byte values for each view detect leaks through the predictor."""
    return np.full((1024, 1024), VIEWS.index(view), np.uint8)


def replay(observed: list[str], low: float = 0.3) -> Replay:
    """Expose an observation only by calling the official replay."""

    def load(roi: str, view: str) -> np.ndarray:
        """Supply the requested synthetic view and record its identity."""
        assert roi == "zero"
        observed.append(view)
        return dummy(view)

    return Replay(
        {
            "roi": "zero",
            "crop_yxhw": [0, 0, 1024, 1024],
            "views": {v: {"dwell_s": (low if v.endswith("low") else 10.0) * 1e-6} for v in VIEWS},
        },
        load,
    )


def predict(image: np.ndarray) -> Estimate:
    """Return a known constant fraction, with complementary high and low masks."""
    i = int(image[0, 0])
    output = np.zeros((3, 256, 256), np.float32)
    output[:, :, : 32 * (i + 1)] = 1
    return Estimate.from_outputs(image, output)


def rule() -> Any:
    """Create a small improving family of predictions from invented labels."""
    summary = {v: predict(dummy(v)).features for v in VIEWS}
    return fit_policy([{"truth": 0.5, "views": summary} for _ in range(8)])


@pytest.mark.parametrize("price", [0.3, 0.5])
@pytest.mark.parametrize("cap", CAPS)
def test_sequential_is_observation_limited(cap: float, price: float) -> None:
    """The predictor cannot use unopened images, even for the final estimate."""
    seen: list[str] = []
    processed: list[str] = []

    def audit(image: np.ndarray) -> Estimate:
        """Record which images reached the prediction step."""
        processed.append(VIEWS[int(image[0, 0])])
        assert seen == processed
        return predict(image)

    policy = rule()
    a = decide(replay(seen, price), audit, policy, cap)
    assert a.requested == tuple(seen)
    assert a.requested[0] == LOW
    assert a.cost_proxy / 1024**2 <= cap + price + 1e-10
    assert len(set(seen)) == len(seen)
    assert a.selected in a.requested
    assert a.fraction == predict(dummy(a.selected)).mask.mean()
    same = decide(
        replay([], price), predict, policy, cap, assigned=tuple(seen[1:]), allow_abstain=False
    )
    assert same.selected == a.selected
    assert same.accepted
    assert same.risk_pp == a.risk_pp
    if cap == 0:
        assert len(seen) == 1
        assert not a.accepted
    elif cap == 0.5:
        assert seen == [LOW, SE]
    else:
        assert seen == [LOW, SH]
        assert a.accepted


def test_reject_unauthorised_requests() -> None:
    """Repeated, unaffordable and pre-observed schedules must not be replayable."""
    policy = rule()
    for seq in ((LOW,), (SE, SE), (HIGH, "not_a_view")):
        with pytest.raises(ValueError, match="Invalid assignment"):
            decide(replay([]), predict, policy, 10.0, assigned=seq)
    with pytest.raises(ValueError, match="Schedule unaffordable"):
        decide(replay([]), predict, policy, 10.0, assigned=(HIGH, SE))
    stream = replay([])
    stream.request(SE)
    with pytest.raises(ValueError, match="fresh stream"):
        decide(stream, predict, policy)


@pytest.mark.parametrize("method", list(FIXED))
def test_fixed_endpoints(method: str) -> None:
    """Only real requested acquisitions count, including fusion and smoothing."""
    seen: list[str] = []
    result = fixed(replay(seen), predict, method)
    assert tuple(seen) == FIXED[method]
    assert result.cost_proxy / 1024**2 == pytest.approx(
        sum(0.3 if v.endswith("low") else 10.0 for v in seen)
    )
    assert result.fraction == expand(result.mask).mean()
    assert result.accepted


def test_cache_requires_pixels(tmp_path: Path) -> None:
    """Refuse a different image, changed probabilities, or a mislabeled fold."""
    root = tmp_path / "dino_pair-compact-train02"
    root.mkdir()
    raw = dummy(LOW)
    name = key(raw)
    blob = root / f"{name}.npz"
    item = predict(raw)
    item.write(blob)
    index = {
        "schema": "pixels-v1",
        "arm": "dino_pair",
        "pool": "compact",
        "fold": "02",
        "blobs": {name: sha(blob)},
    }
    dump(root / "index.json", index)
    cached = Cached(tmp_path, "dino_pair", "compact", "02")
    result = cached(raw.copy())
    assert result.features == item.features
    np.testing.assert_array_equal(result.members, item.members)
    with pytest.raises(ValueError, match="Unrecognised"):
        cached(dummy(SH))
    blob.write_bytes(b"bad")
    with pytest.raises(ValueError, match="damaged"):
        Cached(tmp_path, "dino_pair", "compact", "02")(raw)
    dump(root / "index.json", {**index, "fold": "01"})
    with pytest.raises(ValueError, match="index mismatch"):
        Cached(tmp_path, "dino_pair", "compact", "02")
