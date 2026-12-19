import numpy as np
import pandas as pd
import pytest
from extended.transfer.run import calculate, grid
from extended.transfer.sizes import describe, paired


def test_gapped_labels_and_frame():
    ids = np.ones((5, 5), dtype=int)
    ids[1:4, 1:4] = 99
    s = describe(ids)
    assert s["interior"] == pytest.approx(6 / np.sqrt(np.pi))
    assert s["D50"] == pytest.approx(7 / np.sqrt(np.pi))
    assert s["RMS"] == pytest.approx(np.sqrt(50 / np.pi))
    assert s["border_pct"] == 50
    assert np.isnan(describe(np.ones((3, 3), dtype=int))["interior"])


@pytest.mark.parametrize(
    "bad", [np.array([[0, 1]]), np.ones((2, 2, 2)), np.array([[1.1]])]
)
def test_incomplete_labels(bad):
    with pytest.raises(ValueError):
        describe(bad)


def test_matched_control_and_measurements():
    image = np.random.default_rng(117).integers(0, 256, (64, 64), dtype=np.uint8)
    nominal, kept, raw, edge, freq, flags, legacy, zero, metrics = calculate(image)
    assert len(metrics) == len(grid) == 9
    assert len(raw) == len(np.unique(zero)) >= len(kept) == len(np.unique(nominal))
    assert metrics["combination"][2] == 1
    assert np.all((freq >= 0) & (freq <= 1))
    records = []
    for name, (n, k, iou, sizes) in metrics.items():
        sigma, depth, distance = grid[name]
        records.append(
            dict(
                image="test",
                setting=name,
                sigma=sigma,
                depth=depth,
                distance=distance,
                raw=n,
                regions=k,
                **sizes,
            )
        )
    frame = pd.DataFrame(records)
    change = paired(frame)
    assert change.D50_6minus0.iloc[0] == pytest.approx(
        describe(nominal)["D50"] - describe(zero)["D50"]
    )
    with pytest.raises(ValueError):
        paired(frame[frame.setting != "combination"])
    frame.loc[frame.setting == "combination", "depth"] = 0.25
    with pytest.raises(ValueError):
        paired(frame)
