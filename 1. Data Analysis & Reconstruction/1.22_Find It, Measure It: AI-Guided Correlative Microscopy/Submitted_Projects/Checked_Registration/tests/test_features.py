import numpy as np
import pytest

from corrscope import features
from corrscope.features import Criterion

pytestmark = pytest.mark.smoke


def scene(seed=0):
    rng = np.random.default_rng(seed)
    cu = rng.normal(scale=0.2, size=(120, 120))
    relief = rng.normal(scale=0.2, size=(120, 120))
    cu[20:40, 20:40] += 3    # A: Cu-rich and rough
    relief[20:40, 20:40] += 3
    cu[70:90, 70:90] += 3    # B: Cu-rich but flat
    relief[60:110, 10:30] += 3  # C: rough, no Cu
    return {"eds_cu": cu, "relief": relief}


def test_request_is_parsed_and_only_the_region_meeting_both_criteria_is_found():
    ch = scene()
    criteria = features.parse_request("Cu-rich regions with notable relief", list(ch))
    assert criteria == [Criterion("eds_cu", 1), Criterion("relief", 1)]
    regions = features.find_regions(ch, criteria, pixel_um=0.1, frame={"relief": "afm"}, registration_px={"afm": 1.0})
    assert len(regions) == 1
    r = regions[0]
    assert 25 < r["centre_row_col"][0] < 35 and 25 < r["centre_row_col"][1] < 35
    assert r["limits"]["score_when_relief_moves_by_1px"]["still_above_threshold"] == 8
    assert r["confidence"] == "medium" and r["why_not_high"] == ["no independent channel available"]
    ch["bsd_relief"] = ch["relief"] + 0.0   # a second channel that sees the same relief
    confirmed = features.find_regions(ch, criteria, pixel_um=0.1, supporting={"bsd_relief": ("relief", 1)})
    assert confirmed[0]["confidence"] == "high" and confirmed[0]["evidence"]["bsd_relief"]["verdict"] == "supports"
    assert features.parse_request("Cu-poor and flat", list(ch)) == [Criterion("eds_cu", -1), Criterion("relief", -1)]


def test_missing_channel_disagreeing_support_and_noise_lower_the_confidence():
    ch = scene()
    ch["bsd_sum"] = -ch["eds_cu"]                     # a channel that should follow Cu but does the opposite
    ch["sigma"] = np.full((120, 120), 50.0)            # counting error far larger than the contrast
    ch["relief"][:, 60:] = np.nan                      # no AFM on the right half
    criteria = [Criterion("eds_cu", 1)]
    regions = features.find_regions(ch, criteria, pixel_um=0.1, supporting={"bsd_sum": ("eds_cu", 1), "relief": ("eds_cu", 1)},
                                    noise={"eds_cu": "sigma"})
    assert len(regions) == 2
    by_col = sorted(regions, key=lambda r: r["centre_row_col"][1])
    assert by_col[0]["evidence"]["bsd_sum"]["verdict"] == "disagrees" and by_col[0]["confidence"] == "low"
    assert by_col[1]["evidence"]["relief"]["verdict"] == "missing"
    assert by_col[0]["limits"]["counting_noise_eds_cu"]["signal_to_noise"] < 3
    assert features.find_regions(ch, [], pixel_um=0.1) == []
    sparse = np.zeros((50, 50))
    sparse[10:14, 10:14] = 1.0   # more than half the pixels are equal: the MAD is zero
    assert np.isfinite(features.robust_z(sparse)).all() and features.robust_z(sparse).max() < 100
