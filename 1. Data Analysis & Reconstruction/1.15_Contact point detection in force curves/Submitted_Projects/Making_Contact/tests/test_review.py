# Author: William W. Hyatt II

"""Check the curves and predictions in the offline report."""

import json
from io import StringIO

import pytest

from afm_contact.review import write_report


def curve(trace=1, gap=10):
    """Create a retraction curve with a set gap between the two model predictions."""
    return dict(trace_id=trace, curve_id=trace, force=[abs(i-130)/20 for i in range(306)],
                x=[600-2*i for i in range(306)], xgb=131, cnn=135,
                pretrained=131+gap, adaptive_point=133, method="xgb", predicted_point=131,
                gap_samples=gap, review=gap > 10)


def render(frame):
    """Build the report and read back the curves it contains."""
    stream = StringIO()
    write_report(stream, frame)
    page = stream.getvalue()
    payload = page.split('<script type="application/json" id="curves">')[1].split("</script>")[0]
    return page, json.loads(payload)


def test_report_ranks_ties_stably_and_preserves_numbers():
    """Check that sorting preserves the measurements and the order of curves with equal gaps."""
    rows = [curve(9), dict(curve(3, 11), method="adaptive", predicted_point=133, x=None),
            curve(5), curve(1, 1)]
    page, data = render(rows)
    assert [d["trace_id"] for d in data] == [3, 9, 5, 1]
    assert [d["review"] for d in data] == [True, False, False, False]
    assert data[0]["x"] is None
    assert data[0]["prediction"]["method"] == "adaptive"
    assert data[0]["prediction"]["predicted_point"] == "133"
    assert data[0]["prediction"]["predicted_x_nm"] == ""
    assert data[0][data[0]["method"]] == 133
    assert data[1][data[1]["method"]] == 131
    assert data[1]["force"] == rows[0]["force"]
    assert data[1]["x"] == rows[0]["x"]
    assert "<script src=" not in page


def test_report_does_not_interpret_identifiers_or_include_unrequested_fields():
    """Check that the report treats curve IDs as text and leaves out extra fields."""
    unsafe = '</script><script>alert("X")</script>&\u2028μ'
    page, data = render([dict(curve(), curve_id=unsafe, source="private_name"),
                         dict(curve(2), curve_id=2**60+1)])
    assert data[0]["curve_id"] == unsafe and data[1]["curve_id"] == str(2**60+1)
    assert page.count("</script>") == 2 and "<script>alert" not in page
    assert data[1]["prediction"]["curve_id"] == str(2**60+1)
    assert "private_name" not in page


@pytest.mark.parametrize("change", [
    {"force": [1.0]}, {"x": []}, {"cnn": 307}, {"cnn": 0}, {"predicted_point": 151},
    {"gap_samples": 11}, {"review": True}, {"method": "bad"}, {"force": [float("nan")]*306},
    {"trace_id": 0}, {"trace_id": 2**53}, {"trace_id": True}, {"trace_id": 1.2},
    {"prediction": {"trace_id": "2", "curve_id": "1", "predicted_point": "131"}},
])
def test_reject_inconsistent_inputs_before_writing(change):
    """Check that invalid curve data stops the report before anything is written."""
    stream = StringIO()
    with pytest.raises(ValueError):
        write_report(stream, [dict(curve(), **change)])
    assert stream.getvalue() == ""


def test_report_requires_unique_trace_ids():
    """Check that the report has at least one curve and no duplicate trace IDs."""
    for rows in ([], [curve(), curve()]):
        with pytest.raises(ValueError):
            write_report(StringIO(), rows)


def test_standard_uses_only_gap_and_accepts_legacy_rows():
    """Check that standard review uses only the gap between model predictions."""
    page, data = render([curve(1, 11), dict(curve(2), xgb_width=29, review_policy="standard")])
    assert [r["review_policy"] for r in data] == ["standard", "standard"]
    assert [r["review_reason"] for r in data] == ["gap", "none"]
    assert [r["review"] for r in data] == [True, False]
    assert data[0]["xgb_width"] is None
    assert "Export final CSV" in page


def test_strict_prioritizes_flagged_curves_then_gap_preserving_ties():
    """Check that strict review lists flagged curves first, starting with the largest gaps."""
    rows = [
        dict(curve(1, 10), xgb_width=10),
        dict(curve(3, 1), xgb_width=11, review=True, review_reason="width"),
        dict(curve(2, 11), xgb_width=10),
        dict(curve(4, 11), xgb_width=11),
        dict(curve(5, 0), xgb_width=19, review=True),
    ]
    page, data = render([dict(row, review_policy="strict") for row in rows])
    assert [r["trace_id"] for r in data] == [2, 4, 3, 5, 1]
    assert [r["review_reason"] for r in data] == ["gap", "gap+width", "width", "width", "none"]
    assert [r["review"] for r in data] == [True, True, True, True, False]
    assert [r["xgb_width"] for r in data] == [10, 11, 11, 19, 10]
    assert "Export final CSV" in page


@pytest.mark.parametrize("change", [
    {}, {"xgb_width": 10.5}, {"xgb_width": -1}, {"xgb_width": 11},
    {"xgb_width": 11, "review": True, "review_reason": "gap"},
    {"xgb_width": 10, "review_policy": "invalid"},
])
def test_report_rejects_inconsistent_routing(change):
    """Check that each review flag and reason match the selected policy."""
    row = dict(curve(), review_policy="strict")
    row.update(change)
    with pytest.raises(ValueError):
        render([row])


def test_report_rejects_mixed_policies():
    """Check that all curves in a report use the same review policy."""
    with pytest.raises(ValueError, match="one review policy"):
        render([curve(), dict(curve(2), review_policy="strict", xgb_width=10)])
