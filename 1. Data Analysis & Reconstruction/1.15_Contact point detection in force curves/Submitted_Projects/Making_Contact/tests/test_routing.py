# Author: William W. Hyatt II

"""Test which curves get flagged for review."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import afm_contact
from afm_contact import inference as api
from afm_contact import report_data
from afm_contact.curves import read_csv
from afm_contact.routing import classify


EXAMPLE = Path(__file__).resolve().parents[1]/"examples"/"retractions.csv"


def test_ten_passes_but_eleven_triggers_review():
    """Check that strict review flags a gap or width above ten samples."""
    gap = np.array([10, 11, 10, 11, 0])
    width = np.array([10, 10, 11, 11, 90])
    review, reasons = classify(gap, width, "strict")
    assert review.tolist() == [False, True, True, True, True]
    assert reasons.tolist() == ["none", "gap", "width", "gap+width", "width"]
    assert classify(gap, width)[0].tolist() == [False, True, False, True, False]
    for i in range(len(gap)):
        assert classify(gap[i], width[i], "strict") == (review[i], reasons[i])
    for invalid in (None, -1, np.nan, [20], True):
        with pytest.raises(ValueError):
            classify(9, invalid, "strict")
    with pytest.raises(ValueError):
        afm_contact.predictor(review_policy="unsupported")


@pytest.mark.parametrize("method", ["xgb", "adaptive"])
def test_strict_api_changes_routing_only(method):
    """Check that strict review changes the flags and keeps the same contact points."""
    force = read_csv(EXAMPLE).force
    base = afm_contact.predictor(method=method)(force)
    strict = afm_contact.predictor(method=method, review_policy="strict")(force)
    pd.testing.assert_frame_equal(base.drop(columns="review"),
                                  strict[base.columns].drop(columns="review"))
    assert base.index[base.review].tolist() == [4, 5]
    assert strict.review.equals(base.review | (base.xgb_width > 10))
    assert strict.automatic.equals(~strict.review)
    assert strict.review_policy.eq("strict").all()
    assert strict.review_reason.tolist() == ["none", "width", "none", "width", "gap+width", "gap"]
    assert not strict.loc[strict.automatic, "switch"].any()


def test_default_strict_paths_and_report_are_consistent(tmp_path):
    """Compare the flagged and automatic curves in the CSVs with the review report."""
    out, report = tmp_path/"scan.1.csv", tmp_path/"review.html"
    api.main([str(EXAMPLE), "--out", str(out), "--method", "adaptive", "--review-policy",
              "strict", "--report", str(report), "--batch-size", "1"])
    calls = pd.read_csv(out)
    automatic = pd.read_csv(tmp_path/"scan.1_automatic.csv")
    review = pd.read_csv(tmp_path/"scan.1_review.csv")
    assert automatic.curve_id.tolist() == [1, 3]
    assert review.curve_id.tolist() == [2, 4, 5, 6]
    combined = pd.concat([automatic, review]).sort_values("trace_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(calls, combined)
    page = report.read_text(encoding="utf-8")
    payload = json.loads(page.split('<script type="application/json" id="curves">')[1].split("</script>")[0])
    assert [r["trace_id"] for r in payload if r["review"]] == [6, 5, 4, 2]
    for r in payload:
        source = calls.iloc[r["trace_id"]-1]
        for field in ["review", "review_policy", "review_reason", "xgb_width", "gap_samples"]:
            assert r[field] == source[field]


@pytest.mark.parametrize("idx", [[0, 2], [1, 3, 4, 5]])
def test_custom_paths_emit_headers_for_empty_partitions(tmp_path, idx):
    """Check that an empty output CSV still has column headers."""
    source, full = tmp_path/"source.npy", tmp_path/"full.csv"
    automatic, review = tmp_path/"a"/"pass.csv", tmp_path/"b"/"inspect.csv"
    np.save(source, read_csv(EXAMPLE).force[idx])
    api.main([str(source), "--out", str(full), "--review-policy", "strict",
              "--automatic-out", str(automatic), "--review-out", str(review)])
    auto, queue = pd.read_csv(automatic), pd.read_csv(review)
    assert list(auto) == list(queue) == list(pd.read_csv(full))
    assert (len(auto), len(queue)) == ((2, 0) if idx[0] == 0 else (0, 4))
    assert not (tmp_path/"full_automatic.csv").exists()
    assert not (tmp_path/"full_review.csv").exists()


def test_safe_split_output_on_conflict_and_late_failure(tmp_path):
    """Check that a failed run keeps existing files and removes partial results."""
    out, source = tmp_path/"out.csv", tmp_path/"input.npy"
    existing = tmp_path/"out_review.csv"
    existing.write_text("keep me")
    np.save(source, np.vstack((read_csv(EXAMPLE).force, np.ones(306))))
    opts = [str(source), "--out", str(out), "--review-policy", "strict", "--batch-size", "3"]
    for extra in ([], ["--automatic-out", str(out), "--review-out", str(tmp_path/"manual.csv")],
                  ["--review-out", str(tmp_path/"manual.csv")]):
        with pytest.raises(SystemExit):
            api.main(opts + extra)
        assert existing.read_text() == "keep me"
        assert set(tmp_path.iterdir()) == {source, existing}


@pytest.mark.parametrize("page_size,counts,flagged", [(2, [2, 2, 2], [1, 1, 2]), (4, [4, 2], [2, 2])])
def test_large_report_includes_verifiable_pages_in_prediction_order(tmp_path, monkeypatch, page_size,
                                                                    counts, flagged):
    """Check each block of curves against its checksum and the original predictions."""
    monkeypatch.setattr(report_data, "INLINE_LIMIT", 4)
    monkeypatch.setattr(report_data, "PAGE_SIZE", page_size)
    out, report = tmp_path/"full.csv", tmp_path/"review.html"
    api.main([str(EXAMPLE), "--out", str(out), "--report", str(report), "--review-policy",
              "strict", "--method", "adaptive", "--batch-size", "3"])
    html = report.read_text(encoding="utf-8")
    scan = json.loads(html.split("const scan = ", 1)[1].split(";", 1)[0])
    assert scan["filename"] == "review.html.afmdata"
    assert '<script type="application/json" id="curves">[]</script>' in html
    assert [p["count"] for p in scan["pages"]] == counts
    assert [p["flagged"] for p in scan["pages"]] == flagged
    rows = []
    with (tmp_path/scan["filename"]).open("rb") as binary:
        for page in scan["pages"]:
            assert binary.tell() == page["offset"]
            block = binary.read(page["size"])
            assert hashlib.sha256(block).hexdigest() == page["sha256"]
            rows.extend(json.loads(gzip.decompress(block)))
        assert not binary.read()
    assert [r["trace_id"] for r in rows] == list(range(1, 7))
    assert [r["review_reason"] for r in rows] == ["none", "width", "none", "width", "gap+width", "gap"]
    np.testing.assert_array_equal([r["force"] for r in rows], read_csv(EXAMPLE).force)
    np.testing.assert_array_equal([r["x"] for r in rows], read_csv(EXAMPLE).x)
    with out.open(encoding="utf-8", newline="") as csvfile:
        assert [r["prediction"] for r in rows] == list(csv.DictReader(csvfile))


def test_large_report_collisions_and_late_failure_preserve_data(tmp_path, monkeypatch):
    """Check that a failed report keeps existing scan data and removes incomplete files."""
    monkeypatch.setattr(report_data, "INLINE_LIMIT", 2)
    monkeypatch.setattr(report_data, "PAGE_SIZE", 2)
    out, source = tmp_path/"calls.csv", tmp_path/"input.npy"
    report, companion = tmp_path/"review.html", tmp_path/"review.html.afmdata"
    np.save(source, np.vstack([read_csv(EXAMPLE).force[:3], np.ones(306)]))
    args = [str(source), "--out", str(out), "--report", str(report), "--batch-size", "3",
            "--review-policy", "strict"]
    companion.write_bytes(b"preserve")
    with pytest.raises(SystemExit):
        api.main(args)
    assert companion.read_bytes() == b"preserve"
    assert set(tmp_path.iterdir()) == {source, companion}
    companion.unlink()
    for opts in (["--review-out", str(companion)], []):
        with pytest.raises(SystemExit):
            api.main(args + opts)
        assert set(tmp_path.iterdir()) == {source}


def test_inline_limit_does_not_touch_an_existing_companion_file(tmp_path, monkeypatch):
    """Check that a small report leaves an existing scan data file alone."""
    monkeypatch.setattr(report_data, "INLINE_LIMIT", 6)
    out, report = tmp_path/"calls.csv", tmp_path/"review.html"
    companion = tmp_path/"review.html.afmdata"
    companion.write_bytes(b"preserve")
    api.main([str(EXAMPLE), "--out", str(out), "--report", str(report)])
    assert companion.read_bytes() == b"preserve"
    assert out.is_file() and report.is_file()
