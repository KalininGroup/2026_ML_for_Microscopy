# Author: William W. Hyatt II

"""Test manual contact point corrections and CSV export in the browser."""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from afm_contact import inference, report_data
from afm_contact.review import write_report

pw = pytest.importorskip("playwright.sync_api")
DEMO = Path(__file__).resolve().parents[1] / "examples" / "retractions.csv"


@pytest.fixture(scope="module")
def browser():
    """Open Chromium for the viewer tests."""
    with pw.sync_playwright() as playwright:
        if not Path(playwright.chromium.executable_path).exists():
            pytest.skip("Install Playwright Chromium for browser tests")
        instance = playwright.chromium.launch(headless=True)
        yield instance
        instance.close()


@pytest.fixture
def page(browser):
    """Open a new page and check for errors while the viewer runs."""
    p = browser.new_page(viewport={"width": 1180, "height": 900})
    p.set_default_timeout(6000)
    errors = []
    p.on("pageerror", lambda e: errors.append(str(e)))
    yield p
    p.close()
    assert not errors


def csv_rows(path):
    """Read the exported CSV into a list of rows."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def download(page, selector, target):
    """Click the download button and save the file for comparison."""
    with page.expect_download() as handle:
        page.locator(selector).click()
    handle.value.save_as(target)
    return target


@pytest.mark.parametrize("paged", [False, True])
def test_review_save_resume_and_combined_csv(page, tmp_path, monkeypatch, paged):
    """Check that saved corrections carry over to the final CSV after resuming review."""
    if paged:
        monkeypatch.setattr(report_data, "INLINE_LIMIT", 3)
        monkeypatch.setattr(report_data, "PAGE_SIZE", 2)
    report, calls = tmp_path/"test.html", tmp_path/"test.csv"
    inference.main([str(DEMO), "--out", str(calls), "--method", "adaptive", "--review-policy",
                    "strict", "--batch-size", "2", "--report", str(report)])
    get = page.locator
    sidecar = tmp_path/"test.html.afmdata"

    def start():
        """Open the report and check that pending curves prevent final export."""
        page.goto(report.as_uri())
        if paged:
            get("#openScan").set_input_files(sidecar)
            get("#session").wait_for(state="visible")
        assert get("#export").is_disabled()

    start()
    if paged:
        get("#page").select_option("2")
        get("#trace").wait_for(state="visible")
    get("#only").check()
    get("#trace").select_option("5")
    get("#zoom").click()
    assert get("#candidate").input_value() == "148"
    get("#models button").first.click()
    assert get("#candidate").input_value() == "148"
    get("#graph").click(position={"x": 200, "y": 100})
    assert get("#commit").is_enabled()
    get("#reset").click()
    get("#graph").press("ArrowRight")
    get("#graph").press("Enter")
    assert get("#commit").is_enabled()
    for value in ("307", "0", "42.5", ""):
        get("#candidate").fill(value)
        assert get("#commit").is_disabled() and get("#pending").is_disabled()
    get("#candidate").fill("144")
    get("#commit").click()
    assert get("#point").inner_text() == "148"
    assert get("#editorState").inner_text() == "Corrected"
    draft = download(page, "#save", tmp_path/"draft.json")
    assert json.loads(draft.read_text())["decisions"] == [[5, 144]]
    start()
    invalid = tmp_path/"other.json"
    invalid.write_text(json.dumps(dict(json.loads(draft.read_text()), report="other")))
    get("#openDraft").set_input_files(invalid)
    get("#message").wait_for(state="visible")
    assert "different report" in get("#message").inner_text()
    get("#openDraft").set_input_files(draft)
    pw.expect(get("#progressLabel")).to_have_text("1 of 4 flagged curves reviewed")
    get("#only").check()
    if paged:
        get("#advance").check()
    for i in range(3):
        get("#confirm").click()
        if i < 2:
            assert get("#export").is_disabled()
            if not paged:
                get("#pending").click()
    assert get("#export").is_enabled()
    get("#reset").click()
    assert get("#export").is_disabled()
    get("#confirm").click()
    out = csv_rows(download(page, "#export", tmp_path/"final.csv"))
    assert len(out) == 6
    assert [r["review_status"] for r in out] == [
        "automatic", "confirmed", "automatic", "confirmed", "corrected", "confirmed"]
    for original, row in zip(csv_rows(calls), out, strict=True):
        assert original == {key: row[key] for key in original}
        if row["trace_id"] != "5":
            for key in ("point", "x_nm", "force_nN"):
                assert row["final_"+key] == row["predicted_"+key]
    actual = pd.read_csv(DEMO).query("curve_id == 5 and point_index == 144").iloc[0]
    assert out[4]["final_point"] == "144"
    assert float(out[4]["final_force_nN"]) == pytest.approx(actual.force_nN)
    assert float(out[4]["final_x_nm"]) == actual.x_nm


def test_automatic_only_boundary_edits_and_csv_quoting(page, tmp_path):
    """Test corrections at both ends of the curve and check the exported IDs."""
    record = dict(xgb=120, cnn=121, pretrained=119, adaptive_point=120, method="xgb",
                  predicted_point=120, review=False, gap_samples=1, force=np.arange(306)/10, x=None)
    rows = [dict(record, trace_id=i, curve_id=key) for i, key in
            [(3, 2**60+1), (1, 'a,"one"\nµ'), (2, "other")]]
    target = tmp_path/"all.html"
    with target.open("w", encoding="utf8") as f:
        write_report(f, rows)
    page.goto(target.as_uri())
    get = page.locator
    assert get("#export").is_enabled() and get("#only").is_disabled()
    for trace, sample in ((1, 1), (2, 306)):
        get("#trace").select_option(str(trace))
        get("#candidate").fill(str(sample))
        assert get("#export").is_disabled()
        get("#commit").click()
    records = csv_rows(download(page, "#export", tmp_path/"all.csv"))
    assert [r["curve_id"] for r in records] == ['a,"one"\nµ', "other", str(2**60+1)]
    assert [r["final_point"] for r in records] == ["1", "306", "120"]
    assert [float(r["final_force_nN"]) for r in records] == [0.0, 30.5, 11.9]
    assert all(r["final_x_nm"] == "" for r in records)
    assert records[2]["review_status"] == "automatic"
