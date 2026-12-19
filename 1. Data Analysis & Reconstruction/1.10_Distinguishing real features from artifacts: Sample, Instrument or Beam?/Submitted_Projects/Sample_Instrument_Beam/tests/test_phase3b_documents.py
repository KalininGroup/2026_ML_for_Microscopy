"""Checks on the final documents, bibliography and submitted prediction file (offline; no network)."""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json

import pytest

from src.phase3b.config import CASES_CSV, ORIGINS, RESULTS, ROOT, SUBMISSION_DIR

DOCS = ROOT / "docs"
SUBMISSION_SHA256 = "6160ff6239e4476419e7441db2d65fc4cd2b8b899b7cbcf01df42a367a4dcc9f"


def _verified():
    return json.loads((DOCS / "references" / "verified_references.json").read_text(encoding="utf-8"))


def test_bibliography_verified_and_within_2022_2026_window():
    refs = _verified()
    assert len(refs) >= 10
    for r in refs:
        assert r["verified"] and r["title_matches"], r["key"]
        first = dt.date.fromisoformat(r["first_public_date"][:10])
        assert dt.date(2022, 1, 1) <= first <= dt.date(2026, 12, 18), (r["key"], first)
        assert r["status"] != "Preprint" or "preprint" in r["key"].lower()


def test_citations_resolve_and_no_pre_2022_references():
    from src.phase3b.build_documents import check_citations

    dois = {r["doi"].lower() for r in _verified() if r.get("doi")}
    assert check_citations(DOCS / "FINAL_RESEARCH_PAPER.md", dois) == []


def test_two_page_paper_docx_structure_and_citations():
    pytest.importorskip("docx")
    from docx import Document
    from docx.oxml.ns import qn

    from src.phase3b.build_two_page_paper import audit

    dois = {r["doi"].lower() for r in _verified() if r.get("doi")}
    path = DOCS / "TWO_PAGE_RESEARCH_SUMMARY.docx"
    assert audit(dois, path) == []
    doc = Document(str(path))
    cols = [s._sectPr.find(qn("w:cols")) for s in doc.sections]
    assert cols[-1] is not None and cols[-1].get(qn("w:num")) == "2"      # two-column body
    assert len(doc.tables) >= 3 and len(doc.inline_shapes) >= 2           # real tables and figures
    headings = [p.text for p in doc.paragraphs]
    for needed in ("Introduction", "Methodology", "Results", "Discussion", "Limitations", "Conclusion"):
        assert any(needed in h and h[:1] in "IVX" for h in headings), needed


def test_two_page_summary_is_exactly_two_pages():
    pypdf = pytest.importorskip("pypdf")
    pdf = DOCS / "TWO_PAGE_RESEARCH_SUMMARY.pdf"
    assert len(pypdf.PdfReader(str(pdf)).pages) == 2
    assert (DOCS / "TWO_PAGE_RESEARCH_SUMMARY.docx").stat().st_size > 0
    assert (DOCS / "FINAL_RESEARCH_PAPER.pdf").stat().st_size > 0
    assert (DOCS / "FINAL_RESEARCH_PAPER.docx").stat().st_size > 0


def test_submission_is_the_final_validated_file():
    path = SUBMISSION_DIR / "predictions.csv"
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SUBMISSION_SHA256
    assert raw.splitlines()[0] == b"case,origin"
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    with open(CASES_CSV, newline="") as f:
        test_ids = {r["case"] for r in csv.DictReader(f) if r["split"] == "test"}
    assert len(rows) == 60 and {r["case"] for r in rows} == test_ids
    assert {r["origin"] for r in rows} <= set(ORIGINS)
    manifest = json.loads((RESULTS / "final" / "final_model_manifest.json").read_text())
    assert manifest["submission_sha256"] == SUBMISSION_SHA256
    assert manifest["test_labels_accessed"] is False and manifest["test_feedback_used_for_selection"] is False
    acceptance = json.loads((RESULTS / "final" / "official_scorer_acceptance.json").read_text())
    assert acceptance["accepted"] and acceptance["cases_scored"] == 60
    assert acceptance["submission_sha256"] == SUBMISSION_SHA256
