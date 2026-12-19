"""Task 31: the delivery index and the checking of links, anchors, and figures on all pages."""

import re
import shutil

import pytest

from find_it_measure_it import report
from find_it_measure_it.report import pages
from find_it_measure_it.report.texts import FILES
from synthetic_report import numbers_not_in_json, visible_text, three_samples


@pytest.fixture(scope="module")
def delivered(tmp_path_factory):
    """Deliver the report for three samples and return the output path, relationships, and documents."""
    output = tmp_path_factory.mktemp("pages")
    rels = three_samples(output)
    return output, rels, report.deliver(output)


def test_index_links_to_each_document_and_to_the_sections_of_each_criterion(delivered):
    output, rels, docs = delivered
    assert docs[-1]["file"] == "index.html" and pages.check(output) == []
    links = pages.Page((output / "index.html").read_text(encoding="utf-8")).links
    expected_values = (
        {d["file"] for d in docs[:-1]}
        | {f"{a}/{n}" for a in rels for n in FILES}
        | {f"{a}/report.html#section-{s}" for a, r in rels.items() for cr in r["criteria"] for s in cr["sections"]}
    )
    assert set(links) == expected_values


def test_index_has_no_number_outside_the_json_and_no_path(delivered):
    output, rels, _ = delivered
    html = (output / "index.html").read_text(encoding="utf-8")
    assert numbers_not_in_json(visible_text(html), rels) == set()
    assert chr(0x2014) not in html and str(output) not in html and "<footer>Emergeware Technologies</footer>" in html


def _without_figure(output, rels):
    f = rels["brass"]["figures"][0]
    (output / "brass" / f["svg"]).unlink()
    return f"{f['svg']} does not exist"


def _without_anchor(output, rels):
    page = output / "brass" / "report.html"
    ident = rels["brass"]["ledger"][0]["id"]
    page.write_text(page.read_text(encoding="utf-8").replace(f'id="ev-{ident}"', ""), encoding="utf-8")
    return f"#ev-{ident} does not exist in brass/report.html"


@pytest.mark.parametrize("breakage", [_without_figure, _without_anchor])
def test_broken_link_or_figure_stops(delivered, tmp_path, breakage):
    output, rels, docs = delivered
    copied = tmp_path / "s"
    shutil.copytree(output, copied)
    problem = breakage(copied, rels)
    with pytest.raises(ValueError, match=re.escape(problem)):
        pages.save(copied, docs[:-1])


def test_listed_document_missing_stops(delivered, tmp_path):
    output, _, docs = delivered
    shutil.copytree(output, tmp_path / "s")
    with pytest.raises(ValueError, match=re.escape("index.html: missing.md does not exist")):
        pages.save(tmp_path / "s", docs[:-1] + [{"file": "missing.md", "title": "missing"}])
