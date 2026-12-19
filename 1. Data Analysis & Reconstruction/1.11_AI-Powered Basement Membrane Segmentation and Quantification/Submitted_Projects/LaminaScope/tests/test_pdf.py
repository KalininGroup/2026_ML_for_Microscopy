"""The PDF report: is the file well formed, and does it hold the numbers, the flags and the saved papers?"""
import os
import re
import sys
import tempfile
import zlib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from laminascope.analysis import FLAG_LABEL, analyse  # noqa: E402
from laminascope.literature import Paper  # noqa: E402
from laminascope.pdf import Pdf, pdf_report, text_width  # noqa: E402
from laminascope.synthetic import demo_scene  # noqa: E402

PAPERS = [Paper(title="Multilayering of the capillary basement membrane in chronic rejection", id="pm:1", authors="A. Author, B. Writer",
                year="2019", venue="J Test Pathol", doi="10.1000/test.1", found_by="basement membrane multilamination",
                abstract="Background text here. Multilayering of the basement membrane was seen in capillaries of grafts."),
          Paper(title="Thickness ≥ 100 nm of the β-chain lamina: 肺 study by Müller", id="pm:2", authors="J. Müller", year="2001",
                url="https://example.org/a_very_long_address/" + "x" * 140, found_by="thickness")]


def read(path):
    data = open(path, "rb").read()
    text = b"\n".join(zlib.decompress(m) for m in re.findall(rb"/FlateDecode >>\nstream\n(.*?)\nendstream", data, re.S))
    return data, text


def check_structure(data):
    assert data.startswith(b"%PDF-1.4") and data.rstrip().endswith(b"%%EOF")
    start = int(re.search(rb"startxref\n(\d+)\n", data).group(1))
    assert data[start:start + 4] == b"xref"
    n = int(re.match(rb"xref\n0 (\d+)\n", data[start:]).group(1))
    entries = re.findall(rb"(\d{10}) 00000 n \n", data[start:])
    assert len(entries) == n - 1
    for i, off in enumerate(entries, start=1):                    # every object is where the table says it is
        assert data[int(off):].startswith(b"%d 0 obj\n" % i), i
    pages = len(re.findall(rb"/Type /Page /Parent", data))
    assert int(re.search(rb"/Type /Pages /Count (\d+)", data).group(1)) == pages
    for m in re.finditer(rb"/Length (\d+) (?:/Filter /FlateDecode )?>>\nstream\n", data):   # stream lengths are exact
        assert data[m.end() + int(m.group(1)):].startswith(b"\nendstream"), m.start()
    return pages


def make(reviewed=None, papers=PAPERS):
    img, mask, _ = demo_scene()
    res = analyse(img, mask, 4.0, name="demo", organ="lung (alveolus)", sample="s1", source="annotation in file")
    path = os.path.join(tempfile.mkdtemp(), "r.pdf")
    info = pdf_report(path, img, res, reviewed=reviewed, papers=papers)
    return res, path, info


def test_report_is_a_well_formed_pdf_with_numbers_flags_and_papers():
    res, path, info = make()
    data, text = read(path)
    assert check_structure(data) == info["pages"] >= 2
    s = res.summary
    for want in (b"Basal lamina report: demo", b"Measurements", ("%.0f nm" % s["thickness_median_nm"]).encode(), b"at least",
                 b"Flagged sites", b"Thickening", b"Branch point", b"Literature saved during review",
                 b"Multilayering of the capillary basement membrane", b"A. Author, B. Writer", b"J Test Pathol",
                 b"From the abstract: ", b"Found by searching: basement membrane multilamination", b"research use only", b"page 1 of",
                 b"How far to trust these numbers", b"Overview", b"What each flag means", b"How to read this", b"Settings: an edge counts"):
        assert want in text, want
    assert b"/URI (https://doi.org/10.1000/test.1)" in data                      # the DOI is a clickable link
    assert info["papers"] == 2 and info["flags_shown"] == min(18, info["flags_total"]) > 0
    assert len(re.findall(rb"/Subtype /Image", data)) == info["flags_shown"] + 1  # one picture per flag, plus the overview
    assert b"Unclear stretch #" not in text


def test_characters_outside_the_font_do_not_break_the_file():
    _, path, _ = make()
    data, text = read(path)
    assert b"Thickness >= 100 nm of the beta-chain lamina" in text and b"M\xfcller" in text
    assert b"\xe8\x82\xba" not in text                                            # the CJK character became a '?'
    lines = [m.decode("cp1252") for m in re.findall(rb"\(((?:[^()\\]|\\.)*)\) Tj", text)]
    assert any(l.startswith("https://example.org/a_very_long_address/") for l in lines) and any(set(l) == {"x"} for l in lines)
    assert max(text_width(l, 9) for l in lines if l.startswith("https://example") or set(l) == {"x"}) <= 500   # the long address was cut
    assert max(len(l) for l in lines) < 160


def test_rejected_flags_are_left_out_and_accepted_ones_come_first():
    res, _, base = make()
    kept = [f for f in res.flags if f.kind != "uncertain_gap"]
    reviewed = {kept[0].id: "rejected", kept[-1].id: "accepted"}
    _, path, info = make(reviewed=reviewed)
    _, text = read(path)
    assert info["flags_total"] == base["flags_total"] - 1
    first = re.search(rb"\(([A-Z][a-z ]+ #\d+)\) Tj", text[text.index(b"Each picture is centred"):]).group(1).decode()
    assert first == f"{FLAG_LABEL[kept[-1].kind]} #{kept[-1].id}", first
    assert f"{FLAG_LABEL[kept[0].kind]} #{kept[0].id})".encode() not in text
    assert b"1 accepted" in text and b"1 rejected" in text


def test_no_saved_papers_is_said_plainly():
    _, path, info = make(papers=[])
    _, text = read(path)
    assert info["papers"] == 0 and b"No papers were saved." in text


def test_long_text_flows_onto_new_pages():
    doc = Pdf("t")
    for k in range(120):
        doc.para(f"line {k} " + "word " * 30, 10)
    path = os.path.join(tempfile.mkdtemp(), "t.pdf")
    n = doc.save(path, footer="f")
    data, text = read(path)
    assert n == check_structure(data) and n >= 4 and b"line 119" in text


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS ", name)
            except Exception as e:
                failed += 1
                import traceback
                print("FAIL ", name, "::", repr(e))
                traceback.print_exc()
    print(f"\n{failed} failed")
    sys.exit(1 if failed else 0)
