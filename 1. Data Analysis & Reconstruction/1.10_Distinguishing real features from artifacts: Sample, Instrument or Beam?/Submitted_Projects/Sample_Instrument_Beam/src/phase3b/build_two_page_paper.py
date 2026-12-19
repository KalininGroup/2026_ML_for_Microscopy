"""Build the two-page, two-column research paper as an editable Word document and export it to PDF.

Usage::

    python -m src.phase3b.build_two_page_paper

Outputs:

* ``docs/TWO_PAGE_RESEARCH_SUMMARY.docx`` is the primary, editable source. It has a one-column title section,
  then a continuous section break into a two-column section, with real Word tables, captions and inline figures.
* ``docs/TWO_PAGE_RESEARCH_SUMMARY.pdf`` is exported from that DOCX by LibreOffice, so both files share one
  layout.

Every quantitative value is read from the committed result files (and asserted against the reported values).
Citations are written as ``{Key}`` and numbered IEEE-style in order of first appearance. Every key must exist in
``docs/references/verified_references.json``, which covers the 2022-2026 window only. The build fails unless the
LibreOffice rendering is exactly two pages.
"""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor
from pypdf import PdfReader

from src.phase3b.config import CASES_CSV, DEV_LABELS_CSV, FIGURES_DIR, RESULTS, ROOT

DOCS = ROOT / "docs"
OUT_DOCX = DOCS / "TWO_PAGE_RESEARCH_SUMMARY.docx"
OUT_PDF = DOCS / "TWO_PAGE_RESEARCH_SUMMARY.pdf"
BUILD = DOCS / "build"
SOFFICE = shutil.which("libreoffice") or shutil.which("soffice") or "/snap/bin/libreoffice"

FONT = "Times New Roman"          # rendered with the metric-compatible Liberation Serif by LibreOffice
BODY_PT = 8.4
LEADING_PT = 9.7
SMALL_PT = 6.9
COL_WIDTH_IN = 3.40
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
JOURNAL_ABBR = {
    "Nature Reviews Methods Primers": "Nat. Rev. Methods Primers",
    "Nature Communications": "Nat. Commun.",
    "Journal of Applied Crystallography": "J. Appl. Crystallogr.",
    "Acta Crystallographica Section D Structural Biology": "Acta Crystallogr. D",
    "npj Computational Materials": "npj Comput. Mater.",
    "Digital Discovery": "Digit. Discov.",
    "Patterns": "Patterns",
    "Journal of the American Statistical Association": "J. Amer. Statist. Assoc.",
    "eLife": "eLife",
    "Ultramicroscopy": "Ultramicroscopy",
}


# ----------------------------------------------------------------------------------------------- numbers
def load_numbers() -> dict:
    sel = pd.read_csv(RESULTS / "experiments" / "selection_summary.csv")
    sweep = pd.read_csv(RESULTS / "experiments" / "sweep_summary.csv")
    intervals = pd.read_csv(RESULTS / "uncertainty" / "intervals.csv")
    perm = json.loads((RESULTS / "uncertainty" / "permutation_test.json").read_text())
    manifest = json.loads((RESULTS / "final" / "final_model_manifest.json").read_text())
    nested = {}
    for _, r in sel.iterrows():
        kind = "S" if "with_supplementary" in r.model else "frozen"
        ci = intervals[(intervals.configuration == f"selection_{'with_supplementary' if kind == 'S' else 'frozen_only'}")
                       & (intervals.protocol == r.protocol)]
        nested[(kind, r.protocol)] = {
            "acc": 100 * r.agg_accuracy, "f1": r.agg_macro_f1, "cf1": r.agg_contested_macro_f1,
            "score": r.agg_challenge_score, "cm": ast.literal_eval(r.agg_confusion_matrix),
            "ci": ast.literal_eval(ci.challenge_score_ci95.iloc[0]) if len(ci) else None,
            **{f"{m}_{c}": r[f"agg_{m}_{c}"] for m in ("precision", "recall", "f1")
               for c in ("sample", "instrument", "beam")},
        }
    prior = sweep[sweep.specimen_mode == "prior"].groupby(["feature_set", "protocol"]).agg_challenge_score.mean()
    cases = pd.read_csv(CASES_CSV)
    dev = cases.merge(pd.read_csv(DEV_LABELS_CSV), on="case")
    counts = pd.read_csv(ROOT / "submission" / "predictions.csv").origin.value_counts().to_dict()
    n = {"nested": nested, "sweep_prior_mean": prior, "perm": perm, "manifest": manifest, "cases": cases,
         "dev": dev, "pred_counts": counts}
    # guard: the paper's headline values must equal the validated, reported ones
    want = {"repeated_stratified": (70.0, 69.3, 72.3), "loso": (80.0, 79.4, 81.0), "l2so": (73.3, 72.5, 63.7)}
    for p, (a, f, s) in want.items():
        got = nested[("S", p)]
        assert (round(got["acc"], 1), round(got["f1"], 1), round(got["score"], 1)) == (a, f, s), (p, got)
    assert manifest["selected_candidate"] == "lda|S" and counts == {"sample": 25, "beam": 23, "instrument": 12}
    return n


# ----------------------------------------------------------------------------------------------- docx helpers
def _set_cols(section, num: int, space_cm: float = 0.5) -> None:
    sect_pr = section._sectPr
    cols = sect_pr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sect_pr.append(cols)
    cols.set(qn("w:num"), str(num))
    cols.set(qn("w:space"), str(int(space_cm * 567)))
    cols.set(qn("w:equalWidth"), "1")


def _font(run, size=BODY_PT, bold=None, italic=None, small_caps=None, color=None, sub=None, sup=None):
    run.font.name = FONT
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if small_caps is not None:
        run.font.small_caps = small_caps
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)
    if sub:
        run.font.subscript = True
    if sup:
        run.font.superscript = True


def _para(doc_or_cell, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0.0, after=0.0, leading=LEADING_PT,
          indent_first=0.0, keep_next=False):
    p = doc_or_cell.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = align
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    if leading:
        pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        pf.line_spacing = Pt(leading)
    pf.first_line_indent = Inches(indent_first) if indent_first else None
    pf.keep_with_next = keep_next
    pf.widow_control = True
    return p


TOKEN = re.compile(r"(\*\*.+?\*\*|\*.+?\*|_\{.+?\}|\^\{.+?\}|(?:\{[A-Za-z]+\d{4}\})+)")


class Citations:
    def __init__(self, verified: dict):
        self.verified, self.order = verified, []

    def render(self, group: str) -> str:
        keys = re.findall(r"\{([A-Za-z]+\d{4})\}", group)
        nums = []
        for k in keys:
            if k not in self.verified:
                raise KeyError(f"citation {k} is not in the verified 2022-2026 bibliography")
            if k not in self.order:
                self.order.append(k)
            nums.append(self.order.index(k) + 1)
        nums = sorted(set(nums))
        parts, i = [], 0
        while i < len(nums):
            j = i
            while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
                j += 1
            parts.append(f"[{nums[i]}]–[{nums[j]}]" if j - i >= 2 else ", ".join(f"[{n}]" for n in nums[i:j + 1]))
            i = j + 1
        return ", ".join(parts)


def _rich(p, text: str, cites: Citations, size=BODY_PT, base_italic=False, base_bold=False):
    for tok in TOKEN.split(text):
        if not tok:
            continue
        if tok.startswith("**"):
            _font(p.add_run(tok[2:-2]), size, bold=True, italic=base_italic)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            _font(p.add_run(tok[1:-1]), size, italic=not base_italic, bold=base_bold)
        elif tok.startswith("_{"):
            _font(p.add_run(tok[2:-1]), size, sub=True, italic=base_italic, bold=base_bold)
        elif tok.startswith("^{"):
            _font(p.add_run(tok[2:-1]), size, sup=True, italic=base_italic, bold=base_bold)
        elif tok.startswith("{"):
            _font(p.add_run(cites.render(tok)), size, italic=base_italic, bold=base_bold)
        else:
            _font(p.add_run(tok), size, italic=base_italic, bold=base_bold)


def _border(cell, edges: dict) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge, size in edges.items():
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single" if size else "nil")
        el.set(qn("w:sz"), str(size or 0))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)


def _cell_margins(table, left_twips=40, right_twips=40) -> None:
    tbl_pr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for side, val in (("left", left_twips), ("right", right_twips), ("top", 0), ("bottom", 0)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tbl_pr.append(mar)


def _fixed_grid(table, widths_in: list[float]) -> None:
    """Explicit grid + fixed layout so Word and LibreOffice render identical column widths."""
    tbl = table._tbl
    tbl_pr = tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(int(sum(widths_in) * 1440)))
    tbl_w.set(qn("w:type"), "dxa")
    grid = tbl.tblGrid
    for col, w in zip(grid.findall(qn("w:gridCol")), widths_in):
        col.set(qn("w:w"), str(int(w * 1440)))


class Paper:
    def __init__(self, verified: dict):
        self.doc = Document()
        self.cites = Citations(verified)
        self.n_section = self.n_table = self.n_fig = 0
        sec = self.doc.sections[0]
        sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
        sec.top_margin, sec.bottom_margin = Cm(1.45), Cm(1.35)
        sec.left_margin = sec.right_margin = Cm(1.55)
        normal = self.doc.styles["Normal"]
        normal.font.name, normal.font.size = FONT, Pt(BODY_PT)
        normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        normal.paragraph_format.space_after = Pt(0)
        props = self.doc.core_properties
        props.title = TITLE
        props.author = "Umar Farooq; David Adenuga; Asmaa Elsaeed Ali Kashef"
        props.subject = "TEM-view Hackathon 2026, Challenge 1.10"
        props.keywords = ", ".join(KEYWORDS)
        self.first_after_heading = True

    # --- blocks
    def title_block(self):
        p = _para(self.doc, WD_ALIGN_PARAGRAPH.CENTER, after=4, leading=None)
        _font(p.add_run(TITLE), 15.5)
        p = _para(self.doc, WD_ALIGN_PARAGRAPH.CENTER, after=1, leading=None)
        _font(p.add_run(AUTHORS), 10)
        for line in AFFILIATION:
            p = _para(self.doc, WD_ALIGN_PARAGRAPH.CENTER, leading=None)
            _font(p.add_run(line), 7.8, italic=True)
        p.paragraph_format.space_after = Pt(5)
        sec = self.doc.add_section(WD_SECTION.CONTINUOUS)
        _set_cols(sec, 2, 0.5)

    def abstract(self, text, keywords):
        p = _para(self.doc, after=2.5, leading=9.4)
        _font(p.add_run("Abstract"), 8.1, bold=True, italic=True)
        _font(p.add_run("—"), 8.1, bold=True)
        _rich(p, text, self.cites, size=8.1, base_bold=True)
        p = _para(self.doc, after=1, leading=9.4)
        _font(p.add_run("Index Terms"), 8.1, bold=True, italic=True)
        _font(p.add_run("—" + ", ".join(keywords) + "."), 8.1, bold=True)

    def heading(self, text):
        p = _para(self.doc, WD_ALIGN_PARAGRAPH.CENTER, before=5, after=2.2, keep_next=True)
        _font(p.add_run(f"{ROMAN[self.n_section]}. {text}"), BODY_PT, small_caps=True)
        self.n_section += 1
        self.first_after_heading = True

    def para(self, text):
        p = _para(self.doc, indent_first=0 if self.first_after_heading else 0.13)
        _rich(p, text, self.cites)
        self.first_after_heading = False
        return p

    def figure(self, path: Path, caption: str, width_in=COL_WIDTH_IN):
        self.n_fig += 1
        p = _para(self.doc, WD_ALIGN_PARAGRAPH.CENTER, before=3, after=1.5, leading=None, keep_next=True)
        p.add_run().add_picture(str(path), width=Inches(width_in))
        c = _para(self.doc, after=3.5, leading=8.2)
        _font(c.add_run(f"Fig. {self.n_fig}. "), SMALL_PT)
        _rich(c, caption, self.cites, size=SMALL_PT)
        self.first_after_heading = True

    def table(self, title: str, header: list[str], rows: list[list[str]], widths_in: list[float],
              note: str | None = None, bold_rows=()):
        self.n_table += 1
        cap = _para(self.doc, WD_ALIGN_PARAGRAPH.CENTER, before=3, after=1.5, leading=8.0, keep_next=True)
        _font(cap.add_run(f"TABLE {ROMAN[self.n_table - 1]}"), SMALL_PT)
        cap.add_run().add_break()
        _font(cap.add_run(title), SMALL_PT, small_caps=True)
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        _cell_margins(t)
        _fixed_grid(t, widths_in)
        for ci, h in enumerate(header):
            cell = t.rows[0].cells[ci]
            cell.width = Inches(widths_in[ci])
            p = cell.paragraphs[0]
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
            p.paragraph_format.line_spacing = Pt(8.2)
            p.paragraph_format.keep_with_next = True
            _rich(p, h, self.cites, size=SMALL_PT, base_bold=True)
            _border(cell, {"top": 8, "bottom": 4})
        for ri, row in enumerate(rows, start=1):
            for ci, val in enumerate(row):
                cell = t.rows[ri].cells[ci]
                cell.width = Inches(widths_in[ci])
                p = cell.paragraphs[0]
                p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
                p.paragraph_format.line_spacing = Pt(8.2)
                if ri < len(rows):
                    p.paragraph_format.keep_with_next = True
                _rich(p, val, self.cites, size=SMALL_PT, base_bold=(ri - 1) in bold_rows)
                if ri == len(rows):
                    _border(cell, {"bottom": 8})
        if note:
            p = _para(self.doc, before=1, after=3, leading=7.8)
            _rich(p, note, self.cites, size=6.3)
        else:
            _para(self.doc, after=2, leading=4)
        self.first_after_heading = True

    def references(self, verified: dict):
        p = _para(self.doc, WD_ALIGN_PARAGRAPH.CENTER, before=5, after=2, keep_next=True)
        _font(p.add_run("References"), BODY_PT, small_caps=True)
        for i, key in enumerate(self.cites.order, start=1):
            p = _para(self.doc, WD_ALIGN_PARAGRAPH.LEFT, after=0.6, leading=7.5)
            p.paragraph_format.left_indent = Inches(0.22)
            p.paragraph_format.first_line_indent = Inches(-0.22)
            _font(p.add_run(f"[{i}]\t"), 6.3)
            _rich(p, ieee_reference(verified[key]), self.cites, size=6.3)
            p.paragraph_format.tab_stops.add_tab_stop(Inches(0.22))

    def save(self, path: Path):
        self.doc.save(str(path))


def _initials(name: str) -> str:
    parts = name.replace(".", ". ").split()
    if len(parts) == 1:
        return parts[0]
    given, family = parts[:-1], parts[-1]
    if family.lower() == "dacosta" and given and given[-1] == "Rangel":   # two-word family name
        given, family = given[:-1], "Rangel DaCosta"
    return " ".join(g[0] + "." if not g.endswith(".") else g for g in given).replace("..", ".") + " " + family


def ieee_reference(r: dict) -> str:
    if r.get("doi"):
        authors = [_initials(a) for a in r["authors"]]
        names = authors[0] + " et al." if len(authors) > 6 else (
            authors[0] if len(authors) == 1 else ", ".join(authors[:-1]) + (", and " if len(authors) > 2 else " and ")
            + authors[-1])
        journal = JOURNAL_ABBR.get(r["journal"], r["journal"])
        title = r["title"].rstrip(".")
        bits = [f"{names}, “{title},” *{journal}*", f"vol. {r['volume']}"]
        if r.get("issue") and "-" in str(r.get("pages", "")):
            bits.append(f"no. {r['issue']}")
        pages = str(r.get("pages", ""))
        bits.append(f"pp. {pages.replace('-', '–')}" if "-" in pages else f"Art. no. {pages}")
        bits.append(r["first_public_date"][:4] if r["key"] != "Bates2024" else "2024")
        return ", ".join(bits) + f", doi: {r['doi']}."
    if r["key"] == "TEMview2026":
        return ("R. dos Reis, “TEM-view at the Machine Learning for Microscopy Hackathon 3,” challenge kit, data "
                "and official scorer, commit 8cc3755, Dec. 2026. [Online]. Available: "
                "https://github.com/Advanced-EM/TEM-view-hackathon-2026")
    return f"{r['citation']} [Online]. Available: {r['url']}"


# ----------------------------------------------------------------------------------------------- content
TITLE = ("Sample, Instrument or Beam? Physics-Informed Pairwise Change Diagnostics for Classifying the Origin of "
         "Change in Five-Frame TEM Series")
AUTHORS = "Umar Farooq, David Adenuga and Asmaa Elsaeed Ali Kashef"
AFFILIATION = ["Team TEM-Hackathon-2026 · Machine Learning for Microscopy Hackathon 3, TEM-view Challenge 1.10 · "
               "18 December 2026",
               "Code, data provenance and predictions: github.com/Nuga-D/TEM-Hackathon-2026 (tag phase3b-final)"]
KEYWORDS = ["transmission electron microscopy", "beam damage", "image registration", "physics-informed features",
            "small-data machine learning", "nested cross-validation"]


def _fmt(x, d=1):
    return f"{x:.{d}f}"


def build() -> Path:
    n = load_numbers()
    verified = {r["key"]: r for r in json.loads((DOCS / "references" / "verified_references.json").read_text())}
    assert all(r["verified"] and r["in_2022_2026_window"] for r in verified.values())
    N = n["nested"]
    sw = n["sweep_prior_mean"]
    S_rep, S_lo, S_l2 = (N[("S", p)] for p in ("repeated_stratified", "loso", "l2so"))
    F_rep, F_lo, F_l2 = (N[("frozen", p)] for p in ("repeated_stratified", "loso", "l2so"))
    perm = n["perm"]

    paper = Paper(verified)
    paper.title_block()
    paper.abstract(
        "Distinguishing genuine specimen change from microscope artefacts and electron-beam damage is a "
        "prerequisite for trustworthy automated transmission electron microscopy (TEM). TEM-view Challenge 1.10 "
        "asks whether the differences within a simulated five-frame TEM series originate from the sample, the "
        "instrument or the beam, with only 30 labelled cases. Reproducing the team's 26-feature physics pipeline "
        "showed that its case-level summaries discard the temporal pattern of change. We introduce 11 label-free pairwise diagnostics: frames are "
        "registered near the logged stage position, all ten frame-pair residuals are normalised by Poisson "
        "variance, and the resulting matrix is tested for an abrupt step (instrument) versus change that grows "
        "with dose (beam). A pre-declared model-selection procedure, evaluated by nested cross-validation, "
        f"reaches challenge scores of {_fmt(S_rep['score'])} (repeated 10×5 CV), {_fmt(S_lo['score'])} "
        f"(leave-one-specimen-out) and {_fmt(S_l2['score'])} (leave-two-specimens-out), versus "
        f"{_fmt(F_rep['score'])}, {_fmt(F_lo['score'])} and {_fmt(F_l2['score'])} with the frozen features alone. "
        "Beam damage is recognised with recall 1.0; sample-versus-instrument confusion remains the dominant "
        "error. These are development-set estimates, not hidden-test scores.", KEYWORDS)

    paper.heading("Introduction")
    paper.para(
        "Automated TEM increasingly relies on machine learning to interpret image series {Kalinin2022}. A basic "
        "yet unresolved question in such pipelines is *why* consecutive frames differ. Three processes compete: "
        "the specimen may only move with the stage (*sample*); the microscope may change state through a focus or "
        "astigmatism step {Schubert2024}, unlogged drift or a detector defect fixed in detector coordinates "
        "(*instrument*); or the beam may damage the specimen progressively as dose accumulates, predominantly by "
        "radiolysis in frameworks and organic matter {Liang2024}{EgertonNave2026} (*beam*). Misattributing "
        "an artefact, or overlooking damage, corrupts downstream scientific conclusions.")
    paper.para(
        "The TEM-view challenge {TEMview2026} poses this three-way decision for five shot-noise-limited frames per "
        "case across six specimens. The research problem is to infer the physical origin of change from very "
        "short series with very few labels, in a way that generalises across specimens.")

    paper.heading("Motivation and Objectives")
    paper.para(
        "Two properties make the problem hard. Only ten labelled cases per class exist, a regime in which "
        "informative, physically motivated features matter more than model capacity {Xu2023}; and specimens differ "
        "strongly, so random splits overstate generalisation and grouped hold-outs are required "
        "{Li2023}{Witman2025}. Our objectives were: (O1) reproduce and audit the team's frozen 26-feature "
        "pipeline; (O2) recover physical information it discards, without using labels; (O3) select and evaluate "
        "classifiers with a protocol free of selection and pre-processing leakage {KapoorNarayanan2023}{Bates2024}; "
        "and (O4) produce a validated, reproducible submission for the 60 unlabelled test cases.")

    paper.heading("Dataset and Experimental Setup")
    dev, cases = n["dev"], n["cases"]
    rows = []
    for spec in ("au", "si", "sto", "mof", "gr", "bio"):
        c = dev[dev.specimen == spec].origin.value_counts()
        rows.append([spec + (" (contested)" if spec in ("gr", "bio") else ""),
                     " / ".join(str(int(c.get(o, 0))) for o in ("sample", "instrument", "beam")),
                     str(int(((cases.specimen == spec) & (cases.split == "test")).sum()))])
    rows.append(["Total", "10 / 10 / 10", str(int((cases.split == "test").sum()))])
    paper.para(
        "Each case contains five 112×112 Poisson-count frames acquired 2 s apart plus the logged stage position "
        "(readout error ≈0.02 nm) {TEMview2026}; Table I gives the split. Graphene (gr) and apoferritin in ice "
        "(bio) are *contested*: all three origins occur. The README states that UiO-66 (mof) is always beam and "
        "Au/Si/SrTiO_{3} never are. The official score is 100·½(F1_{all} + F1_{contested}), with F1 the "
        "macro-F1. Test labels are not distributed and were never accessed. All analyses used Python 3.13 and "
        "scikit-learn 1.7.1 with fixed seeds.")
    paper.table("Development and test cases by specimen",
                ["Specimen", "Dev: sample / instr. / beam", "Test"], rows, [1.05, 1.55, 0.55])

    paper.heading("Proposed Methodology")
    paper.para(
        "Fig. 1 summarises the pipeline. The frozen schema (20 Phase 2 registration, detector and change "
        "features plus six Phase 3A optical and temporal features) was reproduced exactly: baseline predictions "
        "were identical for all 90 cases, all 27 Phase 2 metric rows matched, and Phase 3A features agreed to "
        "9×10^{−10}. Contribution analysis of misclassified cases revealed two information losses: after cubic "
        "sub-pixel shifts, residuals of high-count crystals were 10^{2}–10^{4} times the Poisson level even for "
        "sample cases; and every summary compared frames with frame 1 only, collapsing the temporal pattern. We "
        "therefore added a label-free diagnostic set (S), a fixed physical prior and nested model selection.")
    paper.figure(FIGURES_DIR / "methodology_diagram.png", width_in=COL_WIDTH_IN, caption=
                 "Implemented workflow. Stages 1–2 are shared. The frozen 26-feature arm (3, dashed) is the comparison "
                 "baseline; the pairwise diagnostics (4) use the ten frame-pair residuals and fit a step and a "
                 "dose-progressive model to them (matrices are schematic); the README rule (5) is a fixed mask; the "
                 "selection procedure (6) is evaluated out-of-fold, then fitted once on all development cases (7).")

    paper.heading("Physics-Guided Analysis and Feature Engineering")
    paper.para(
        "*Registration.* Each frame is smoothed with a Gaussian (σ = 1.5 px) before any shift, which makes cubic "
        "interpolation accurate, and is registered by minimising the variance-normalised residual within ±4 px "
        "of the position predicted by the stage log (content moves by −stage, verified on all development cases). "
        "Global-then-local alignment of beam-induced motion follows the same logic {Kong2026}.")
    paper.para(
        "*Pair matrix.* For all ten frame pairs we compute the excess residual R_{ij}: the mean squared "
        "difference divided by the propagated Poisson variance of the smoothed difference, minus one, so that "
        "shot noise alone gives R_{ij} ≈ 0 {Kusumi2024}. A *step* model (one onset frame; only pairs straddling "
        "it differ) and a *progressive* model (R_{ij} ∝ |i−j|, cumulative dose) are fitted; their explained-"
        "variance gains and difference are the core temporal diagnostics. Fig. 2a shows the three signatures on "
        "real development cases: a flat matrix (sample), a block after the onset (instrument) and a gradient away "
        "from the diagonal (beam).")
    paper.para(
        "*Drift and detector.* The registration residual relative to the stage log gives unlogged drift in "
        "readout-σ units and its linearity; a residual that persists in detector coordinates after removing the "
        "moving specimen gives pixel and column defect z-scores. S has 11 features. Its extractor was frozen by "
        "SHA-256 after one design iteration, before any cross-validated evaluation, and applied to the test "
        "cases only afterwards.")
    paper.heading("Machine-Learning Methodology")
    paper.para(
        "Twelve model families were compared: L2, L1 and elastic-net logistic regression, shrinkage LDA, "
        "regularised QDA, Gaussian naive Bayes, k-NN, linear and RBF SVMs, random forest, Extra Trees and "
        "gradient boosting. Imputation, scaling, a variance filter, univariate selection (k ∈ {6, 10, all}) and "
        "grid search are fitted inside each training fold. Specimen identity enters only explicitly: not at all, "
        "as a learned one-hot control, or as the README prior, which zeroes inadmissible class probabilities and "
        "renormalises. The submitted procedure chooses, inside each training set, among 12 pre-declared "
        "candidates (logistic, shrinkage LDA, RBF SVM and Extra Trees on S, P2_20+S and F26+S, all with the "
        "prior) by inner 3-fold × 2 CV of the challenge score.")

    paper.figure(FIGURES_DIR / "pair_matrix_physics.png", width_in=COL_WIDTH_IN, caption=
                 "Pairwise diagnostics on development data. (a) Excess pair residual log_{10}(1 + R_{ij}) for "
                 "representative sample, instrument and beam cases. (b) All 30 development cases in the plane of two "
                 "S diagnostics: beam separates on the dose-progressive side, whereas sample and instrument overlap.")

    paper.heading("Experimental Evaluation and Validation")
    paper.para(
        "Three outer protocols share identical splits for every configuration: repeated stratified 5-fold CV "
        "(10 repeats, seed 20261218), leave-one-specimen-out (LOSO, 6 folds) and leave-two-specimens-out (L2SO, "
        "all 15 pairs). Because CV estimates the expected error of a *procedure* rather than of one fitted model "
        "{Bates2024}, the headline numbers are out-of-fold estimates of the complete select-then-fit procedure "
        "(nested CV). Uncertainty is quantified by a case bootstrap, Wilson intervals and a within-specimen label "
        "permutation test. Automated tests confirm disjoint folds, unseen specimens in grouped protocols and, via "
        "a spy estimator, that no held-out case reaches any fit {KapoorNarayanan2023}.")

    paper.heading("Results and Quantitative Comparisons")
    f26 = [sw[("F26", p)] for p in ("repeated_stratified", "loso", "l2so")]
    s_ = [sw[("S", p)] for p in ("repeated_stratified", "loso", "l2so")]
    comb = [sw[(f, "loso")] for f in ("P2_20_S", "F26_S")]
    paper.para(
        f"*Representation versus classifier.* In a sweep of 216 configurations, averaged over the 12 models with the prior, the frozen schema F26 "
        f"scores {_fmt(f26[0])}, {_fmt(f26[1])} and {_fmt(f26[2])} (repeated, LOSO, L2SO), whereas S scores "
        f"{_fmt(s_[0])}, {_fmt(s_[1])} and {_fmt(s_[2])}; adding frozen features to S lowers LOSO from "
        f"{_fmt(s_[1])} to {_fmt(min(comb))}–{_fmt(max(comb))}. Learned one-hot specimen encoding never improved "
        "specimen-held-out performance.")
    rows, bold = [], []
    for kind, label in (("frozen", "Frozen 26"), ("S", "S (submitted)")):
        for p, plab in (("repeated_stratified", "10×5 CV"), ("loso", "LOSO"), ("l2so", "L2SO")):
            r = N[(kind, p)]
            ci = f"{r['ci'][0]:.1f}–{r['ci'][1]:.1f}"
            if kind == "S":
                bold.append(len(rows))
            rows.append([label if p == "repeated_stratified" else "", plab, _fmt(r["acc"]), _fmt(r["f1"]),
                         _fmt(r["cf1"]), _fmt(r["score"]), ci])
    paper.table("Nested out-of-fold estimates on the 30 development cases",
                ["Features", "Protocol", "Acc. %", "Macro-F1", "Cont. F1", "Score", "95% CI"], rows,
                [0.70, 0.50, 0.38, 0.47, 0.44, 0.36, 0.55], bold_rows=bold,
                note="Score = challenge score (×100); 95% CI of the score from a case bootstrap. Public baseline on the test set: 50.2 "
                     "(challenge README). Not hidden-test performance.")
    paper.para(
        f"*Submitted procedure.* Table II reports accuracy of {_fmt(S_rep['acc'])}–{_fmt(S_lo['acc'])} % and "
        f"challenge scores of {_fmt(S_l2['score'])}–{_fmt(S_lo['score'])}, against {_fmt(F_rep['score'])}, "
        f"{_fmt(F_lo['score'])} and {_fmt(F_l2['score'])} for the same procedure restricted to frozen features. "
        "Tables III and IV give class-wise performance and confusion matrices. Fitted on all development cases, "
        "the procedure selected shrinkage LDA on six S diagnostics with the prior; a within-specimen permutation "
        f"test of this candidate (repeated 5×5 CV) gave {_fmt(perm['observed_challenge_score'])} versus a null of "
        f"{_fmt(perm['null_mean'])} ± {_fmt(perm['null_sd'])} (p = {perm['p_value']:.3f}, "
        f"{perm['n_permutations']} permutations). The 60 test predictions comprise "
        f"{n['pred_counts']['sample']} sample, {n['pred_counts']['instrument']} instrument and "
        f"{n['pred_counts']['beam']} beam.")
    rows = []
    for c, lab in (("sample", "Sample"), ("instrument", "Instrument"), ("beam", "Beam")):
        rows.append([lab] + [" / ".join(f"{N[('S', p)][f'{m}_{c}']:.2f}" for p in ("repeated_stratified", "loso",
                                                                                   "l2so"))
                             for m in ("precision", "recall", "f1")])
    paper.table("Class-wise performance of the submitted procedure",
                ["Class", "Precision", "Recall", "F1"], rows, [0.75, 0.88, 0.88, 0.88],
                note="Each cell: repeated 10×5 CV / LOSO / L2SO (nested, out-of-fold).")
    rows = []
    for i, lab in enumerate(("Sample", "Instrument", "Beam")):
        rows.append([lab] + ["  ".join(f"{v:>2d}" for v in N[("S", p)]["cm"][i])
                             for p in ("repeated_stratified", "loso", "l2so")])
    paper.table("Confusion matrices of the submitted procedure",
                ["True \\ predicted (s i b)", "10×5 CV", "LOSO", "L2SO"], rows, [1.20, 0.68, 0.68, 0.68])

    paper.heading("Discussion and Scientific Interpretation")
    si = [N[("S", p)]["cm"][0][1] + N[("S", p)]["cm"][1][0] for p in ("repeated_stratified", "loso", "l2so")]
    gain = [s_[i] - f26[i] for i in range(3)]
    paper.para(
        "Three conclusions follow. First, the bottleneck was representation, not model choice: the same models "
        f"gain {min(gain):.0f}–{max(gain):.0f} points once the temporal structure of change is encoded explicitly, consistent with "
        "small-data guidance {Xu2023}. Second, the physics is interpretable: in the selected model, "
        "progressive-change gain and the end-to-adjacent ratio point to beam, whereas step gain, adjacent-step "
        "ratio and step-minus-progressive point to instrument; beam recall is 1.0 in every protocol, as expected "
        "for dose-driven damage {Liang2024}{EgertonNave2026}.")
    paper.para(
        f"Third, sample-versus-instrument separation is the limiting factor: {min(si)}–{max(si)} of the 30 cases "
        "are confused between these two classes across protocols (Table IV; Fig. 2b). In the selected candidate's "
        "out-of-fold errors they concentrate in periodic SrTiO_{3}, whose ≈4.4 px lattice period aliases drift and "
        "steps; in Si, where large unlogged drift also occurs in sample cases; and in low-dose apoferritin, where "
        f"a weak, late step resembles noise. The drop from LOSO ({_fmt(S_lo['score'])}) to L2SO "
        f"({_fmt(S_l2['score'])}) is driven by the contested F1 ({_fmt(S_lo['cf1'])} → {_fmt(S_l2['cf1'])}), showing how sensitive it is when two specimens are absent from training. Only 12 of 60 test "
        "predictions are instrument although the README states that classes are balanced, so instrument is "
        "probably under-predicted; predictions were not adjusted.")

    paper.heading("Limitations")
    paper.para(
        "(i) Only 30 labelled cases: one case moves accuracy by 3.3 points and the 95 % Wilson interval for "
        "70 % accuracy is 52–83 %; a 95 % accuracy target is not supported. (ii) S was designed after inspecting "
        "the same development cases; nested CV removes selection and pre-processing leakage but not this design "
        "optimism, so test performance may be lower. (iii) Shrinkage-LDA class scores are uncalibrated. "
        "(iv) LOSO folds are small and mof is decided by the prior. (v) All data come from one simulator, so "
        "transfer to experimental TEM is untested {RangelDaCosta2024}. (vi) All reported metrics are "
        "development-set estimates, not hidden-test performance.")

    paper.heading("Conclusion and Future Work")
    paper.para(
        "Encoding the pairwise temporal physics of change (steps versus dose-progressive change, measured against "
        "Poisson noise after stage-guided registration) lifts a classifier stuck near the public baseline to "
        f"nested challenge scores of {_fmt(S_l2['score'])}–{_fmt(S_lo['score'])} ({_fmt(S_rep['score'])} under "
        "repeated CV), with perfect beam recall. Future work should "
        "target sample-versus-instrument separation through lattice-aware registration for periodic crystals, "
        "explicit focus and astigmatism estimation {Schubert2024}, calibrated probabilities with abstention, and "
        "validation on experimental series.")

    paper.references(verified)
    BUILD.mkdir(exist_ok=True)
    paper.save(OUT_DOCX)
    return OUT_DOCX


def export_pdf(docx: Path = OUT_DOCX, pdf: Path = OUT_PDF) -> int:
    BUILD.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as tmp:
        subprocess.run([SOFFICE, "--headless", "--convert-to", "pdf", "--outdir", tmp, str(docx)], check=True,
                       capture_output=True, timeout=240)
        shutil.copy(Path(tmp) / (docx.stem + ".pdf"), pdf)
    return len(PdfReader(str(pdf)).pages)


def docx_text(path: Path = OUT_DOCX) -> str:
    doc = Document(str(path))
    parts = [p.text for p in doc.paragraphs]
    for t in doc.tables:
        parts += [c.text for row in t.rows for c in row.cells]
    return "\n".join(parts)


def audit(verified_dois: set[str], path: Path = OUT_DOCX) -> list[str]:
    """Citation and date audit on the DOCX text: every [n] resolves, every reference is cited, every DOI is in the
    verified bibliography, and no pre-2022 year appears anywhere in the paper."""
    text = docx_text(path)
    body, _, refs = text.partition("\nReferences\n")
    problems = []
    cited = set()
    for a, b in re.findall(r"\[(\d+)\](?:–\[(\d+)\])?", body):
        cited.update(range(int(a), int(b or a) + 1))
    listed = [int(m) for m in re.findall(r"^\[(\d+)\]", refs, flags=re.M)]
    if not refs or sorted(cited) != listed:
        problems.append(f"{path.name}: cited {sorted(cited)} vs listed {listed}")
    for year in re.findall(r"\b(1[89]\d\d|20[01]\d|202[01])\b", text):
        problems.append(f"{path.name}: pre-2022 year {year}")
    for doi in re.findall(r"doi: (\S+)", refs):
        if doi.rstrip(".").lower() not in verified_dois:
            problems.append(f"{path.name}: DOI {doi} is not in the verified 2022-2026 bibliography")
    return problems


def main() -> None:
    build()
    pages = export_pdf()
    print("docx:", OUT_DOCX, "| pdf pages (LibreOffice export of the docx):", pages)
    if pages != 2:
        raise SystemExit(f"paper is {pages} pages, not exactly 2")
    verified = json.loads((DOCS / "references" / "verified_references.json").read_text())
    problems = audit({r["doi"].lower() for r in verified if r.get("doi")})
    if problems:
        raise SystemExit("citation audit failed:\n  " + "\n  ".join(problems))
    print("two-column two-page paper: 2 pages, citation/date audit passed")


if __name__ == "__main__":
    main()
