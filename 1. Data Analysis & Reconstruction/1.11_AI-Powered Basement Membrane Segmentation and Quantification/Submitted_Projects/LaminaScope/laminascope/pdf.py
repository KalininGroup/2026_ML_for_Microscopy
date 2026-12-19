"""The PDF report, and the small PDF writer it is built with.

No PDF library is needed: the writer below produces plain PDF 1.4 with the two built-in Helvetica fonts,
JPEG pictures and clickable links. Text stays selectable and searchable.
"""
from __future__ import annotations

import datetime
import io
import zlib

import numpy as np
from PIL import Image

from . import __version__

A4 = (595.28, 841.89)
# Helvetica advance widths (per 1000 units of font size) for the printable ASCII characters, 32..126.
_ASCII_W = [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556, 556,
            556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833,
            722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556,
            556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334,
            260, 334, 584]
_W = {chr(32 + i): w for i, w in enumerate(_ASCII_W)}
# characters the built-in fonts cannot show (anything outside Windows-1252) are spelt out where that is safe
_SUBST = {"≥": ">=", "≤": "<=", "→": "->", "←": "<-", "−": "-", "‐": "-", "‑": "-", "\u2009": " ", "\u00a0": " ", "\u202f": " ",
          "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "κ": "kappa", "λ": "lambda", "μ": "µ", "Δ": "Delta",
          "≈": "~", "∼": "~", "′": "'", "″": '"', "ﬁ": "fi", "ﬂ": "fl"}
BLACK, GREY, BLUE = (0, 0, 0), (0.4, 0.4, 0.4), (0.04, 0.34, 0.82)
LEVEL_COLOR = {"good": (0.10, 0.50, 0.22), "care": (0.60, 0.40, 0.0), "poor": (0.70, 0.14, 0.09)}


def _clean(s: str) -> str:
    s = str(s)
    for a, b in _SUBST.items():
        s = s.replace(a, b)
    return s.encode("cp1252", "replace").decode("cp1252")


def _enc(s: str) -> bytes:
    return _clean(s).encode("cp1252").replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def text_width(s: str, size: float, bold: bool = False) -> float:
    return sum(_W.get(ch, 556) for ch in s) * size / 1000.0 * (1.07 if bold else 1.0)


class Pdf:
    def __init__(self, title: str = "", margin: float = 48.0):
        self.w, self.h = A4
        self.m = margin
        self.title = title
        self.pages: list[dict] = []
        self.images: list[tuple[bytes, int, int]] = []
        self.new_page()

    # -------------------------------------------------------------------------------- layout
    @property
    def width(self) -> float:
        return self.w - 2 * self.m

    def new_page(self):
        self.pages.append({"ops": [], "links": []})
        self.y = self.h - self.m

    def ensure(self, need: float):
        """Start a new page unless ``need`` points still fit above the footer."""
        if self.y - need < self.m + 18:
            self.new_page()

    def _op(self, b: bytes):
        self.pages[-1]["ops"].append(b)

    def wrap(self, s: str, size: float, width: float, bold: bool = False) -> list[str]:
        out = []
        for para in _clean(s).split("\n"):
            line = ""
            for word in para.split(" "):
                trial = word if not line else line + " " + word
                if text_width(trial, size, bold) <= width:
                    line = trial
                    continue
                if line:
                    out.append(line)
                while text_width(word, size, bold) > width:               # a word longer than a line (a URL): cut it
                    k = len(word)
                    while k > 1 and text_width(word[:k], size, bold) > width:
                        k -= 1
                    out.append(word[:k])
                    word = word[k:]
                line = word
            out.append(line)
        return out

    def text_at(self, x: float, y: float, s: str, size: float = 10, bold: bool = False, color=BLACK):
        self._op(b"BT /F%d %.1f Tf %.3f %.3f %.3f rg %.2f %.2f Td (%s) Tj ET" % (2 if bold else 1, size, *color, x, y, _enc(s)))

    def para(self, s: str, size: float = 10, bold: bool = False, color=BLACK, indent: float = 0, width: float | None = None,
             after: float = 4, link: str | None = None, x: float | None = None):
        x = self.m + indent if x is None else x
        width = (self.width - indent) if width is None else width
        lh = size * 1.36
        for line in self.wrap(s, size, width, bold):
            self.ensure(lh)
            self.y -= lh
            self.text_at(x, self.y, line, size, bold, color)
            if link and line:
                self.pages[-1]["links"].append((x, self.y - 2, x + text_width(line, size, bold), self.y + size, link))
        self.y -= after

    def heading(self, s: str, size: float = 13):
        self.ensure(46)
        self.y -= 12
        self.para(s, size, bold=True, after=2)
        self.rule()
        self.y -= 4

    def rule(self, grey: float = 0.78):
        self._op(b"%.2f %.2f %.2f RG 0.6 w %.2f %.2f m %.2f %.2f l S" % (grey, grey, grey, self.m, self.y, self.w - self.m, self.y))

    def box(self, s: str, size: float = 9.5, fill=(1.0, 0.965, 0.84)):
        lines = self.wrap(s, size, self.width - 16)
        h = len(lines) * size * 1.36 + 12
        self.ensure(h)
        self._op(b"%.3f %.3f %.3f rg %.2f %.2f %.2f %.2f re f" % (*fill, self.m, self.y - h, self.width, h))
        y = self.y - 6
        for line in lines:
            y -= size * 1.36
            self.text_at(self.m + 8, y, line, size)
        self.y -= h + 6

    def rows(self, rows: list[tuple[str, str]], label_w: float = 215.0, size: float = 9.5):
        """A two-column table: what was measured, and the value."""
        lh = size * 1.36
        for label, value in rows:
            a = self.wrap(label, size, label_w - 8, bold=True)
            b = self.wrap(value, size, self.width - label_w)
            h = max(len(a), len(b)) * lh + 5
            self.ensure(h)
            for k, line in enumerate(a):
                self.text_at(self.m, self.y - (k + 1) * lh, line, size, bold=True, color=(0.25, 0.25, 0.25))
            for k, line in enumerate(b):
                self.text_at(self.m + label_w, self.y - (k + 1) * lh, line, size)
            self.y -= h
            self.rule(0.9)

    def add_image(self, pil: Image.Image) -> int:
        buf = io.BytesIO()
        pil.convert("RGB").save(buf, format="JPEG", quality=86)
        self.images.append((buf.getvalue(), pil.width, pil.height))
        return len(self.images) - 1

    def image(self, pil: Image.Image, width: float | None = None, x: float | None = None, advance: bool = True) -> float:
        width = self.width if width is None else width
        h = width * pil.height / pil.width
        if advance:
            self.ensure(h + 4)
        n = self.add_image(pil)
        x = self.m if x is None else x
        self._op(b"q %.2f 0 0 %.2f %.2f %.2f cm /Im%d Do Q" % (width, h, x, self.y - h, n))
        if advance:
            self.y -= h + 6
        return h

    # -------------------------------------------------------------------------------- writing
    def save(self, path: str, footer: str = "", only_page: int | None = None) -> int:
        pages = self.pages if only_page is None else [self.pages[only_page]]
        objs: list[bytes] = []

        def add(body: bytes) -> int:
            objs.append(body)
            return len(objs)

        add(b"")                                         # 1 catalog, filled in below
        add(b"")                                         # 2 page tree
        for name in (b"Helvetica", b"Helvetica-Bold"):   # 3, 4
            add(b"<< /Type /Font /Subtype /Type1 /BaseFont /%s /Encoding /WinAnsiEncoding >>" % name)
        img_ids = [add(b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceRGB /BitsPerComponent 8 "
                       b"/Filter /DCTDecode /Length %d >>\nstream\n%s\nendstream" % (w, h, len(data), data))
                   for data, w, h in self.images]
        xobj = b" ".join(b"/Im%d %d 0 R" % (k, i) for k, i in enumerate(img_ids))
        page_ids = []
        for k, page in enumerate(pages):
            # paint the paper white first: some renderers show an unpainted page as transparent or black
            ops = [b"1 1 1 rg 0 0 %.2f %.2f re f" % (self.w, self.h)] + list(page["ops"])
            if footer:
                text = f"{footer}   ·   page {k + 1} of {len(pages)}"
                ops.append(b"BT /F1 7.5 Tf 0.45 0.45 0.45 rg %.2f %.2f Td (%s) Tj ET" % (self.m, self.m - 16, _enc(text)))
            stream = zlib.compress(b"\n".join(ops))
            content = add(b"<< /Length %d /Filter /FlateDecode >>\nstream\n%s\nendstream" % (len(stream), stream))
            annots = b" ".join(b"<< /Type /Annot /Subtype /Link /Rect [%.2f %.2f %.2f %.2f] /Border [0 0 0] "
                               b"/A << /S /URI /URI (%s) >> >>" % (x0, y0, x1, y1, _enc(url)) for x0, y0, x1, y1, url in page["links"])
            page_ids.append(add(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.2f %.2f] /Contents %d 0 R /Annots [%s] "
                                b"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> /XObject << %s >> >> >>"
                                % (self.w, self.h, content, annots, xobj)))
        info = add(b"<< /Title (%s) /Producer (LaminaScope %s) /CreationDate (D:%s) >>"
                   % (_enc(self.title), __version__.encode(), datetime.datetime.now().strftime("%Y%m%d%H%M%S").encode()))
        objs[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
        objs[1] = b"<< /Type /Pages /Count %d /Kids [%s] >>" % (len(page_ids), b" ".join(b"%d 0 R" % i for i in page_ids))
        out = io.BytesIO()
        out.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = []
        for i, body in enumerate(objs, start=1):
            offsets.append(out.tell())
            out.write(b"%d 0 obj\n%s\nendobj\n" % (i, body))
        xref = out.tell()
        out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1))
        for off in offsets:
            out.write(b"%010d 00000 n \n" % off)
        out.write(b"trailer\n<< /Size %d /Root 1 0 R /Info %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, info, xref))
        with open(path, "wb") as f:
            f.write(out.getvalue())
        return len(pages)


# ----------------------------------------------------------------------------------------------
# The report
# ----------------------------------------------------------------------------------------------
def build_report(image: np.ndarray, res, discovery=None, volume=None, reviewed: dict | None = None, papers=None,
                 max_thumbs: int = 18) -> tuple[Pdf, dict]:
    """Lay out the report. ``reviewed`` maps flag id -> 'accepted' / 'rejected'; ``papers`` are the papers the
    user saved in the literature side bar."""
    from .analysis import FLAG_KINDS, FLAG_LABEL
    from .explain import EXPERIMENTAL_NOTE, FLAG_EXPLAIN, metric_table, trust_notes
    from .export import DISCLAIMER, _fmt, findings
    from .literature import best_sentences
    from .render import flag_thumbnail, overview

    reviewed, papers = reviewed or {}, list(papers or [])
    s, p = res.summary, res.params
    doc = Pdf(title=f"Basal lamina report: {res.name}")
    doc.y -= 4
    doc.para(f"Basal lamina report: {res.name}", 17, bold=True, after=2)
    doc.para(f"LaminaScope {__version__}  ·  {datetime.datetime.now():%Y-%m-%d %H:%M}  ·  organ: {res.organ or 'not given'}  ·  "
             f"sample: {res.sample or 'not given'}  ·  lamina marked by: {res.source or 'not recorded'}", 8.5, color=GREY, after=8)
    doc.box(DISCLAIMER)

    doc.heading("Measurements")
    table = metric_table(res)
    for section in dict.fromkeys(r[0] for r in table):
        doc.ensure(40)
        doc.para(section, 9.5, bold=True, color=(0.3, 0.3, 0.3), after=1)
        doc.rule(0.9)
        doc.rows([(label, value) for sec, label, value, _ in table if sec == section], label_w=170, size=9)
        doc.y -= 4
    doc.para(EXPERIMENTAL_NOTE, 8, color=GREY)

    doc.heading("How far to trust these numbers")
    for level, text in trust_notes(s, res.px_nm):
        lh = 9.5 * 1.36
        doc.ensure(lh)
        doc.text_at(doc.m, doc.y - lh, level.upper(), 9.5, bold=True, color=LEVEL_COLOR[level])
        doc.para(text, 9.5, indent=40, after=2)

    ov = overview(image, res, width=1300)
    doc.ensure(46 + 18 + 250)                           # keep the heading and a usefully large picture together
    doc.heading("Overview")
    doc.para("Line colour: apparent thickness, blue (thin) to red (thick). Dashed grey: traced but not measured. "
             "Circles: flagged sites.", 8.5, color=GREY)
    w = min(doc.width, (doc.y - doc.m - 28) * ov.width / ov.height)      # as large as the rest of the page allows
    doc.image(ov, width=w, x=doc.m + (doc.width - w) / 2)

    # ---- flags ------------------------------------------------------------------------------
    doc.heading("Flagged sites")
    table = []
    for kind in FLAG_KINDS:
        fl = [f for f in res.flags if f.kind == kind]
        if fl and kind != "uncertain_gap":
            acc = sum(1 for f in fl if reviewed.get(f.id) == "accepted")
            rej = sum(1 for f in fl if reviewed.get(f.id) == "rejected")
            verdict = f"   (reviewer: {acc} accepted, {rej} rejected)" if acc or rej else "   (not reviewed)"
            table.append((FLAG_LABEL[kind], f"{len(fl)}{verdict}"))
    if table:
        doc.rows(table, label_w=130)
    else:
        doc.para("No sites were flagged.", 9.5)
    doc.para(f"{s['n_possible_gaps']} unclear stretches (no edge visible) are not listed here; they count in the lower "
             "continuity figure.", 8.5, color=GREY)
    keep = [f for f in res.flags if f.kind != "uncertain_gap" and reviewed.get(f.id) != "rejected"]
    keep.sort(key=lambda f: (reviewed.get(f.id) != "accepted", f.id))
    shown = keep[:max_thumbs]
    if shown:
        left_out = f" The first {len(shown)} of {len(keep)} are shown." if len(keep) > len(shown) else ""
        doc.para("Each picture is centred on a flagged site. Sites rejected in review are left out; accepted ones come first."
                 + left_out, 8.5, color=GREY)
    gap, cols = 10.0, 3
    cw = (doc.width - gap * (cols - 1)) / cols
    for r0 in range(0, len(shown), cols):
        row = shown[r0:r0 + cols]
        caps = []
        for f in row:
            verdict = reviewed.get(f.id) or "not reviewed"
            caps.append(doc.wrap(f"{f.note} Confidence: {f.confidence}; {verdict}.", 7.5, cw)[:5])
        h = cw + 14 + max(len(c) for c in caps) * 7.5 * 1.36 + 10
        doc.ensure(h)
        for k, f in enumerate(row):
            x = doc.m + k * (cw + gap)
            doc.image(flag_thumbnail(image, res, f, size=330), width=cw, x=x, advance=False)
            y = doc.y - cw - 11
            doc.text_at(x, y, f"{FLAG_LABEL[f.kind]} #{f.id}", 8.5, bold=True)
            for j, line in enumerate(caps[k]):
                doc.text_at(x, y - (j + 1) * 7.5 * 1.36, line, 7.5, color=(0.25, 0.25, 0.25))
        doc.y -= h
    kinds_present = [k for k in FLAG_KINDS if k != "uncertain_gap" and any(f.kind == k for f in res.flags)]
    if kinds_present:
        doc.heading("What each flag means", 11.5)
        doc.rows([(FLAG_LABEL[k], f"{FLAG_EXPLAIN[k][0]} Could also be: {FLAG_EXPLAIN[k][2]}") for k in kinds_present],
                 label_w=110, size=8.5)

    # ---- stack and pattern groups -----------------------------------------------------------
    if volume is not None:
        v = volume.summary
        doc.heading(f"Stack ({v['n_slices']} slices, {_fmt(v['z_spacing_nm'], ' nm')} apart)")
        rows = [("Apparent thickness, median over all slices", _fmt(v["thickness_apparent_median_nm"], " nm")),
                ("Share of all points with a measured thickness", _fmt(v["measured_fraction_pct"], " %")),
                ("Membrane area", _fmt(v["membrane_area_um2"], " µm²", 2)),
                ("Unclear stretches seen in one slice only / in two or more / confirmed as gaps",
                 f"{v['n_gaps_single_slice']} / {v['n_gaps_persistent']} / {v['n_gaps_confirmed']}")]
        if p.show_tilt_correction:
            rows += [("Thickness, tilt-corrected (experimental)", _fmt(v["thickness_corrected_median_nm"], " nm")),
                     ("Median tilt (experimental)", _fmt(v["tilt_median_deg"], "°"))]
        doc.rows(rows)
        doc.para("The measurements above this section are for the slice that was open when the report was made.", 8.5, color=GREY)
    if discovery is not None and discovery.n_clusters:
        doc.heading("Groups of similar stretches (experimental)")
        doc.para("Stretches of membrane grouped by thickness, evenness, curvature and profile shape, without supervision. "
                 "A group is a likeness, not a diagnosis. " + (discovery.note or ""), 8.5, color=GREY)
        doc.rows([(f"Group {c['id'] + 1}: {c['n']} windows ({c['share_pct']:.0f} %)",
                   f"median {c['thickness_median_nm']:.0f} nm; {c['description']}") for c in discovery.clusters], label_w=170)

    # ---- literature -------------------------------------------------------------------------
    doc.heading("Literature saved during review")
    if not papers:
        doc.para("No papers were saved. Papers found in the literature side bar appear here once 'save for report' is "
                 "clicked on them.", 9.5)
    else:
        doc.para("Found with the Valency paper search and kept by the user. Titles, authors and abstract sentences are as "
                 "the search returned them. Whether a paper applies to this tissue is for the reader to judge.", 8.5, color=GREY)
        for k, paper in enumerate(papers, 1):
            doc.ensure(52)
            doc.para(f"{k}.  {paper.title}", 10, bold=True, after=1)
            meta = "  ·  ".join(b for b in (paper.authors, paper.year, paper.venue) if b)
            if meta:
                doc.para(meta, 9, indent=16, after=1)
            if paper.link():
                doc.para(paper.link(), 9, color=BLUE, indent=16, after=1, link=paper.link())
            if paper.abstract:
                doc.para("From the abstract: " + best_sentences(paper.abstract, paper.found_by or paper.title, n=2, max_chars=520),
                         8.5, indent=16, after=1)
            if paper.found_by:
                doc.para(f"Found by searching: {paper.found_by}", 8, color=GREY, indent=16, after=7)

    # ---- how it was made --------------------------------------------------------------------
    doc.heading("How to read this", 11.5)
    for c in findings(res)["caveats"]:
        doc.para("–  " + c, 8.5, after=2)
    on = lambda b: "on" if b else "off"
    doc.para(f"Settings: an edge counts from {p.boundary_z:g} sigma; shortest unclear stretch {p.min_gap_nm:g} nm; thickening from "
             f"{p.thick_ratio:g} x and thinning below {p.thin_ratio:g} x the reference. Experimental parts: lamina rara / densa "
             f"{on(p.split_layers)}, extra flags {on(p.experimental_flags)}, tilt correction {on(p.show_tilt_correction)}.",
             8.5, color=GREY, after=2)
    return doc, {"flags_shown": len(shown), "flags_total": len(keep), "papers": len(papers)}


def pdf_report(path: str, image: np.ndarray, res, discovery=None, volume=None, reviewed: dict | None = None,
               papers=None) -> dict:
    """Write the PDF report. Returns what went into it (pages, flags shown, papers)."""
    doc, info = build_report(image, res, discovery, volume, reviewed, papers)
    info["pages"] = doc.save(path, footer=f"LaminaScope {__version__}  ·  research use only, not diagnostic  ·  {res.name}")
    return info
