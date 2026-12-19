"""Figure 1 and the two-page summary (summary/summary.docx). Figure 2 comes from creep.py.

Run: python summary_doc.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from load import PROCESSED, ROOT
from model import Case, switching_frame

FIG1 = ROOT / "figures" / "summary_maps.png"
FIG2 = ROOT / "figures" / "hh_wall_displacement.png"
OUT = ROOT / "summary" / "summary.docx"


def figure_maps():
    c, z = Case("HH"), np.load(PROCESSED / "model_grain.npz")
    n = len(c.bias)
    plt.rcParams.update({"font.family": "Arial", "font.size": 11})
    panels = [("Measured", np.where(c.cls == 1, c.k, np.where(c.cls == 2, n, -1))),
              ("Uniform field", switching_frame(z["HH_uni"], n)),
              ("Field per grain", switching_frame(z["HH_grn"], n))]
    fig, ax = plt.subplots(1, 3, figsize=(8.6, 3.5), layout="constrained", sharey=True)
    ext = [0, c.gb.shape[1] * c.px / 1000, 0, c.gb.shape[0] * c.px / 1000]
    kw = dict(origin="lower", extent=ext, interpolation="nearest")
    for a, (t, k) in zip(ax, panels):
        k = np.where(c.eligible, k, -1)
        bg = np.where(c.gb, 2, np.where(k < 0, 0, np.where(k >= n, 1, np.nan)))
        a.imshow(bg, cmap=ListedColormap(["#e6e6e6", "#000000", "#d62728"]), vmin=0, vmax=2, **kw)
        im = a.imshow(np.where((k > 0) & (k < n), c.bias[np.clip(k, 0, n - 1)], np.nan), cmap="viridis",
                      vmin=c.bias.min(), vmax=c.bias.max(), **kw)
        a.set(title=t, xlabel="x (µm)")
    ax[0].set_ylabel("y (µm)")
    fig.colorbar(im, ax=ax, label="Switching bias (V)", shrink=0.8)
    fig.legend(handles=[Patch(color="#e6e6e6", label="Favored at start or unclear"),
                        Patch(color="#000000", label="Not switched"),
                        Patch(color="#d62728", label="Grain boundary")],
               loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(FIG1, dpi=220)
    plt.close(fig)


def add(par, text):
    """*italic*, **bold**, _{subscript}, [[to fill in]], <text|url>."""
    import re
    for part in re.split(r"(\*\*.+?\*\*|\*.+?\*|_\{.+?\}|\[\[.+?\]\]|<[^|<>]+\|[^<>]+>)", text):
        if part.startswith("**"):
            par.add_run(part[2:-2]).bold = True
        elif part.startswith("*"):
            par.add_run(part[1:-1]).italic = True
        elif part.startswith("_{"):
            par.add_run(part[2:-1]).font.subscript = True
        elif part.startswith("[["):
            par.add_run(part[1:-1]).font.highlight_color = WD_COLOR_INDEX.YELLOW
        elif part.startswith("<") and "|" in part:
            link(par, *part[1:-1].split("|"))
        elif part:
            par.add_run(part)
    return par


def link(par, text, url):
    """Clickable text, blue and underlined."""
    h = OxmlElement("w:hyperlink")
    h.set(qn("r:id"), par.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
    r = par.add_run(text)
    r.font.color.rgb, r.font.underline = RGBColor(0x05, 0x63, 0xC1), True
    h.append(r._r)
    par._p.append(h)


def document():
    """Page, font and text style follow the author's response letter (A4, Times New Roman 12, justified)."""
    d = Document()
    s = d.sections[0]
    s.page_width, s.page_height = Inches(8.27), Inches(11.69)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Inches(1)
    for name, size, before, after in (("Normal", 12, 0, 0), ("Title", 14, 0, 4), ("Heading 1", 12, 6, 0), ("Caption", 11, 0, 6)):
        st = d.styles[name]
        st.font.name, st.font.size, st.font.color.rgb = "Times New Roman", Pt(size), RGBColor(0, 0, 0)
        st.font.bold, st.font.italic = name in ("Title", "Heading 1"), False
        rf = st.element.get_or_add_rPr().get_or_add_rFonts()
        for a in list(rf.attrib):
            if "Theme" in a:
                del rf.attrib[a]
        for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rf.set(qn(a), "Times New Roman")
        st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(before), Pt(after)
        st.paragraph_format.line_spacing = 1.0
        st.paragraph_format.alignment = (WD_ALIGN_PARAGRAPH.CENTER if name in ("Title", "Caption")
                                         else WD_ALIGN_PARAGRAPH.JUSTIFY)
    for b in d.styles["Title"].element.findall(".//" + qn("w:pBdr")):
        b.getparent().remove(b)

    def p(text, style=None, align=None):
        q = add(d.add_paragraph(style=style), text)
        if align is not None:
            q.alignment = align
        return q

    def picture(path, caption, alt, width):
        q = d.add_paragraph()
        q.alignment, q.paragraph_format.keep_with_next = WD_ALIGN_PARAGRAPH.CENTER, True
        q.paragraph_format.space_before = Pt(4)
        q.add_run().add_picture(str(path), width=Inches(width))._inline.docPr.set("descr", alt)
        p(caption, "Caption")

    center = WD_ALIGN_PARAGRAPH.CENTER
    p("Grain-Dependent Ferroelectric Domain Growth in PZT Ceramics", "Title")
    p("Zexu Chen, The Ohio State University (Microscopy Hackathon 3, Challenge 2.1)", align=center)

    p("Introduction", "Heading 1")
    p("The purpose of this work is to determine what controls where and when a ferroelectric domain switches in lead zirconate titanate (PZT) ceramics under "
      "an applied tip bias. The domain wall motion is measured from time-resolved piezoresponse force microscopy (PFM) images and "
      "compared with a phase-field model that takes the first measured image as input. The results show that switching "
      "occurs mainly by the growth of pre-existing domains, and that the growth rate varies from grain to grain and depends on the bias history.")

    p("Experimental observations", "Heading 1")
    p("Two image series are considered. Series HH (10 µm, 39 frames) covers 1 to 11.5 V with several intermediate "
      "decreases in bias, and the first 11 frames of series CC (4 µm, 0 to 5 V) are used as an independent test. The polarization "
      "sign that grows under positive bias is referred to as favored. In HH, 98.9% of the newly switched area is connected to the "
      "favored area of the previous frame, while the same patches placed at random give only 15%. The corresponding values in CC are "
      "98.1% and 33%. Switching is therefore dominated by domain growth, and the switching bias increases with the distance from the initial domain walls, with a "
      "rank correlation of +0.46 in HH and +0.48 in CC.")
    p("The domain wall velocity is not determined by the bias alone. As shown in Figure 2, the walls advance by 5 to 20 nm per frame "
      "(about 6 min) on average. When the same bias is applied again, the velocity at the last visit is about half of that at the first "
      "visit (median ratio of 0.53 for 13 bias values), which suggests that weakly pinned wall segments move first. "
      "However, the walls still advance by 7.9 nm per frame when the bias is below its earlier maximum (frames 22 to 31), "
      "which is much larger than the noise level of 0.04 nm. In total, 37% of the switched area switches without a new maximum in bias. "
      "The surface height also increases by 0.2 to 0.3 nm per frame around switching relative to the unswitched neighbors, which suggests a "
      "ferroelastic contribution, although scan line flattening may also play a role.")
    picture(FIG1, "Figure 1. Measured and simulated switching bias in series HH.",
            "Maps of switching bias: measured, model with uniform field, model with a field per grain", 5.6)

    p("Phase-field model", "Heading 1")
    p("A two-dimensional time-dependent Ginzburg–Landau (TDGL) model is developed and solved with our own C code. In reduced units, "
      "the polarization *p* evolves according to")
    p("∂*p*/∂*t* = *a*(**x**)(*p* − *p*³) + *κ*∇²*p* + *m*_{g}*βV*(*t*),", align=center)
    p("where *V*(*t*) is the measured bias sequence, *β* converts the bias to the field, and *a*(**x**) is a random well depth that pins the "
      "domain walls. The field factor *m*_{g} describes the share of the field that drives switching in grain *g*, which is similar to "
      "the Schmid factor. Domain walls cannot cross the grain boundaries, which are traced from the topography. "
      "Five parameters, i.e., *β*, the amplitude and correlation length of *a*(**x**), and *m*_{g} of two grains, are fitted to the area fraction of "
      "each grain. The switching sequence of the pixels is not used.")

    p("Results and discussion", "Heading 1")
    p("The fitted field factors are 1 for the central grain (by definition), 0.70 for the bottom grain, and 0.36 for the right grain. "
      "As shown in Figure 1 and Table 1, the model with a field factor for each grain reproduces the large unswitched area in the right grain, "
      "while the model with a uniform field does not. It also gives a better prediction of the switching sequence, with a rank correlation of "
      "+0.52 compared to +0.39 obtained from the distance to the initial domains alone.")
    q = p("Table 1. Comparison between the measurement and the simulations for series HH.", "Caption")
    q.paragraph_format.space_before, q.paragraph_format.space_after, q.paragraph_format.keep_with_next = Pt(4), Pt(1), True
    rows = [("", "Measured", "Uniform field", "Field per grain"),
            ("Error of area fraction (weighted rms)", "–", "0.074", "0.042"),
            ("Final fraction (central / right / bottom)", "0.92 / 0.69 / 1.00", "0.91 / 0.93 / 1.00", "0.99 / 0.67 / 0.99"),
            ("Rank correlation of switching sequence", "–", "+0.40", "+0.52"),
            ("Switched without a new bias maximum", "0.37", "0.51", "0.16")]
    widths = [2.5, 1.25, 1.25, 1.25]
    t = d.add_table(len(rows), 4, style="Table Grid")
    t.autofit = False
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        t.rows[i]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for j, v in enumerate(row):
            cell = t.cell(i, j)
            cell.width = t.columns[j].width = Inches(widths[j])
            q = cell.paragraphs[0]
            q.paragraph_format.keep_with_next = i < len(rows) - 1
            q.alignment = center if j else WD_ALIGN_PARAGRAPH.LEFT
            r = q.add_run(v)
            r.font.size, r.bold = Pt(10), i == 0
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    q = p("The main difference between the model and the measurement is the motion after the bias is decreased. In frames 22 to 31, the simulated walls "
          "advance by only 3.1 nm per frame (Figure 2; 0.6 to 4.1 nm for five random pinning fields). Adding thermal noise, with the parameters "
          "fitted to frames 1 to 19, did not improve the prediction of this motion. Its origin is therefore still open, and an effect of "
          "repeated scanning cannot be excluded.")
    q.paragraph_format.space_before = Pt(6)
    picture(FIG2, "Figure 2. Average wall displacement in series HH versus frame and bias (measured).",
            "Wall displacement per frame against frame number and against bias", 5.1)

    p("Limitations", "Heading 1")
    p("The field factors are fitted and have not been verified by orientation measurements, so a difference in wall mobility "
      "among the grains cannot be excluded. For CC, the model with the parameters from HH and "
      "*m*_{g} = 1 gives a favored fraction of 0.43 at 5 V compared to the measured value of 0.53, and its rank correlation "
      "(+0.28) is lower than that of the distance alone (+0.47). Orientation measurements and repeated scans at constant bias would "
      "help to clarify these points.")

    p("Data, code, and disclosure", "Heading 1")
    p("The data are from R. Proksch (Zenodo, <doi 10.5281/zenodo.23320090|https://doi.org/10.5281/zenodo.23320090>). The code is available at "
      "<github.com/chen1923/mic-hackathon3-pzt-domains|https://github.com/chen1923/mic-hackathon3-pzt-domains>, "
      "and the video at <youtu.be/W79L0ZIla3Y|https://youtu.be/W79L0ZIla3Y>. "
      "The image analysis and the first model version were completed on December 14, before the official start. "
      "An AI coding assistant was used for code, analysis, and text.", align=WD_ALIGN_PARAGRAPH.LEFT)
    d.core_properties.title = "Grain-Dependent Ferroelectric Domain Growth in PZT Ceramics"
    d.core_properties.author = "Zexu Chen"
    d.core_properties.comments = ""
    d.save(OUT)


if __name__ == "__main__":
    figure_maps()
    document()
