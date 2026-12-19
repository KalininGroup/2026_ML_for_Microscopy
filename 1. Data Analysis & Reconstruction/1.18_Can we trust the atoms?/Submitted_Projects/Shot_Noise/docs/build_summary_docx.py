"""Build the 2-page report (docs/summary_1.18_trust_layer.docx). Run from anywhere; needs python-docx."""
import re
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
HERE = Path(__file__).resolve().parent; FIG = HERE.parent / "figures"; F = "Times New Roman"
doc = Document(); s = doc.sections[0]
s.page_width, s.page_height = Inches(8.5), Inches(11)
s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Inches(0.8)
def font(st, size, bold=None):
    st.font.name = F; st.font.size = Pt(size); st.font.bold = bold; st.font.color.rgb = RGBColor(0, 0, 0)
    rf = st.element.get_or_add_rPr().get_or_add_rFonts()
    for a in list(rf.attrib): del rf.attrib[a]
    for a in ("ascii", "hAnsi", "eastAsia", "cs"): rf.set(qn(f"w:{a}"), F)
font(doc.styles["Normal"], 10); font(doc.styles["Heading 1"], 14, True); font(doc.styles["List Number"], 10)
def fmt(p, b, a, keep=False):
    f = p.paragraph_format; f.space_before, f.space_after, f.line_spacing, f.keep_with_next = Pt(b), Pt(a), 1.0, keep
def runs(p, t, size=None):
    for part in re.split(r"(\*\*.+?\*\*|\[.+?\]\(.+?\))", t):
        m = re.fullmatch(r"\[(.+?)\]\((.+?)\)", part)
        if m:
            h = OxmlElement("w:hyperlink"); h.set(qn("r:id"), doc.part.relate_to(m[2], RT.HYPERLINK, is_external=True))
            r = p.add_run(m[1]); r.font.color.rgb = RGBColor(0x11, 0x55, 0xCC); r.font.underline = True; p._p.remove(r._r); h.append(r._r); p._p.append(h)
        elif part:
            bold = part.startswith("**") or None
            for k, piece in enumerate(re.split(r"(?<=SrTiO)(3)", part.strip("*") if bold else part)):
                r = p.add_run(piece); r.bold = bold; r.font.subscript = True if k % 2 else None
                if size: r.font.size = Pt(size)
        if part and size: r.font.size = Pt(size)
    return p
def para(t, align=AL.JUSTIFY, b=4, a=4, size=None, keep=False, style=None):
    p = runs(doc.add_paragraph(style=style), t, size); p.alignment = align; fmt(p, b, a, keep); return p
def head(t, new=False):
    h = doc.add_heading(t, 1); fmt(h, 0 if new else 8, 3, True); h.paragraph_format.page_break_before = new
def fig(name, w, cap):
    p = doc.add_paragraph(); p.alignment = AL.CENTER; p.add_run().add_picture(str(FIG / name), width=Inches(w)); fmt(p, 4, 2, True)
    para(cap, AL.JUSTIFY, 0, 6, 9)

para("**Can we trust the atoms? Ask the shot noise.**", AL.CENTER, 0, 3, 18)
para("Ishraque Zaman Borshon, Aerospace and Mechanical Engineering, University of Arizona", AL.CENTER, 0, 2)
para("Microscopy Hackathon 3, challenge 1.18  |  [Code](https://github.com/ishraque2008/can-we-trust-the-atoms)  |  [Video](https://youtu.be/7n934D828Mw)", AL.CENTER, 0, 2)
para("**Try it in your browser:** [interactive explorer](https://raw.githack.com/ishraque2008/can-we-trust-the-atoms/main/docs/index.html). Turn up the noise, then reveal the truth. Nothing to install.", AL.CENTER, 2, 4, 11)
head("Problem")
para("Atom finders return coordinates, but they do not say which ones to believe. On 4,848 held-out images, the starter's image confidence barely follows image quality (Spearman 0.26 against F1), and one in five of its most confident images fails. In Figure 1 it reports 99 atoms with 93% confidence, and 46 of them are noise. I did not train a better finder. A STEM image is a count of scattered electrons, so its noise follows known physics. That is enough to answer four questions: which atoms are real, how precisely each one is placed, which images can be used, and when to stop collecting frames.")
fig("report_fig1.png", 5.6, "**Figure 1.** One held-out synthetic image at dose level 9 of 12. (a) Atoms reported by the starter. (b) Atoms kept at 5σ, with 95% error circles drawn 3 times larger. (c) Circles at true size. In the whole image, 50 of 51 true positions lie inside their circle.")
head("What the starter's output shows")
para("Three observations set the design. First, at high noise most false atoms are bright noise pixels: in a 252-image subset, 78% of them stand less than 5σ above their local background. Second, the starter's confidence is the median prominence of its peaks against a noise estimate, so a field of noise peaks can look as confident as a field of atoms. Third, on the 10 real images, 96% of the “false” detections lie within 4 pixels of the image edge. They are cut-off columns that were not labelled. Ignoring a 2-pixel border raises precision from 0.924 to 0.996.")
head("Method")
para("The method wraps the unchanged finder and uses no labels when it runs.", keep=True)
for t in ("**Read the noise.** Fit variance = a × signal + b on each image with an Immerkær Laplacian estimator. On the synthetic data this recovers the dose within 3% at every level.",
          "**Test each atom.** A matched filter on the raw counts gives each peak a z-score. A peak stays only if z > 5. The image confidence is the fraction of peaks that stay.",
          "**Fit each atom.** A joint Gaussian fit of all columns, with neighbours subtracted, gives the positions. Each error circle starts from the Cramér-Rao bound, the best precision the dose allows, adds a 0.23-pixel systematic floor, and is scaled once on validation data (split conformal) to hold 95%.",
          "**Decide.** One acceptance threshold, set on 96 validation scenes with a one-sided Clopper-Pearson bound, limits the failure rate of accepted images to 5%. I count scenes, not images, because the 12 dose versions of one scene are not independent.",
          "**Handle scan noise.** Real STEM noise is correlated along the scan. There the error bars come from the scatter between repeated frames, and an agent keeps imaging until they meet the target."):
    q = para(t, AL.JUSTIFY, 2, 2, style="List Number"); cs = OxmlElement("w:contextualSpacing"); cs.set(qn("w:val"), "0"); q._p.get_or_add_pPr().append(cs)
para("**Data.** ParticleLocSeg: 500 synthetic scenes at 12 dose levels (96 scenes for validation, 404 for testing) and 10 real images. For physical units I used a noise-free image of an SrTiO3 grain boundary from the TEM-view simulator (337 columns, 22.3 pm per pixel) and added noise with known statistics. I froze every setting on the validation scenes before the test, and the challenge's own evaluator scored the ParticleLocSeg images.")
head("Results", new=True)
rows = [("Held-out test", "Starter", "This work"),
        ("Failures among the 25% most confident images, raw finder", "19.1%", "0.5%"),
        ("Link between confidence and F1 (Spearman), raw / Gaussian finder", "0.26 / 0.04", "0.89 / 0.47"),
        ("Telling real atoms from false ones (AUROC), raw / Gaussian", "0.65 / 0.47", "0.94 / 0.86"),
        ("Images accepted at a certified 5% failure limit, raw / Gaussian", "none", "65% / 95%"),
        ("F1 score, raw finder", "0.829", "0.923"),
        ("Mean position error in pixels, raw / Gaussian", "0.738 / 0.461", "0.349 / 0.346"),
        ("Real images: mean distance to labels in pixels", "0.410", "0.208"),
        ("95% circles that hold the truth, synthetic / real", "none given", "94.2% / 96%")]
t = doc.add_table(rows=len(rows), cols=3); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
for col, w in zip(t.columns, (4.3, 1.2, 1.3)): col.width = Inches(w)
for i, r in enumerate(rows):
    for j, (c, w) in enumerate(zip(r, (4.3, 1.2, 1.3))):
        cell = t.cell(i, j); cell.width = Inches(w); p = cell.paragraphs[0]; runs(p, f"**{c}**" if i == 0 or j == 2 else c, 10)
        p.alignment = AL.LEFT if j == 0 else AL.CENTER; fmt(p, 1, 1, i < len(rows) - 1)
para("**Physical check.** No unbiased method can beat the Cramér-Rao bound, so beating it would reveal a bug or leaked labels. None of the 1,209 images I checked did. My fit reaches about 1.3 times the bound, against 1.8 to 2.9 times for the starter's Gaussian finder. The dose, not the algorithm, now sets most of the error: halving it needs about four times the electrons.", b=8)
para("**Denoisers.** I put four common denoisers through the same finder and test. None beat the bound. BM3D came closest (1.5 times). Non-local means erased real columns at low dose, and total variation kept the columns but moved them by 0.65 pixels on average.")
head("Why the error bars matter: when to stop imaging")
para("Picometre shifts of atom columns are the basis of strain, polarization and octahedral-tilt maps, and such a map is only as good as the error bar on each column. With scan noise on the SrTiO3 image, single-image 95% error bars held the true position only 21% of the time. Error bars from repeated frames held it 94% of the time (Figure 2a). The two agreed when I removed the correlation. This decides when to stop. The task was 90% of columns within 4 pm at 95% confidence. An agent that trusts single images stopped after 3 frames, claiming 3.2 pm when the true error was 9.7 pm, and failed all 8 runs. My agent stopped at 32 frames and passed all 8, at half the dose of the fixed plan that is safe (64 frames).")
fig("report_fig2.png", 6.9, "**Figure 2.** Simulated SrTiO3. (a) How often 95% error bars hold the true position. (b) Claimed and true 95% error. Rings: where each agent stops, at 3 and 32 frames. (The video checks every frame and stops at 27.)")
head("What did not work, and limits")
para("Two ways to estimate scan noise from a single image beat the Cramér-Rao bound in 8 to 30% of synthetic images, so I dropped them; the method needs repeated frames. Only the 95% circles are calibrated, not the 68% ones, because the errors have heavy tails. With 96 calibration scenes, the smallest failure rate I can certify is about 2.4%. Synthetic images have no pixel size, so their errors stay in pixels. I added the scan noise myself, because the simulator returned noise-free images.")
head("What a microscopist gets")
para("Instead of “99 atoms found”, the report says: 53 atoms are supported at 5σ, each with a 95% error circle, and this image fails the 5% rule, so collect more frames. At the microscope, it says when there is enough data. The next step is a test on repeated frames of a real sample. (Data: Eliasson and Erni, 2024. Simulator: TEM-view, dos Reis, 2026.)")
c = doc.core_properties; c.title, c.author, c.comments = "Can we trust the atoms? Ask the shot noise.", "Ishraque Zaman Borshon", ""
doc.save(HERE / "summary_1.18_trust_layer.docx")
