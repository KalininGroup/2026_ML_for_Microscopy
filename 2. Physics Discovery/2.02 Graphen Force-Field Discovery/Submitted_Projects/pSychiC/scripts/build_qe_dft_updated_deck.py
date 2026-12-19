"""Build a 7-slide editorial presentation in presentation_qe_dft/ updated with
Roar Collab QE PBE+D3 Multi-Head MACE-FT Stage-2 (Epoch 143) benchmarks.

Outputs:
  presentation_qe_dft/Challenge_2_2_QE_DFT_MACE_Deck.pptx
"""

from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


PRES_DIR = Path(__file__).resolve().parent
FIGS_DIR = PRES_DIR / "figs"
OUT_PPTX = PRES_DIR / "Challenge_2_2_QE_DFT_MACE_Deck.pptx"

CHARCOAL = RGBColor(26, 25, 24)      # #1A1918
INK = RGBColor(28, 25, 23)           # #1C1917
BODY = RGBColor(68, 64, 60)          # #44403C
MUTED = RGBColor(120, 113, 108)      # #78716C
COVER_SUB = RGBColor(214, 211, 209)  # #D6D3D1
TERRACOTTA = RGBColor(194, 94, 42)   # #C25E2A
SI_ACCENT = RGBColor(232, 118, 62)   # #E8763E (Si bright terracotta on dark cover)
TEAL_C = RGBColor(45, 212, 191)      # #2DD4BF (C teal accent on dark cover)
WARM_CARD = RGBColor(245, 244, 242)  # #F5F4F2
ROW_ALT = RGBColor(247, 246, 244)    # #F7F6F4
HIGHLIGHT_BG = RGBColor(253, 243, 237)
WHITE = RGBColor(255, 255, 255)

FONT_HEAD = "Georgia"
FONT_BODY = "Calibri"


def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_box(slide, left: float, top: float, width: float, height: float, fill_color: RGBColor, rounded: bool = True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.03
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    shp.line.fill.background()
    return shp


def add_slide_number(slide, slide_num: int) -> None:
    nb = slide.shapes.add_textbox(Inches(12.25), Inches(7.12), Inches(0.55), Inches(0.25))
    nb.text_frame.margin_left = nb.text_frame.margin_right = nb.text_frame.margin_top = nb.text_frame.margin_bottom = 0
    p = nb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    r = p.add_run()
    r.text = str(slide_num)
    r.font.name = FONT_BODY
    r.font.size = Pt(10.5)
    r.font.color.rgb = MUTED


def add_centered_header(slide, title: str, slide_num: int, subtitle: str | None = None) -> None:
    set_bg(slide, WHITE)
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.26), Inches(12.23), Inches(0.55))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = title
    r.font.name = FONT_HEAD
    r.font.size = Pt(25.5)
    r.font.bold = True
    r.font.color.rgb = INK

    if subtitle:
        sb = slide.shapes.add_textbox(Inches(0.85), Inches(0.84), Inches(11.63), Inches(0.30))
        stf = sb.text_frame
        stf.word_wrap = True
        stf.margin_left = stf.margin_right = stf.margin_top = stf.margin_bottom = 0
        sp = stf.paragraphs[0]
        sp.alignment = PP_ALIGN.CENTER
        sr = sp.add_run()
        sr.text = subtitle
        sr.font.name = FONT_BODY
        sr.font.size = Pt(12.8)
        sr.font.color.rgb = MUTED

    add_slide_number(slide, slide_num)


def add_result_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headline: str,
    detail: str,
    headline_size: float = 19.0,
    detail_size: float = 12.2,
    headline_color: RGBColor = TERRACOTTA,
) -> None:
    add_box(slide, left, top, width, height, WARM_CARD, rounded=True)
    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.12), Inches(width - 0.44), Inches(height - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p1 = tf.paragraphs[0]
    p1.space_after = Pt(5)
    p1.line_spacing = 1.15
    r1 = p1.add_run()
    r1.text = headline
    r1.font.name = FONT_HEAD
    r1.font.size = Pt(headline_size)
    r1.font.bold = True
    r1.font.color.rgb = headline_color

    p2 = tf.add_paragraph()
    p2.line_spacing = 1.22
    r2 = p2.add_run()
    r2.text = detail
    r2.font.name = FONT_BODY
    r2.font.size = Pt(detail_size)
    r2.font.color.rgb = BODY


def add_image_fit(slide, img_filename: str, left: float, top: float, max_w: float, max_h: float) -> None:
    img_path = FIGS_DIR / img_filename
    if not img_path.exists():
        raise FileNotFoundError(f"Missing figure in presentation_qe_dft/figs/: {img_path}")
    with Image.open(img_path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    draw_w = iw * scale
    draw_h = ih * scale
    draw_left = left + (max_w - draw_w) / 2.0
    draw_top = top + (max_h - draw_h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(draw_left), Inches(draw_top), Inches(draw_w), Inches(draw_h))


def add_editorial_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: list[str],
    rows_data: list[list[str]],
    col_widths: list[float],
    highlight_row: int | None = None,
    font_size: float = 11.0,
) -> None:
    n_rows = 1 + len(rows_data)
    n_cols = len(headers)
    tbl_shp = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shp.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    all_rows = [headers] + rows_data
    for r_idx, row_vals in enumerate(all_rows):
        for c_idx, val in enumerate(row_vals):
            cell = tbl.cell(r_idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.12)
            cell.margin_right = Inches(0.10)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = CHARCOAL
            elif highlight_row is not None and r_idx == highlight_row:
                cell.fill.fore_color.rgb = HIGHLIGHT_BG
            elif r_idx % 2 == 0:
                cell.fill.fore_color.rgb = ROW_ALT
            else:
                cell.fill.fore_color.rgb = WHITE

            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = val
            run.font.name = FONT_BODY
            run.font.size = Pt(font_size)
            run.font.bold = (r_idx == 0 or (highlight_row is not None and r_idx == highlight_row))
            if r_idx == 0:
                run.font.color.rgb = WHITE
            elif highlight_row is not None and r_idx == highlight_row and c_idx == 0:
                run.font.color.rgb = TERRACOTTA
            else:
                run.font.color.rgb = INK


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text.strip()


def build_deck() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: Dark Cover — Stage-2 Epoch-143 QE PBE+D3 MACE-FT Edition
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, CHARCOAL)

    kb = s1.shapes.add_textbox(Inches(1.05), Inches(0.72), Inches(11.2), Inches(0.35))
    kr = kb.text_frame.paragraphs[0].add_run()
    kr.text = "Challenge 2.2 · Si-Doped Graphene (All 50 STEM Frames + 26 Converged QE PBE+D3 DFT Benchmarks)"
    kr.font.name = FONT_BODY
    kr.font.size = Pt(14)
    kr.font.bold = True
    kr.font.color.rgb = TERRACOTTA

    hb = s1.shapes.add_textbox(Inches(0.85), Inches(1.45), Inches(11.63), Inches(1.90))
    htf = hb.text_frame
    htf.word_wrap = True
    hp = htf.paragraphs[0]
    hp.alignment = PP_ALIGN.CENTER
    hp.line_spacing = 1.15
    hr = hp.add_run()
    hr.text = "The movie shows 2D projections.\nHere are the 3D bonds, DFT forces, and beam dynamics"
    hr.font.name = FONT_HEAD
    hr.font.size = Pt(34)
    hr.font.bold = True
    hr.font.color.rgb = WHITE

    sb = s1.shapes.add_textbox(Inches(1.00), Inches(3.52), Inches(11.33), Inches(0.55))
    stf = sb.text_frame
    stf.word_wrap = True
    sp = stf.paragraphs[0]
    sp.alignment = PP_ALIGN.CENTER
    sr = sp.add_run()
    sr.text = "Recalibrated 50-frame HAADF-STEM (100 kV), analytical 2D/3D laws, 6-motif MaxEnt, and Stage-2 Roar Collab QE PBE+D3 MACE."
    sr.font.name = FONT_BODY
    sr.font.size = Pt(14.5)
    sr.font.color.rgb = COVER_SUB

    tb_team = s1.shapes.add_textbox(Inches(1.00), Inches(4.18), Inches(11.33), Inches(0.50))
    ttf = tb_team.text_frame
    ttf.word_wrap = True
    tp = ttf.paragraphs[0]
    tp.alignment = PP_ALIGN.CENTER
    for txt_seg, col_seg, bold_seg in [
        ("Team: ", COVER_SUB, False),
        ("p", WHITE, True),
        ("S", SI_ACCENT, True),
        ("ych", WHITE, True),
        ("i", SI_ACCENT, True),
        ("C", TEAL_C, True),
        (" forcefield", WHITE, True),
        ("   |   Nikhil Komalla · nxk5431@psu.edu", COVER_SUB, False),
    ]:
        rr = tp.add_run()
        rr.text = txt_seg
        rr.font.name = FONT_BODY
        rr.font.size = Pt(14.5)
        rr.font.bold = bold_seg
        rr.font.color.rgb = col_seg

    cover_metrics = [
        ("15.6 meV/at  |  227 meV/Å", "Stage-2 Ep 143 unseen QE E & F (R²=0.997)"),
        ("1.74–1.80 Å  (1.54–1.61 2D)", "3D Si–C₃ bond (C–C r₀ = 1.429 Å)"),
        ("43–50 eV/Å²  |  12.4 pA", "True C–C stiffness & 100 keV knock-on hops"),
    ]
    for i, (val, lbl) in enumerate(cover_metrics):
        cx = 0.90 + i * 3.92
        mtb = s1.shapes.add_textbox(Inches(cx), Inches(5.20), Inches(3.80), Inches(1.20))
        mtf = mtb.text_frame
        mtf.word_wrap = True
        mp1 = mtf.paragraphs[0]
        mp1.space_after = Pt(4)
        mr1 = mp1.add_run()
        mr1.text = val
        mr1.font.name = FONT_HEAD
        mr1.font.size = Pt(22.0)
        mr1.font.bold = True
        mr1.font.color.rgb = TERRACOTTA
        mp2 = mtf.add_paragraph()
        mr2 = mp2.add_run()
        mr2.text = lbl
        mr2.font.name = FONT_BODY
        mr2.font.size = Pt(12.6)
        mr2.font.color.rgb = COVER_SUB

    add_slide_number(s1, 1)
    set_notes(
        s1,
        "SAY (0:00–0:15 | ~40 words):\n"
        "\"Hi, I'm Nikhil Komalla from team pSychiC forcefield. In Challenge 2.2, we start from a 50-frame HAADF-STEM video of silicon-doped graphene—2D coordinates only, no heights, forces, or energies—and recover the full 3D force field validated directly against Quantum ESPRESSO DFT.\"\n\n"
        "KEY POINT / IF ASKED:\n"
        "• Headline result: Stage-2 QE-DFT MACE-FT (Ep 143) reaches 15.6 meV/atom raw energy and 227 meV/Å unseen force RMSE (R² = 0.997)."
    )

    # =========================================================================
    # SLIDE 2: 1. What the 50-frame movie actually measures
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_centered_header(
        s2,
        "1. What the 50-frame movie actually measures",
        2,
        "True scale (8.01 nm), glare-hidden Carbon neighbors, and tetrahedral Si angles across 50 frames.",
    )

    cards_s2 = [
        (
            "8.01 nm FOV  ·  C–C = 1.415 Å",
            "Graphene lattice spacing and 2D FFT diffraction fix the 16 nm header error (0.15643 Å/px) across 117,155 C–C bonds; 18.6% voids/amorphous regions are masked in g(r).",
        ),
        (
            "Si–C₃ = 1.542 Å  (41.5% hidden C)",
            "Bright Si glare (2.84× C contrast) hides a 3rd C neighbor (1.31 Å) in 73/176 apparent edge sites—recovering 71 C atoms across 2,489 Si–C bonds.",
        ),
        (
            "108.1° vs. 119.8° bond angles",
            "C–C–C stays planar sp² (mean 119.8°, median 120.0°), while C–Si–C averages 108.1° (SW fit 109.3°) with 209 confirmed Si shifts (≥ 0.85 Å).",
        ),
    ]
    for i, (hdr, det) in enumerate(cards_s2):
        add_result_card(s2, 0.65, 1.32 + i * 1.90, 5.25, 1.72, hdr, det, headline_size=19.0, detail_size=12.2)

    add_image_fit(s2, "fig01_sample_frames_overlay.png", 6.10, 1.28, 6.60, 5.60)
    set_notes(
        s2,
        "SAY (0:15–0:32 | ~45 words):\n"
        "\"First, we fixed two experimental artifacts in the raw data. Calibrating with the graphene lattice shrinks the mislabeled 16-nanometer scale to 8.01 nanometers, giving a 1.415-angstrom C–C bond. Next, subtracting bright silicon glare uncovered 71 hidden third carbon neighbors, sharpening Si–C₃ to 1.542 angstroms.\"\n\n"
        "KEY POINT / IF ASKED:\n"
        "• Sampling 3×3 pixel intensities confirms Z^1.7 HAADF contrast (Si 2.84× brighter than C, 99.8% label purity); 18.6% empty pores/voids are mask-normalized in g(r)."
    )

    # =========================================================================
    # SLIDE 3: 2. Interaction laws: Morse for Si–C, Harmonic for C–C
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_centered_header(
        s3,
        "2. Interaction laws: Morse for Si–C, Harmonic for C–C",
        3,
        "Closed-form U(r) and F(r) = −dU/dr laws plus why naive 300 K Boltzmann is 8–14× too soft.",
    )

    panels_s3 = [
        "fig06_p1_sic_ur.png",
        "fig06_p2_sic_fr.png",
        "fig06_p3_cc_ur.png",
        "fig06_p4_cc_fr.png",
    ]
    for pi, p_name in enumerate(panels_s3):
        add_image_fit(s3, p_name, 0.50 + pi * 3.10, 1.24, 3.00, 3.15)

    cards_s3 = [
        (
            "Si–C: Asymmetric Morse (~4× softer)",
            "r₀ = 1.598 ± 0.010 Å overall (1.542 Å clean Si–C₃); De = 13.2–17.8 eV, k = 3.6–4.6 eV/Å² (2D apparent). Captures stretched-bond asymmetry; LJ 12-6 fails badly.",
        ),
        (
            "C–C: Stiff 43–47 eV/Å² graphene bond",
            "Harmonic wins 2D radial fits (r₀ = 1.409 ± 0.001 Å). Paired Δd = d(t+1) − d(t) cancels 5.41 Å stage drift and yields k_CC = 43.2 eV/Å² (ratio 0.253 vs 0.231 static).",
        ),
        (
            "Why naive 300 K looks 8–14× too soft",
            "Each 33.5 s frame averages out ~10¹³ Hz thermal motion (0.024–0.032 Å). Observed widths reflect localization blur (σ_loc = 0.065–0.069 Å) + 100 kV beam driving.",
        ),
    ]
    for i, (hdr, det) in enumerate(cards_s3):
        add_result_card(s3, 0.65 + i * 4.10, 4.56, 3.83, 2.38, hdr, det, headline_size=16.5, detail_size=11.4)

    set_notes(
        s3,
        "SAY (0:32–0:51 | ~50 words):\n"
        "\"Naive 300-kelvin Boltzmann inversion fails here—because a 33.5-second exposure averages out ~10¹⁴ fast vibrations, leaving measurement blur in charge. Instead, radial MLE selects asymmetric Morse for soft Si–C bonds and Harmonic for stiff C–C, while frame-to-frame bond changes cancel drift and recover the true 43.2 eV/Å² graphene stiffness.\"\n\n"
        "KEY POINT / IF ASKED:\n"
        "• Stillinger–Weber terms add 118.9° C–C–C and 109.3° C–Si–C angles; dynamic stiffness ratio k_SiC/k_CC = 0.253 agrees within 9% of static 0.231 independently of T_eff."
    )

    # =========================================================================
    # SLIDE 4: 3. Silicon buckles out of plane — Model Progression on 5×5 Sheet
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_centered_header(
        s4,
        "3. Silicon buckles out of plane — consistent across 3D models",
        4,
        "Comparing Pure-Data 3D-IMC, Zero-Shot MACE-MP-0, MatterSim-1M, and Stage-2 QE-DFT MACE-FT (Ep 143).",
    )

    top_s4 = [
        ("1.74–1.81 Å", "True 3D Si–C₃ bond (C–C r₀ = 1.42–1.43 Å)"),
        ("0.66–0.92 Å", "Out-of-plane Si buckling Δz in 5×5 sheet"),
        ("1.90–1.92 Å", "4-vacancy Si–Si dimer (Ep 143 = 1.905 Å)"),
    ]
    for i, (num, cap) in enumerate(top_s4):
        add_result_card(s4, 0.65 + i * 4.10, 1.26, 3.83, 1.48, num, cap, headline_size=24.0, detail_size=12.0)

    headers_s4 = ["Independent Model / Method (5×5 Sheet)", "C–C r₀ (k_CC)", "Si–C₃ r₃D / Δz", "Si–C₃ d₂D", "4-Vac Si–Si d₂D", "Key Physical Outcome"]
    rows_s4 = [
        ["STEM Experiment (All 50 Frames, Clean)", "1.415 Å (43.2*)", "—", "1.542 Å", "1.92 Å", "*k_CC via drift-canceled Δd(t)"],
        ["Pure Data 3D-IMC (Zero DFT / MLIP)", "1.420 Å (—)", "1.790 / 0.921 Å", "1.535 Å", "—", "3D ABC blur deconvolved (k_SiC=38.8)"],
        ["MACE-MP-0 (Zero-Shot)", "1.427 Å (45.4)", "1.808 / 0.884 Å", "1.577 Å", "2.005 Å", "Weak on strained defects (F=933 meV/Å)"],
        ["MatterSim-1M (PBE)", "1.425 Å (46.9)", "1.810 / 0.888 Å", "1.577 Å", "1.852 Å", "Fastest (142 ms); Lin-E = 8.5 meV/at"],
        ["QE-DFT MACE-FT (Stage 2, Ep 143)", "1.429 Å (50.4)", "1.741 / 0.663 Å", "1.610 Å", "1.905 Å", "15.6 meV/at E, 227 F, matches PBE 1.613 Å!"],
    ]
    add_editorial_table(
        s4, 0.55, 2.94, 12.23, 3.45,
        headers_s4, rows_s4,
        col_widths=[3.10, 1.55, 1.75, 1.18, 1.45, 3.20],
        highlight_row=5,
        font_size=10.3,
    )

    tb_f4 = s4.shapes.add_textbox(Inches(0.55), Inches(6.50), Inches(12.23), Inches(0.45))
    tb_f4.text_frame.word_wrap = True
    r_f4 = tb_f4.text_frame.paragraphs[0].add_run()
    r_f4.text = "Stage 2 (Ep 143) fixes Ep 59's slightly contracted C–C (1.406→1.429 Å), locks Si–C₃ d₂D onto PBE DFT (1.610 vs. 1.613 Å), and places 4-vac Si–Si dimers at 1.905 Å vs. 1.92 Å STEM."
    r_f4.font.name = FONT_BODY
    r_f4.font.size = Pt(11.3)
    r_f4.font.color.rgb = BODY

    set_notes(
        s4,
        "SAY (0:51–1:09 | ~45 words):\n"
        "\"To recover the hidden third dimension, both pure-data 3D Inverse Monte Carlo and neural MLIPs show silicon buckling ~0.7 to 0.9 angstroms out of plane. After Stage-2 QE fine-tuning, our Epoch-143 model restores C–C to 1.429 angstroms, matches PBE Si–C₃ at 1.610, and nails the 1.905-angstrom Si–Si dimers.\"\n\n"
        "KEY POINT / IF ASKED:\n"
        "• Stage 1 (Ep 59) was force-heavy and slightly contracted C–C (1.406 Å); Stage 2 (Ep 143, energy_weight=20) fixed both equilibrium geometry and k_CC = 50.4 eV/Å²."
    )

    # =========================================================================
    # SLIDE 5: 4. Strained 5–7 rings and 100 keV knock-on hops
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_centered_header(
        s5,
        "4. Strained 5–7 rings and 100 keV knock-on hops",
        5,
        "Stone–Wales defect topology drives the strained tail; relativistic beam kicks power Si flips & swaps.",
    )

    add_image_fit(s5, "t06_knockon_flips_and_threshold.png", 0.55, 1.26, 7.20, 5.68)

    cards_s5 = [
        (
            "~58–64% Stone–Wales 5–7  +  ~26–36% Si–C₃",
            "Across all 50 frames at 2000–3000 K beam excitation, 6-motif MaxEnt identifies ~58.2% Si–5775 + ~36.1% Si–C₃ (halo-clean) alongside pore edges & Si–Si dimers.",
        ),
        (
            "Umbrella flip:  1.52 eV static → 2.20 eV kick",
            "Buckled Si sits in a symmetric ±0.89 Å double well; an impulse kick ≥ 2.20 eV flips Si straight through the graphene sheet.",
        ),
        (
            "Bond swap:  6.31 eV NEB → 12.0 eV C kick",
            "100 keV electrons transfer up to 20.06 eV to C (8.58 eV to Si)—clearing Td_exch = 12.0 eV to drive all 209 Si hops at an inferred 12.4 pA current.",
        ),
    ]
    for i, (hdr, det) in enumerate(cards_s5):
        add_result_card(s5, 7.92, 1.32 + i * 1.90, 4.76, 1.72, hdr, det, headline_size=16.2, detail_size=11.6)

    set_notes(
        s5,
        "SAY (1:09–1:26 | ~45 words):\n"
        "\"Why are experimental Si bond angles so broad? Six-motif Maximum Entropy reveals ~58% Stone–Wales 5–7 rings alongside 36% Si–C₃ under beam excitation. Meanwhile, 100-keV electron hits transfer up to 20 eV to carbon—clearing our 2.2-eV flip and 12-eV bond-swap thresholds to drive all 209 observed hops at 12.4 picoamps.\"\n\n"
        "KEY POINT / IF ASKED:\n"
        "• Barriers via MatterSim-1M 7-image CI-NEB (1.52 eV flip, 6.31 eV exchange) + NVE recoil MD (Td = 2.20 / 12.0 eV) + Gillespie KMC rate matching."
    )

    # =========================================================================
    # SLIDE 6: 5. Direct QE PBE+D3 Stage-1 → Stage-2 Breakthrough
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_centered_header(
        s6,
        "5. Two-stage QE PBE+D3 MACE-FT beats prior MLIPs on E & F",
        6,
        "Roar Collab A100 multi-head training: Stage 1 (forces) + Stage 2 (energy_weight=20, Ep 143).",
    )

    add_image_fit(s6, "fig31_qe_dft_mace_ft_analysis.png", 0.48, 1.24, 7.50, 5.75)

    cards_s6 = [
        (
            "115× Energy Breakthrough (15.6 meV/at)",
            "Stage 2 (Ep 143) drops raw unseen QE energy RMSE 1,797 → 15.6 meV/at, Lin-E to 3.45 meV/at (beating MatterSim-1M 8.5), and All-24 within-motif E to 4.66 meV/at (vs. MatterSim 5.5).",
        ),
        (
            "4.1× Unseen & 14.7× Pore-Edge Force Cut",
            "Unseen Force RMSE stays 227.2 meV/Å (Si=879, R²=0.997, ~1.9× below MatterSim 425). All-24 Force RMSE drops to 139.2 meV/Å (Si–C₂ pore Si cut 6,222 → 423 meV/Å).",
        ),
        (
            "Controlled Multi-Head Replay Trade-Off",
            "Higher Stage-2 energy weight shifted MPtrj pt_head valid RMSE slightly (167 → ~211–217 meV/Å; 976 on pt_replay) while preventing catastrophic forgetting and locking Default QE accuracy.",
        ),
    ]
    for i, (hdr, det) in enumerate(cards_s6):
        add_result_card(s6, 8.12, 1.32 + i * 1.90, 4.64, 1.72, hdr, det, headline_size=15.8, detail_size=11.1)

    set_notes(
        s6,
        "SAY (1:26–1:46 | ~50 words):\n"
        "\"Next, we ran 26 Quantum ESPRESSO DFT benchmarks across all six motifs. On strictly held-out DFT structures, two-stage multi-head fine-tuning cut force errors 4.1× over zero-shot MACE-MP-0 to 227 meV/Å, dropped raw unseen energy error 115× down to 15.6 meV/atom, and slashed spin-polarized pore-edge Si force errors 14.7×—while keeping crystal replay active.\"\n\n"
        "KEY POINT / IF ASKED:\n"
        "• On unseen linear-shifted energy (3.45 meV/at) and all-24 within-motif energy (4.66 meV/at), Stage-2 Ep 143 beats both MACE-MP-0 and MatterSim-1M (8.5 / 5.5); pt_head replay shifts mildly (167 → ~214 meV/Å) without collapse."
    )

    # =========================================================================
    # SLIDE 7: 6. Full 50-frame physical match & four independent validations
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_centered_header(
        s7,
        "6. Full 50-frame physical match & independent validation",
        7,
        "All 4 STEM distributions match inside the noise floor, backed by 4 independent physical cross-checks.",
    )

    add_image_fit(s7, "fig28_full50_4obs_match.png", 0.55, 1.26, 7.15, 5.68)

    cards_s7 = [
        (
            "Full 50-frame match well inside blur floor",
            "Across all 50 halo-cleaned frames: C–C agrees within 0.0092 Å (0.0090 Å raw), Si–C within 0.0237 Å (0.0194 Å raw), C–C–C within 0.81°, and C–Si–C within 3.14°.",
            TERRACOTTA,
        ),
        (
            "Four independent physical cross-checks",
            "1) Dynamic Δd stiffness ratio (0.253 vs 0.231); 2) C–C stiffness consensus (43.2 vs 46.0 PBE, 46.9 MatterSim, 50.4 QE-FT Ep143); 3) Z^1.7 & 71 hidden C; 4) 26/26 QE DFT + 12.4 pA KMC.",
            TERRACOTTA,
        ),
        (
            "Honest scope & limitations",
            "18.6% masked voids/amorphous Si handled via mask-corrected g(r) & pore motifs; local MLIP lacks explicit spin inputs, so training included spin-polarized QE edges directly.",
            INK,
        ),
    ]
    for i, (hdr, det, hcol) in enumerate(cards_s7):
        add_result_card(s7, 7.88, 1.32 + i * 1.90, 4.80, 1.72, hdr, det, headline_size=15.8, detail_size=11.1, headline_color=hcol)

    set_notes(
        s7,
        "SAY (1:46–2:03 | ~45 words):\n"
        "\"Put together, our physics-forward model matches all four distance and angle distributions across all 50 STEM frames well inside the 0.065-angstrom localization noise floor—validated independently by bond dynamics, raw electron-scattering pixels, 3D-IMC, and 26 Quantum ESPRESSO DFT benchmarks. Thank you.\"\n\n"
        "KEY POINT / IF ASKED:\n"
        "• Full 50-frame match: W1 = 0.0092 Å (C–C), 0.0237 Å (Si–C), 0.81° (C–C–C), 3.14° (C–Si–C). Main scope limit: 18.6% masked voids handled via mask-corrected g(r) & pore motifs."
    )

    prs.save(OUT_PPTX)
    print(f"Saved: {OUT_PPTX} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_deck()
