"""Generate the current PDF/HTML reports in Times New Roman, 12 pt."""
import html
import json
import os
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
import pymupdf

root = Path(__file__).resolve().parent
out = root / "deliverables"
out.mkdir(exist_ok=True)
font_root = Path(os.environ.get("TNR_FONT_DIR", "C:/Windows/Fonts"))
assert (font_root / "times.ttf").exists(), "Install Times New Roman or set TNR_FONT_DIR; no font substitution is allowed."
pdfmetrics.registerFont(TTFont("TNR12", str(font_root / "times.ttf")))
pdfmetrics.registerFont(TTFont("TNR12Bold", str(font_root / "timesbd.ttf")))
normal = ParagraphStyle("TNRBody", fontName="TNR12", fontSize=12, leading=14, spaceAfter=7)
heading = ParagraphStyle("TNRHeading", parent=normal, fontName="TNR12Bold", spaceBefore=5, spaceAfter=6)
summary = json.loads((root / "results" / "precision_comparison" / "summary.json").read_text())
reconstruction = json.loads((root / "results" / "precision_comparison" / "reconstruction.json").read_text())
calibration = json.loads((root / "precision_calibration.json").read_text())
expanded = [r for r in summary if r["role"] == "expanded"]
frame_count = max(r["frames"] for r in expanded)
targets = expanded[0]["tp"]+expanded[0]["fn"]
sections = [
    ("Sparse WSe2 defect detection: expanded precision study", "Sakibul Islam Sazzad | Challenge 1.25 | Provisional diagnostic results"),
    ("Question and protocol", f"We compare direct sparse inference with nearest and lattice-guided harmonic reconstruction using identical observed pixels. Twenty additional full WSe2 frames (6-25; {targets} supplied class-0 box targets) are scored separately from development frames 1-3. All 25 inspected source images are byte-distinct, but acquisition relationships are unknown. No official split, acquisition ID or independent-acquisition generalization is claimed."),
    ("Precision improvement", "Candidate centers are restricted to peaks of the predicted periodic lattice. Each method receives development-only threshold calibration: maximize F0.5 with development recall at least 0.25; if infeasible, retain the best F0.5 and flag the failed constraint. The configuration and thresholds are frozen before expanded scoring. Common-threshold results are retained to distinguish gating from threshold changes."),
    ("Stronger reconstruction comparator", "The harmonic method completes measured intensity residuals around the shared periodic background, repeatedly restoring observed values. Its completed actual image is then scored with the same lattice-site readout. Unmeasured-pixel RMSE and PSNR assess reconstruction after inference; no unmeasured reference values or labels guide inference. This is an iterative harmonic baseline, not FSHNet."),
]
story = []
for title, text in sections:
    story += [Paragraph(title, heading), Paragraph(html.escape(text), normal)]
story.append(Paragraph("Expanded results at moderate sampling budgets", heading))
table_data = [["Pixels", "Method", "Prec.", "Recall", "F1", "F0.5", "Error px"]]
names = {"legacy_direct": "Earlier direct", "lattice_site_direct": "Direct sites", "nearest_lattice_sites": "Nearest", "harmonic_lattice_sites": "Harmonic"}
main_rows = []
for count in [6, 13]:
    for method in ["legacy_direct", "lattice_site_direct", "nearest_lattice_sites", "harmonic_lattice_sites"]:
        policy = "legacy_fixed3" if method == "legacy_direct" else "development_calibrated"
        row = [r for r in expanded if r["method"] == method and r["policy"] == policy and r["fraction"] == count/64][0]
        main_rows.append(row)
        table_data.append([f"{100*row['fraction']:.3f}%", names[method],
            f"{row['precision']:.3f}" if row["precision"] is not None else "n/a",
            f"{row['recall']:.3f}", f"{row['f1']:.3f}", f"{row['f05']:.3f}",
            f"{row['localization_error_px']:.2f}" if row["localization_error_px"] is not None else "n/a"])
table = Table(table_data, colWidths=[58, 92, 55, 57, 50, 55, 65], repeatRows=1)
table.setStyle(TableStyle([("FONTNAME",(0,0),(-1,-1),"TNR12"), ("FONTNAME",(0,0),(-1,0),"TNR12Bold"),
    ("FONTSIZE",(0,0),(-1,-1),12), ("LEADING",(0,0),(-1,-1),14),
    ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e0ecec")),
    ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f1f5f5")]),
    ("TOPPADDING",(0,0),(-1,-1),3), ("BOTTOMPADDING",(0,0),(-1,-1),3)]))
story += [table, Spacer(1,8), Paragraph("Precision is not sufficient by itself: read recall, misses, false positives and matched-point localization error together. All four budgets and frame-level metrics are available in the notebook and CSV files.", normal), Paragraph("Page 1 of 2", normal), PageBreak()]
page_two = [
    ("Reconstruction quality and limits", "Provisional results: physical calibration, exact RGB subtype names, official sampling masks and grouped experimental splits remain unresolved. Both non-background colors are author-described defect-related classes; the supplied class-0 boxes are the scoring target."),
    ("Does harmonic reconstruction improve on nearest?", "The table below scores unmeasured pixels only. Lower RMSE is better. This tests reconstruction quality separately from defect localization; an improved image error does not guarantee improved detection."),
]
for title, text in page_two:
    story += [Paragraph(title,heading),Paragraph(text,normal)]
quality_table = [["Pixels", "Nearest RMSE", "Harmonic RMSE"]]
for count in [1,3,6,13]:
    near = [r for r in reconstruction if r["role"]=="expanded" and r["fraction"]==count/64 and r["method"]=="nearest_lattice_sites"][0]
    harmonic = [r for r in reconstruction if r["role"]=="expanded" and r["fraction"]==count/64 and r["method"]=="harmonic_lattice_sites"][0]
    quality_table.append([f"{100*near['fraction']:.4f}%",f"{near['mean_unknown_rmse']:.4f}",f"{harmonic['mean_unknown_rmse']:.4f}"])
quality = Table(quality_table,colWidths=[100,150,150])
quality.setStyle(TableStyle([("FONTNAME",(0,0),(-1,-1),"TNR12"),("FONTNAME",(0,0),(-1,0),"TNR12Bold"),("FONTSIZE",(0,0),(-1,-1),12),("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e0ecec")),("TOPPADDING",(0,0),(-1,-1),4),("BOTTOMPADDING",(0,0),(-1,-1),4)]))
story += [quality,Spacer(1,8)]
tail = [
    ("Failure conditions and controls", "Low-budget inference can fail its development recall constraint and remain unreliable. Higher precision can cost substantial recall. Harmonic reconstruction may outperform direct inference; the study does not establish that reconstruction is unnecessary. Scores are heuristic, not probabilities. The implementation uses dense FFT/model/score arrays, not fully sparse computation."),
    ("Reproducibility", "Source hashes, distinct input images, identical observation hashes, frozen thresholds, independent maximum-cardinality matching, localization errors and NMS are checked. Randomizing unobserved pixels must leave all four methods' candidates and scores bitwise unchanged. Single-run CPU times include shared preprocessing and are sensitive to host load; no real-time claim is supported."),
    ("Run locally", "Fetch pinned data with ./fetch_data.ps1 -Expanded, then run ./complete_precision.ps1. Use -Recompute to repeat development calibration and the expanded run. The executed precision_project.ipynb includes the protocol, entry-point smoke check, controls, complete tables and plots."),
    ("Sources and scope", "Chen, Yuan and You, Science Advances 12, eaed0583 (2026), doi:10.1126/sciadv.aed0583. Author dataset: doi:10.5281/zenodo.18340509. Images: gary23ai/EMSeek, revision 8f4a987c78af743098459e5d467f2c1b5f5c11b3. Sampling geometry reference: He et al., ICCV 2021, icthrm/Sparse-Sampling-Reconstruction. No external source or weights are imported. No participant outreach or challenge submission is performed. Public code/document upload is explicitly authorized by the user."),
]
for title,text in tail:
    story += [Paragraph(title,heading),Paragraph(html.escape(text),normal)]
story.append(Paragraph("Page 2 of 2",normal))
pdf_path=out/"precision-report.pdf"
SimpleDocTemplate(str(pdf_path),pagesize=letter,leftMargin=36,rightMargin=36,topMargin=28,bottomMargin=28).build(story)
pdf=pymupdf.open(pdf_path)
assert len(pdf)==2, f"Report has {len(pdf)} pages; shorten text rather than shrinking 12 pt font."
font_counts={}
for number,page in enumerate(pdf):
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines",[]):
            for span in line["spans"]:
                if span["text"].strip():
                    assert abs(span["size"]-12)<.02
                    assert "TimesNewRoman" in span["font"]
                    font_counts[span["font"]]=font_counts.get(span["font"],0)+1
    (out/"previews").mkdir(exist_ok=True)
    page.get_pixmap(matrix=pymupdf.Matrix(1.3,1.3)).save(out/"previews"/f"precision-report-page-{number+1}.png")
# Styled HTML is the complete, editable report with all budgets and policies.
markdown=(root/"results"/"precision_comparison"/"report.md").read_text()
html_parts=['<!doctype html><meta charset="utf-8"><title>Provisional expanded WSe2 study</title><style>body,p,h1,h2,h3,table,td,th{font-family:"Times New Roman";font-size:12pt;line-height:1.2}body{max-width:1100px;margin:36px auto}h1,h2,h3{font-weight:bold}table{border-collapse:collapse;width:100%}td,th{padding:6px;border:1px solid #bbb;text-align:left}th{background:#e0ecec}</style>']
for title,text in sections:
    html_parts += ['<h2>'+html.escape(title)+'</h2>','<p>'+html.escape(text)+'</p>']
for policy in ['development_calibrated','common_threshold3','legacy_fixed3']:
    html_parts += ['<h2>Expanded results: '+html.escape(policy)+'</h2>','<table><tr><th>Budget</th><th>Method</th><th>TP/FP/FN</th><th>Precision</th><th>Recall</th><th>F1</th><th>F0.5</th><th>Error px</th><th>CPU s</th></tr>']
    for row in expanded:
        if row['policy'] != policy: continue
        p_text=f"{row['precision']:.3f}" if row['precision'] is not None else 'undefined'
        e_text=f"{row['localization_error_px']:.2f}" if row['localization_error_px'] is not None else 'undefined'
        cells=[f"{100*row['fraction']:.4f}%",names[row['method']],f"{row['tp']}/{row['fp']}/{row['fn']}",p_text,f"{row['recall']:.3f}",f"{row['f1']:.3f}",f"{row['f05']:.3f}",e_text,f"{row['mean_runtime_seconds']:.2f}"]
        html_parts.append('<tr>'+''.join('<td>'+html.escape(cell)+'</td>' for cell in cells)+'</tr>')
    html_parts.append('</table>')
for title,text in page_two+tail:
    html_parts += ['<h2>'+html.escape(title)+'</h2>','<p>'+html.escape(text)+'</p>']
html_text='\n'.join(html_parts)
(out/"precision-report.html").write_text(html_text,encoding="utf-8")
(out/"precision-font-verification.json").write_text(json.dumps(dict(font_family="Times New Roman",font_size_pt=12,pages=len(pdf),text_spans_by_embedded_font=font_counts),indent=2))
# Keep the established summary link current, with the user-required font.
(out/"project-summary.pdf").write_bytes(pdf_path.read_bytes())
print(f"Built 2-page Times New Roman 12 pt report: {pdf_path}")
