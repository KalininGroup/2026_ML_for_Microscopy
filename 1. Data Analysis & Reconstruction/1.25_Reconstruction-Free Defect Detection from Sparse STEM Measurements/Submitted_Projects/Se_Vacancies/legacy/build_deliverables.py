"""Generate the local two-page summary and 120-second captioned demo."""
import json
import re
import subprocess
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
import pymupdf
import imageio_ffmpeg

root = Path(__file__).resolve().parent
if (root / "results" / "precision_comparison" / "summary.json").exists():
    subprocess.run([sys.executable, str(root / "build_precision_report.py")], check=True)
    print("Regenerated the current Times New Roman 12 pt report; the earlier v1 demo is retained as historical evidence.")
    raise SystemExit(0)
out = root / "deliverables"
out.mkdir(parents=True, exist_ok=True)
preview = out / "previews"
preview.mkdir(exist_ok=True)
summary = json.loads((root / "results" / "lattice_comparison" / "summary.json").read_text())
additional = [row for row in summary if row["role"] == "additional"]
fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
for method, name in [("sparse_lattice_deficit", "Direct sparse deficit"), ("nearest_then_lattice_deficit", "Nearest reconstruction then deficit")]:
    group = [r for r in additional if r["method"] == method]
    for ax, metric, title in zip(axes, ["precision", "recall"], ["Precision", "Recall"]):
        ax.plot([100*r["fraction"] for r in group], [r[metric] for r in group], "o-", label=name)
        ax.set_xlabel("Measured pixels (%)", fontsize=9)
        ax.set_ylabel(title, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=.2)
axes[0].legend(fontsize=6, loc="upper left")
fig.suptitle("Two additional frames: provisional, unknown acquisition grouping", fontsize=10)
fig.tight_layout()
fig.savefig(out / "additional_precision_recall.png", dpi=220)
plt.close(fig)

# Two-page report with explicit provenance and limits.
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="BodyCompact", fontName="Helvetica", fontSize=9, leading=11.5, spaceAfter=6))
styles.add(ParagraphStyle(name="SmallCompact", fontName="Helvetica", fontSize=7.5, leading=9, spaceAfter=5))
styles.add(ParagraphStyle(name="Banner", fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=colors.HexColor("#8b4b10"), backColor=colors.HexColor("#fff1d9"), borderPadding=7, spaceAfter=14))
styles["Title"].fontName = "Helvetica-Bold"
styles["Title"].fontSize = 20
styles["Title"].leading = 23
styles["Title"].textColor = colors.HexColor("#163b49")
styles["Heading2"].fontSize = 12
styles["Heading2"].spaceBefore = 8
styles["Heading2"].spaceAfter = 4
styles["Heading2"].textColor = colors.HexColor("#126b73")
story = [Paragraph("Detecting lattice deficits from<br/>sparse WSe2 measurements", styles["Title"]),
    Paragraph("Sakibul Islam Sazzad | Machine Learning for Microscopy Hackathon 3 | Challenge 1.25", styles["SmallCompact"]),
    Spacer(1, 8), Paragraph("PROVISIONAL LOCAL STUDY - no official held-out challenge result", styles["Banner"]),
    Paragraph("Question and data", styles["Heading2"]),
    Paragraph("Can defect-related annotation centers be localized from sparse measured pixels without completing the actual intensity image? We compare a measurement-domain lattice-deficit readout with nearest reconstruction followed by lattice-deficit detection, using identical coordinates and values at every budget.", styles["BodyCompact"]),
    Paragraph("Five full 1024 x 1024 EMSeek WSe2 frames contain 739 supplied class-0 boxes: frames 1-3 (447 boxes) informed development; frames 4-5 (292 boxes) provide additional frozen-configuration diagnostics. These are source filenames, not acquisition IDs. Parent/sequence relationships are unknown. No tiling or labeled model training is used.", styles["BodyCompact"]),
    Paragraph("Verified targets and diagnosis", styles["Heading2"]),
    Paragraph("The authors' Zenodo description confirms two non-background defect-related mask classes; chemical subtype names remain unresolved. Boxes match foreground-union connected-region bounds on the development frames, including a touching cross-color pair sharing a box. The original bright-contrast baseline selected normal bright lattice peaks: only 1 of 447 development centers exceeds its +0.22 full-image contrast threshold.", styles["BodyCompact"]),
    Paragraph("Frozen method and matched comparator", styles["Heading2"]),
    Paragraph("A measurement-map FFT estimates six Bragg frequency pairs. Local demodulation fits a periodic background from observed values. Direct scoring aggregates only observed background-minus-measurement residuals into a defect-score map. The comparator first completes actual intensity by nearest interpolation, then applies deficit scoring with the same background, uncertainty factor, threshold and NMS. Dense FFT/score arrays are used; fully sparse computation is not claimed.", styles["BodyCompact"]),
    Paragraph("Masks select k = 1, 3, 6 or 13 pixels per 8 x 8 block, with seed 125 and nested budgets. These follow reference geometry, not verified official masks. Settings: score threshold 3, minimum effective support 2, NMS radius 8 px, match tolerance 5 px. A 12 px candidate border is excluded while all targets remain in recall denominators.", styles["BodyCompact"]),
    Paragraph("Additional-frame results (configuration frozen before lattice metrics)", styles["Heading2"])]
table_data = [["Budget", "Method", "Precision", "Recall", "F1", "Error (px)", "CPU s/frame"]]
for row in additional:
    method_name = "Direct sparse" if row["method"] == "sparse_lattice_deficit" else "Nearest then deficit"
    err = f"{row['localization_error_px']:.2f}" if row["localization_error_px"] is not None else "n/a"
    table_data.append([f"{100*row['fraction']:.3f}%", method_name, f"{row['precision']:.3f}", f"{row['recall']:.3f}", f"{row['f1']:.3f}", err, f"{row['mean_runtime_seconds']:.2f}"])
table = Table(table_data, colWidths=[49, 112, 54, 48, 40, 59, 70], repeatRows=1)
table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#163b49")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 4), ("TOPPADDING", (0, 0), (-1, -1), 4), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#eef5f5"), colors.white]), ("ALIGN", (2, 1), (-1, -1), "RIGHT")]))
story += [table, Spacer(1, 8), Paragraph("Precision/recall/F1 aggregate counts across only the two additional frames. Error averages matched points only. CPU times include shared background fitting charged to each method; single runs under uncontrolled host load do not establish real-time operation.", styles["SmallCompact"]),
    Paragraph("Page 1 of 2", styles["SmallCompact"]),
    PageBreak(), Paragraph("What the comparison establishes", styles["Title"]),
    Paragraph("PROVISIONAL diagnostics - unknown acquisition grouping; no official held-out result", styles["SmallCompact"]),
    Image(str(out / "additional_precision_recall.png"), width=510, height=204),
    Paragraph("The lattice-aware readout replaces bright-peak selection with periodic-background deficits. At moderate budgets the direct readout offers a precision/recall trade-off against nearest reconstruction; neither method is reliable at the lowest budget. The result does not establish that reconstruction is unnecessary in general or identify a minimum useful measurement budget.", styles["BodyCompact"]),
    Paragraph("Controls and reproducibility", styles["Heading2"]),
    Paragraph("Randomizing every unobserved pixel leaves smoke-test predictions and scores bitwise identical. Removing Bragg terms reduces frame-1 direct matches from 64 to 1 at 9.375% sampling (a development-only ablation). Source checksums, observed-coordinate/value hashes, independent maximum-cardinality matching, saved localization errors and NMS separation are verified. Full per-frame results and failure overlays remain available alongside aggregate metrics.", styles["BodyCompact"]),
    Paragraph("The executed project.ipynb calls the PowerShell entry point and includes diagnosis, controls, verification, plots and a switch to rerun both complete sweeps. A pinned environment, dataset fetcher, fixed configuration, saved masks and source evidence support reproduction. No pre-existing source or weights are imported into the detector.", styles["BodyCompact"]),
    Paragraph("Limits and next scientific steps", styles["Heading2"]),
    Paragraph("Official masks and experimental grouped splits were not located in checked sources. Five frames from one known collection cannot establish independent-acquisition generalization. Development profiles informed method design; additional frames are diagnostics, not an official test split. Mask subtype names, physical pixel calibration and score calibration remain unresolved. Nearest interpolation is a basic comparator, not FSHNet or the strongest reconstruction approach. Local phase drift, false alarms and insufficient support at low budgets remain failure modes.", styles["BodyCompact"]),
    Paragraph("Before an official result, establish target subtype definitions, mask provenance and acquisition grouping; then freeze a grouped development/evaluation protocol, compare stronger reconstruction under the same measurements, repeat masks and timing trials, and test lattice drift and dose/noise sensitivity. Nothing was published, submitted or sent to anyone.", styles["BodyCompact"]),
    Paragraph("Reproduce", styles["Heading2"]),
    Paragraph("./fetch_data.ps1 -Lattice<br/>./run.ps1 -Lattice -Sweep<br/>./run.ps1 -Lattice -Additional<br/>./complete_project.ps1", styles["SmallCompact"]),
    Paragraph("Sources", styles["Heading2"]),
    Paragraph("Chen, Yuan &amp; You, Science Advances 12, eaed0583 (2026), doi:10.1126/sciadv.aed0583. Author dataset record: doi:10.5281/zenodo.18340509. Images: huggingface.co/datasets/gary23ai/EMSeek, revision 8f4a987c78af743098459e5d467f2c1b5f5c11b3. Challenge: KalininGroup/2026_ML_for_Microscopy, 1.25. Sampling reference: icthrm/Sparse-Sampling-Reconstruction (He et al., ICCV 2021). Exact snapshots and verification limits are in research/.", styles["SmallCompact"])]
pdf_path = out / "project-summary.pdf"
story.append(Paragraph("Page 2 of 2", styles["SmallCompact"]))
SimpleDocTemplate(str(pdf_path), pagesize=letter, rightMargin=40, leftMargin=40, topMargin=32, bottomMargin=30).build(story)
pdf = pymupdf.open(pdf_path)
assert len(pdf) == 2
for number, page in enumerate(pdf):
    assert len(page.get_text()) > 500
    page.get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4)).save(preview / f"summary-page-{number+1}.png")
if "--pdf-only" in sys.argv:
    print(f"Built and rendered {pdf_path}")
    raise SystemExit(0)

# Captioned silent demo: six 20-second scenes, no external media.
scenes = [
    ("The question", "Can sparse measurements localize defects\nwithout completing the actual intensity image?\n\nWSe2 / Challenge 1.25\nFive official frames, four matched budgets.\nPROVISIONAL: no official held-out split."),
    ("Why the first baseline failed", "Annotated centers are weak relative to normal bright peaks.\nOnly 1/447 development centers exceeds the old contrast threshold.\nAuthor metadata confirms both non-background colors are defect-related.\nChemical subtype names remain unresolved."),
    ("A lattice-aware measurement readout", "Measured values + coordinates\n    -> Bragg frequencies and local periodic background\n    -> observed intensity deficits\n    -> defect-score map and nonmaximum suppression\n\nComparator: the same measurements -> nearest reconstruction -> deficit scoring.\nNo target labels or unobserved pixel values enter inference."),
    ("The measured trade-off", "Two additional frames; same frozen configuration and observed pixels.\nPrecision, recall, misses and false positives must be read together.\nNo independent-acquisition or minimum-budget conclusion."),
    ("Successes and failures remain visible", "Fixed central crop of frame 4 at 20.3125% sampling.\nCyan circles: supplied targets. Lime crosses: predictions.\nThe full original frame, not this crop, was evaluated."),
    ("Reproducible, provisional, local", "Checks: input hashes, paired observations, independent matching,\nNMS and invariance to randomized unobserved pixels.\n\nStill unresolved: official masks, grouped splits, subtype names.\nCPU timings are single runs, not a real-time claim.\n\nRun complete_project.ps1. No publication, submission or outreach.")]
for number, (title, caption) in enumerate(scenes):
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor="#102d39")
    fig.text(.06, .91, title, color="#73e0cf", fontsize=30, weight="bold")
    fig.text(.06, .055, f"WSe2 sparse lattice deficits | provisional local study | {number+1}/6", color="#b3c7cc", fontsize=13)
    if number == 1:
        ax = fig.add_axes([.05, .30, .90, .48])
        ax.imshow(PILImage.open(root / "results" / "label_diagnosis" / "centered_patch_means.png"))
        ax.axis("off")
        fig.text(.06, .24, caption, color="white", fontsize=18, linespacing=1.5, va="top")
    elif number == 3:
        ax = fig.add_axes([.06, .27, .88, .53])
        ax.imshow(PILImage.open(out / "additional_precision_recall.png"))
        ax.axis("off")
        fig.text(.06, .22, caption, color="white", fontsize=18, linespacing=1.4, va="top")
    elif number == 4:
        raw = np.array(PILImage.open(root / "data" / "atomic_defects__WSe2__image__4.png"))
        boxes = np.loadtxt(root / "data" / "atomic_defects__WSe2__bbox__4.txt", ndmin=2)
        truth = boxes[:, [2, 1]] * raw.shape - .5
        for col, method in enumerate([None, "sparse_lattice_deficit", "nearest_then_lattice_deficit"]):
            ax = fig.add_axes([.06+.305*col, .30, .28, .49])
            ax.imshow(raw, cmap="gray", vmin=0, vmax=255)
            ax.scatter(truth[:, 1], truth[:, 0], s=45, facecolors="none", edgecolors="cyan")
            if method:
                points = np.load(root / "results" / "lattice_additional" / f"predictions_image4_{method}_k13.npz")["coordinates_yx"]
                ax.scatter(points[:, 1], points[:, 0], s=35, marker="x", color="lime")
            ax.set_xlim(384, 640)
            ax.set_ylim(640, 384)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(["Reference + annotations", "Direct sparse deficit", "Nearest then deficit"][col], color="white", fontsize=16)
        fig.text(.06, .22, caption, color="white", fontsize=18, linespacing=1.4, va="top")
    else:
        fig.text(.07, .68, caption, color="white", fontsize=23 if number != 2 else 21, va="top", linespacing=1.65)
    fig.savefig(preview / f"scene-{number+1}.png", dpi=120)
    plt.close(fig)
concat = []
for number in range(6):
    concat += [f"file '{(preview / f'scene-{number+1}.png').as_posix()}'", "duration 20"]
concat += [f"file '{(preview / 'scene-6.png').as_posix()}'"]
concat_path = preview / "demo-scenes.txt"
concat_path.write_text("\n".join(concat)+"\n")
ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
video_path = out / "project-demo.mp4"
command = [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_path),
    "-t", "120", "-r", "15", "-vf", "format=yuv420p", "-c:v", "libx264", "-preset", "medium",
    "-crf", "22", "-threads", "2", "-movflags", "+faststart", str(video_path)]
result = subprocess.run(command, capture_output=True, text=True)
(preview / "video-encoding.log").write_text(result.stderr)
result.check_returncode()
inspection = subprocess.run([ffmpeg, "-i", str(video_path)], capture_output=True, text=True)
(preview / "video-metadata.txt").write_text(inspection.stderr)
duration_match = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", inspection.stderr)
assert duration_match is not None
duration_seconds = 3600*int(duration_match[1]) + 60*int(duration_match[2]) + float(duration_match[3])
assert abs(duration_seconds-120) < .2
subprocess.run([ffmpeg, "-y", "-ss", "65", "-i", str(video_path), "-frames:v", "1", str(preview / "encoded-demo-frame.png")], capture_output=True, check=True)
(out / "demo-script.md").write_text("# Captioned 120-second demo (silent)\n\n" + "\n\n".join(f"## {i*20}-{(i+1)*20} seconds: {title}\n\n{caption}" for i, (title, caption) in enumerate(scenes)))
(out / "manifest.json").write_text(json.dumps(dict(status="PROVISIONAL_LOCAL_DELIVERABLES", pdf_pages=2,
    demo_duration_seconds=duration_seconds, demo_audio="silent; full captions", submitted=False,
    outputs=[pdf_path.name, video_path.name, "demo-script.md", "../project.ipynb"]), indent=2))
print(f"Built {pdf_path} and {video_path}")
