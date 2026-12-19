/**
 * Build Graphene_Force_Field_Report.docx — strictly <= 2 pages (US Letter, 11 pt Arial),
 * plain human prose, simple structure (Main Findings -> Method -> Results -> Future Work),
 * and 2 clean figures.
 */

const fs = require("fs");
const path = require("path");
const {
  Document,
  Packer,
  Paragraph,
  TextRun,
  HeadingLevel,
  AlignmentType,
  BorderStyle,
  ShadingType,
  WidthType,
  Table,
  TableRow,
  TableCell,
  ImageRun,
  LevelFormat,
  Footer,
  PageNumber,
} = require("docx");

const ROOT = "/home/Ubuntu/2026_ML_for_Microscopy/2. Physics Discovery/2.2 Graphen Force-Field Discovery";
const FIGS = path.join(ROOT, "results", "figures");
const OUT_DOCX = path.join(ROOT, "Graphene_Force_Field_Report.docx");

// US Letter (12240 x 15840 DXA), 0.8" L/R margins (1152 DXA) -> content width = 9936 DXA (6.9 in)
const CONTENT_W = 9936;
const BLACK = "1A1A1A";
const MUTED = "555555";
const BORDER = "CCCCCC";

function bodyP(text, after = 85) {
  return new Paragraph({
    spacing: { before: 0, after, line: 252 },
    children: [new TextRun({ text, font: "Arial", size: 22, color: BLACK })],
  });
}

function plainBullet(text) {
  return new Paragraph({
    numbering: { reference: "simpleBullets", level: 0 },
    spacing: { before: 0, after: 55, line: 248 },
    children: [new TextRun({ text, font: "Arial", size: 22, color: BLACK })],
  });
}

function sectionHeading(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    children: [new TextRun({ text, font: "Arial", size: 26, bold: true, color: BLACK })],
  });
}

function smallTable(headers, rows, colWidths) {
  const bdr = { style: BorderStyle.SINGLE, size: 4, color: BORDER };
  const borders = { top: bdr, bottom: bdr, left: bdr, right: bdr };

  const headerRow = new TableRow({
    tableHeader: true,
    children: headers.map((txt, i) =>
      new TableCell({
        width: { size: colWidths[i], type: WidthType.DXA },
        shading: { fill: "EFEFEF", type: ShadingType.CLEAR },
        borders,
        margins: { top: 60, bottom: 60, left: 85, right: 85 },
        children: [
          new Paragraph({
            spacing: { before: 0, after: 0 },
            alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
            children: [new TextRun({ text: txt, font: "Arial", size: 19, bold: true, color: BLACK })],
          }),
        ],
      })
    ),
  });

  const bodyRows = rows.map((row) =>
    new TableRow({
      children: row.map((txt, i) =>
        new TableCell({
          width: { size: colWidths[i], type: WidthType.DXA },
          borders,
          margins: { top: 50, bottom: 50, left: 85, right: 85 },
          children: [
            new Paragraph({
              spacing: { before: 0, after: 0 },
              alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
              children: [new TextRun({ text: txt, font: "Arial", size: 19, bold: i === 0, color: BLACK })],
            }),
          ],
        })
      ),
    })
  );

  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: colWidths,
    rows: [headerRow, ...bodyRows],
  });
}

function figure(imgPath, widthPx, heightPx, captionText) {
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 55, after: 35 },
      keepNext: true,
      children: [
        new ImageRun({
          type: "png",
          data: fs.readFileSync(imgPath),
          transformation: { width: widthPx, height: heightPx },
        }),
      ],
    }),
    new Paragraph({
      spacing: { before: 0, after: 95, line: 230 },
      children: [new TextRun({ text: captionText, font: "Arial", size: 18, italic: true, color: MUTED })],
    }),
  ];
}

async function build() {
  const doc = new Document({
    creator: "Challenge 2.2",
    title: "Learning Interatomic Forces in Si-Doped Graphene from STEM",
    numbering: {
      config: [
        {
          reference: "simpleBullets",
          levels: [
            {
              level: 0,
              format: LevelFormat.BULLET,
              text: "•",
              alignment: AlignmentType.LEFT,
              style: {
                paragraph: { indent: { left: 400, hanging: 200 } },
                run: { font: "Arial", size: 22, color: BLACK },
              },
            },
          ],
        },
      ],
    },
    styles: {
      default: {
        document: {
          run: { font: "Arial", size: 22, color: BLACK },
        },
        heading1: {
          run: { font: "Arial", size: 26, bold: true, color: BLACK },
          paragraph: {
            spacing: { before: 140, after: 60 },
            keepNext: true,
            border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "DDDDDD", space: 3 } },
          },
        },
      },
    },
    sections: [
      {
        properties: {
          page: {
            size: { width: 12240, height: 15840 }, // US Letter
            margin: { top: 936, bottom: 936, left: 1080, right: 1080 }, // 0.65" top/bot, 0.75" L/R
          },
        },
        footers: {
          default: new Footer({
            children: [
              new Paragraph({
                alignment: AlignmentType.RIGHT,
                children: [
                  new TextRun({ children: [PageNumber.CURRENT], font: "Arial", size: 17, color: MUTED }),
                  new TextRun({ text: " / ", font: "Arial", size: 17, color: MUTED }),
                  new TextRun({ children: [PageNumber.TOTAL_PAGES], font: "Arial", size: 17, color: MUTED }),
                ],
              }),
            ],
          }),
        },
        children: [
          // Title
          new Paragraph({
            spacing: { before: 0, after: 30 },
            children: [
              new TextRun({
                text: "Learning Interatomic Forces in Si-Doped Graphene from STEM",
                font: "Arial",
                size: 30,
                bold: true,
                color: BLACK,
              }),
            ],
          }),
          new Paragraph({
            spacing: { before: 0, after: 80 },
            children: [
              new TextRun({
                text: "50-frame 100 kV HAADF-STEM movie (Valleti et al., Sci. Adv. 2021), validated with PBE DFT and MACE-OMAT-0",
                font: "Arial",
                size: 19,
                italic: true,
                color: MUTED,
              }),
            ],
          }),

          // 1. Main Findings
          sectionHeading("Main Findings"),
          plainBullet(
            "We rule out Boltzmann inversion because it gives a C–C bond stiffness of 3.25 eV/Å² instead of 46.0 eV/Å² from DFT. This 14x error happens because each 33.5 s frame averages out thermal motion. The measured 0.089 Å bond spread is imaging noise."
          ),
          plainBullet(
            "The raw STEM data is noisy and drifted, so we clean it by lattice calibration, strip alignment, and Si persistence filtering. This reveals a +0.141 Å (+7.8σ) static strain around interior 3-fold Si and selective 100 kV etching where edge C leaves 9x faster than bulk C while Si enriches 1.54x on hole edges."
          ),
          plainBullet(
            "We try Pair Morse, EAM, Tersoff, and MACE models for the interatomic forces. We fit them to cleaned Si patches with 3D Relax-and-Compare, and test MACE zero-shot and fine-tuned. We judge each model on three criteria: graphene stiffness for physical realism, unseen Si sites to explain the STEM data, and agreement with DFT for accuracy. Pair and EAM fail without bond angles, and fine-tuning MACE on 50 noisy frames weakens graphene by 26%. A 5-parameter Tersoff model with a light 3D DFT anchor best matches both STEM and DFT."
          ),

          // 2. Method
          sectionHeading("Method"),
          bodyP(
            "Pixels to distance. The movie has 50 frames with 2D C and Si positions, no heights (z), and no atom IDs. We fit each frame's honeycomb to graphene's 1.42 Å bond. This gives 0.1571 Å/px (8.04 nm view) and removes a 4.3% scan skew."
          ),
          bodyP(
            "Data cleaning. We align frame drift in 16 strips (76–89% atom match). We keep only Si seen within 0.40 Å on consecutive frames, leaving 53 clean physical Si sites. We raise the Si–C cutoff from 1.82 to 2.15 Å to cut circular patches (radius 5.6 Å) around 3-fold (22 patches) and 2-fold edge (59 patches) Si. We split them 70/30 into train and test sets by physical site."
          ),
          bodyP(
            "Models and training. We test Pair Morse (9 parameters), EAM (14), Tersoff (5 Si–C parameters), and MACE-OMAT-0 (9.06M weights). For Morse and Tersoff, we train on STEM patches using 3D Relax-and-Compare. We fix the outer ring (3.2–5.6 Å) and relax the inner core (r ≤ 3.2 Å) in 3D until forces vanish. The loss is the 2D position error (RMSD) between the projected core and STEM positions, minimized with Nelder–Mead. For Tersoff Hybrid, we add a light 3D DFT penalty on Si height and bond length. For MACE, we test zero-shot use and fine-tune only its readout layer (2,192 weights) on 12 train patches with Adam for 20 epochs. Its loss minimizes squared in-plane forces, mean(F_xy²), assuming static equilibrium. We validate all models with PBE DFT, 300 K MD, and 100 kV beam-hit MD."
          ),

          // 3. Results
          sectionHeading("Results"),
          bodyP(
            "Morse and EAM lack bond angles. They make floppy sheets (~0.3 vs. ~140 N/m). They give high error on unseen Si sites (0.92–1.28 Å; Fig. 1A). Tersoff keeps graphene stiff (166.4 N/m). It lowers unseen 3-fold Si error by 7% (0.238 to 0.221 Å). Zero-shot MACE gives the best pure-carbon physics (136.1 N/m). Fine-tuning MACE on 50 noisy frames drops C–C stiffness from 47.7 to 33.9 eV/Å² (Fig. 1B). It gives almost no test gain."
          ),

          ...figure(
            path.join(FIGS, "doc_fig1_model_tradeoff.png"),
            445,
            162,
            "Figure 1. (A) 2D error on unseen Si sites for all four models. (B) Fine-tuning MACE on 50 noisy frames cuts graphene stiffness by 26%."
          ),

          bodyP(
            "Fitting Tersoff only to clean STEM averages matches DFT's 5-shell strain. It also matches MACE's 9.1 eV Si binding energy with zero DFT input. However, 2D images only show projected length, sqrt(r² - z²). Shorter and flatter 3D bonds look identical in 2D. A light 3D DFT anchor breaks this tie. It matches DFT's 3-fold Si height (1.292 vs. 1.286 Å). Figure 2 and Table 1 show the final curves. MACE matches DFT within 0.01 Å in bond length and +11–12% in stiffness. Tersoff Hybrid matches both STEM and DFT."
          ),

          ...figure(
            path.join(FIGS, "doc_fig2_validated_potentials.png"),
            445,
            225,
            "Figure 2. Potential energy U(r) and force F(r) for C–C (left) and 3-fold Si–C (right). Boltzmann inversion is far too flat."
          ),

          smallTable(
            ["Bond / Site", "STEM (2D proj.)", "Tersoff (Hybrid)", "MACE-OMAT-0", "PBE DFT (Ref)"],
            [
              ["C–C (graphene)", "1.420 Å (ruler)", "r0 1.439 Å, stiff 39.0", "r0 1.421 Å, stiff 51.1", "r0 1.425 Å, stiff 46.0 eV/Å²"],
              ["3-fold bulk Si–C", "1.575 ± 0.027 Å", "3D 1.68, z 1.29, stiff 45.8", "3D 1.773, z 1.31, stiff 40.7", "3D 1.764, z 1.29, stiff 35.7"],
              ["2-fold edge Si–C", "1.699 ± 0.025 Å", "r0 1.69 Å, stiff 38.4", "r0 1.829, z 0.08, stiff 34.9", "3D 1.766, proj. 1.668 Å"],
              ["4-fold bulk Si–C", "1.697 Å (n = 21)", "r0 1.892, z 0.16 Å", "r0 1.873, z 0.02 Å", "r0 1.903, z 0.03 Å"],
            ],
            [1760, 1660, 2220, 2220, 2220]
          ),

          // 4. Future Work
          sectionHeading("Future Work"),
          plainBullet(
            "Use small-angle tilt or focal-series STEM to measure Si height. This breaks the 2D projection tie without DFT."
          ),
          plainBullet(
            "Record movies at 60, 80, and 100 kV with known dose. Knock-out rates can then measure bond-breaking energies."
          ),
          plainBullet(
            "Use STEM defects to pick a few targeted DFT runs. Do not fine-tune large ML models on noisy frames. Apply this workflow to MoS₂ and h-BN."
          ),
        ],
      },
    ],
  });

  const buf = await Packer.toBuffer(doc);
  fs.writeFileSync(OUT_DOCX, buf);
  console.log("Built:", OUT_DOCX, `(${(buf.length / 1024).toFixed(1)} KB)`);
}

build().catch((err) => {
  console.error(err);
  process.exit(1);
});
