const path = require("path");
const fs = require("fs");
const PptxGenJS = require("pptxgenjs");

const ROOT = "/home/Ubuntu/2026_ML_for_Microscopy/2. Physics Discovery/2.2 Graphen Force-Field Discovery";
const FIGS = path.join(ROOT, "results/figures");
const OUT_PPTX = path.join(ROOT, "Graphene_Force_Field_5Slides.pptx");

const SLIDES = [
  {
    title: "50-Frame 100 kV STEM Movie of Si-Doped Graphene",
    fig: "slide_raw_stem_0_49.png",
    aspect: 1514 / 774,
    takeaway:
      "Slow 33.5 s frames average out thermal motion (ruling out Boltzmann inversion by 14x), leaving 2D static defects and 33% carbon loss.",
  },
  {
    title: "3-Fold Si Pushes Carbons Out and Buckles Out of Plane",
    fig: "slide2_geometry.png",
    aspect: 2124 / 930,
    takeaway:
      "Stacking 22 cleaned STEM sites (left) measures a +0.14 Å push (1.58 Å in 2D); 3D PBE DFT relaxation (right) shows a 1.76 Å bond buckled 1.29 Å above graphene.",
  },
  {
    title: "100 kV Knock-On Physics Explains Etching and Si Survival",
    fig: "ladder_step5_evolution.png",
    aspect: 2649 / 793,
    takeaway:
      "Edge C leaves 9x faster than bulk C and C next to Si leaves 5.4x faster, while heavier Si resists direct hits and enriches 1.54x on hole edges.",
  },
  {
    title: "Model Size Must Match the Data",
    fig: "doc_fig1_model_tradeoff.png",
    aspect: 2070 / 756,
    takeaway:
      "Pair and EAM fail without bond angles, while fine-tuning MACE (9M weights) on 50 noisy frames weakens graphene stiffness by 26%.",
  },
  {
    title: "Validated Potential Energy U(r) and Force F(r) Curves",
    fig: "doc_fig2_validated_potentials.png",
    aspect: 2034 / 1026,
    takeaway:
      "Tersoff Hybrid (STEM + light 3D DFT anchor) and zero-shot MACE-OMAT-0 match PBE DFT on both C–C and 3-fold Si–C, unlike Boltzmann inversion.",
  },
];

function fitBox(aspect, box) {
  let w = box.w;
  let h = w / aspect;
  if (h > box.h) {
    h = box.h;
    w = h * aspect;
  }
  return {
    x: box.x + (box.w - w) / 2,
    y: box.y + (box.h - h) / 2,
    w,
    h,
  };
}

async function main() {
  const pres = new PptxGenJS();
  pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
  pres.author = "Graphene Force-Field Discovery";
  pres.title = "Learning Interatomic Forces in Si-Doped Graphene (5-Slide Summary)";

  const FIG_BOX = { x: 0.45, y: 0.86, w: 9.10, h: 3.74 };

  SLIDES.forEach((item, idx) => {
    const slide = pres.addSlide();
    slide.background = { color: "FFFFFF" };

    // 1. Single clean title
    slide.addText(item.title, {
      x: 0.5,
      y: 0.24,
      w: 9.0,
      h: 0.46,
      fontFace: "Arial",
      fontSize: 21,
      bold: true,
      color: "111827",
      valign: "middle",
      margin: 0,
    });

    // 2. One large centered figure preserving native aspect ratio
    const imgPath = path.join(FIGS, item.fig);
    if (!fs.existsSync(imgPath)) {
      throw new Error("Missing figure: " + imgPath);
    }
    const pos = fitBox(item.aspect, FIG_BOX);
    slide.addImage({
      path: imgPath,
      x: pos.x,
      y: pos.y,
      w: pos.w,
      h: pos.h,
    });

    // Subtle bottom hairline
    slide.addShape(pres.ShapeType.line, {
      x: 0.5,
      y: 4.74,
      w: 9.0,
      h: 0,
      line: { color: "E5E7EB", width: 0.75 },
    });

    // 3. One crisp takeaway at the bottom
    slide.addText(item.takeaway, {
      x: 0.5,
      y: 4.82,
      w: 8.45,
      h: 0.58,
      fontFace: "Arial",
      fontSize: 13,
      color: "1F2937",
      valign: "middle",
      margin: 0,
    });

    // Subtle page counter
    slide.addText(`${idx + 1} / ${SLIDES.length}`, {
      x: 9.0,
      y: 4.96,
      w: 0.5,
      h: 0.3,
      fontFace: "Arial",
      fontSize: 9.5,
      color: "9CA3AF",
      align: "right",
      valign: "middle",
      margin: 0,
    });
  });

  await pres.writeFile({ fileName: OUT_PPTX });
  console.log("Built:", OUT_PPTX);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
