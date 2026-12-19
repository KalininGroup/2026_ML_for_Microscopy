// Plain fourteen-slide deck for the ~2.5-minute submission video: white slides, black text, the figures from
// scripts/make_paper_figures.py. Narration: each slide's speaker notes and docs/video_script.md.
// Run: NODE_PATH=<node_modules> node scripts/build_video_deck.js
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/Users/justin/.claude/skills/synced/44e801a4-c4f8-459c-8f90-2623734c8452_c8430d6e-df72-4cf4-8f7a-6d58c0b01faa/pptx/scripts/apply_theme.js");

const REPO = "/Users/justin/Desktop/MIC Hackathon/Multiscale Registration for Electron Tomograms/ML4MicroscopyHackathon3";
const FIG = REPO + "/docs/figures/paper/";
const OUT = REPO + "/docs/video_deck.pptx";
const NARRATION = require(REPO + "/scripts/video_narration.json");

const THEME = {
  name: "Plain",
  headFontFace: "Arial",
  bodyFontFace: "Arial",
  colors: {
    dk1: "000000", lt1: "FFFFFF", dk2: "000000", lt2: "F2F2F2",
    accent1: "404040", accent2: "595959", accent3: "7F7F7F", accent4: "A6A6A6",
    accent5: "BFBFBF", accent6: "262626", hlink: "000000", folHlink: "404040",
  },
};

// image size in pixels, read from the PNG header
const size = (f) => { const b = fs.readFileSync(f); return [b.readUInt32BE(16), b.readUInt32BE(20)]; };

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9"; // 10 x 5.625
  pres.title = "Multiscale registration of electron tomograms";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  pres.defineSlideMaster({
    title: "Title",
    background: { color: C.background1 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.6, w: 8.6, h: 1.2, fontSize: 32, bold: true, color: C.text1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 3.0, w: 8.6, h: 1.2, fontSize: 16, color: C.text1, valign: "top", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "Figure",
    background: { color: C.background1 },
    slideNumber: { x: 9.3, y: 5.25, w: 0.4, h: 0.25, fontSize: 9, color: C.accent3 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.6, fontSize: 24, bold: true, color: C.text1, valign: "top", align: "left", margin: 0 }, text: "" } },
    ],
  });

  // a figure scaled to fit the box (x, y, w, h), centred horizontally
  const figure = (s, file, x, y, w, h, name) => {
    const [pw, ph] = size(FIG + file);
    let fw = w, fh = w * ph / pw;
    if (fh > h) { fh = h; fw = h * pw / ph; }
    s.addImage({ path: FIG + file, x: x + (w - fw) / 2, y, w: fw, h: fh, objectName: name });
    return y + fh;
  };
  const note = (s, text, y) => s.addText(text, { x: 0.5, y, w: 9.0, h: 0.4, fontSize: 14, color: C.text1, margin: 0, isTextBox: true });
  let i = 0;
  const notes = (s) => { s.addNotes(NARRATION[i].time + "\n" + NARRATION[i].say); i++; };
  const slide = (title) => { const s = pres.addSlide({ masterName: "Figure" }); s.addText(title, { placeholder: "title" }); return s; };

  // 1
  let s = pres.addSlide({ masterName: "Title" });
  s.addText("Multiscale Registration for Electron Tomograms", { placeholder: "title" });
  s.addText("ML4Microscopy Hackathon 3, challenge 1.6\nJonghun Lee, Dithik Ilapperuma, Alexander Bluff\ngithub.com/jonghunlee05/ML4MicroscopyHackathon3", { placeholder: "body" });
  notes(s);

  // 2  required outputs
  s = slide("Three required outputs");
  const cell = (t, o = {}) => ({ text: t, options: { fontSize: 13, color: "000000", valign: "middle", ...o } });
  const head = (t) => cell(t, { bold: true, fill: { color: "F2F2F2" } });
  s.addTable([
    [head("Expected output"), head("What we deliver")],
    [cell("1. Automated registration of multiscale datasets", { bold: true }), cell("One command places all 14 high-mag tomograms in the medium tomogram (and medium in low): a 4 × 4 transform and a label per tomogram, no manual input")],
    [cell("2. Aligned 2D images and 3D volumes", { bold: true }), cell("Each high-mag tomogram resampled into the medium and low frames, the medium tomogram on each high-mag grid, a mosaic volume, 2D overlays")],
    [cell("3. Quantitative assessment of accuracy and reliability", { bold: true }), cell("True error on 48 synthetic tomograms with known pose, a 28-tomogram null test, agreement across 3 reconstructions, a reliability label per placement")],
  ], { x: 0.5, y: 1.15, w: 9.0, colW: [3.0, 6.0], border: { type: "solid", pt: 0.75, color: "808080" }, margin: 0.08, rowH: [0.4, 0.95, 0.95, 0.95], objectName: "Outputs table" });
  notes(s);

  // 3  data
  s = slide("Data and task");
  let yb = figure(s, "fig1_data.png", 0.5, 1.1, 9.0, 3.4, "Data");
  note(s, "Find the 3D position, rotation, scale and depth of 14 high-mag tomograms in the medium-mag tomogram.", yb + 0.2);
  notes(s);

  // 4  pipeline
  s = slide("Method: architecture");
  figure(s, "fig2_architecture.png", 0.3, 0.85, 9.4, 4.7, "Architecture");
  notes(s);

  // 5  2D method
  s = slide("Method: 2D search (top row)");
  figure(s, "fig2_architecture_2d.png", 0.15, 1.2, 9.7, 4.2, "Architecture 2D");
  notes(s);

  // 6  3D method
  s = slide("Method: 3D refinement and label (bottom row)");
  figure(s, "fig2_architecture_3d.png", 0.15, 1.2, 9.7, 4.2, "Architecture 3D");
  notes(s);

  // 7  output 1
  s = slide("Output 1 · Automated registration (9 / 4 / 1)");
  figure(s, "fig3_footprints.png", 0.5, 1.0, 9.0, 4.4, "Footprints");
  notes(s);

  // 8  output 2: 2D
  s = slide("Output 2 · Aligned 2D image (ts_011)");
  figure(s, "fig8_aligned2d.png", 0.5, 1.2, 9.0, 4.0, "Aligned 2D");
  notes(s);

  // 9  output 2: 3D video
  s = slide("Output 2 · Aligned 3D volumes in the medium tomogram");
  const cover = "image/png;base64," + fs.readFileSync(FIG + "rotate3d_cover.png").toString("base64");
  const [vw, vh] = size(FIG + "rotate3d_cover.png");
  const vH = 4.4, vW = vH * vw / vh;
  s.addMedia({ type: "video", path: FIG + "rotate3d.mp4", cover, x: (10 - vW) / 2, y: 1.0, w: vW, h: vH, objectName: "3D rotation" });
  notes(s);

  // 9b  output 2: depth sweep video
  s = slide("Output 2 · Depth sweep through ts_003");
  const dcover = "image/png;base64," + fs.readFileSync(FIG + "depth_sweep_cover.png").toString("base64");
  const [dw, dh] = size(FIG + "depth_sweep_cover.png");
  const dH = 4.4, dW = dH * dw / dh;
  s.addMedia({ type: "video", path: FIG + "depth_sweep.mp4", cover: dcover, x: (10 - dW) / 2, y: 1.0, w: dW, h: dH, objectName: "Depth sweep" });
  notes(s);

  // 10  output 2: orthoslices
  s = slide("Output 2 · 3D volume, orthogonal cuts (ts_003)");
  figure(s, "fig5_orthoslices.png", 0.5, 1.1, 9.0, 4.2, "Orthoslices");
  notes(s);

  // 11  output 3: accuracy
  s = slide("Output 3 · Accuracy on known-pose synthetics");
  yb = figure(s, "fig6_benchmark.png", 0.5, 1.05, 9.0, 3.5, "Benchmark");
  note(s, "Null test: 28 of 28 tomograms that cannot match are labelled unreliable.", yb + 0.2);
  notes(s);

  // 12  output 3: reliability
  s = slide("Output 3 · Reliability: agreement across reconstructions");
  yb = figure(s, "fig7_crossrec.png", 0.5, 1.05, 9.0, 3.7, "Cross-reconstruction");
  note(s, "Reliable placements move 0.4–1.8 nm (under half a medium voxel).", yb + 0.2);
  notes(s);

  // 13  summary
  s = slide("Summary");
  s.addText([
    { text: "Output 1: all 14 tomograms processed automatically; 9 reliable, 4 uncertain, 1 unreliable", options: { bullet: true, breakLine: true } },
    { text: "Output 2: aligned 2D images, 3D volumes and mosaic in the medium and low frames", options: { bullet: true, breakLine: true } },
    { text: "Output 3: 23 / 24 synthetic within 4 nm; 28 / 28 null flagged; 0.4–1.8 nm across reconstructions", options: { bullet: true, breakLine: true } },
    { text: "Limits: depth, and non-rigid warping (worst reliable 5.8 nm on the harder benchmark)", options: { bullet: true, breakLine: true } },
    { text: "CPU only; code and README at github.com/jonghunlee05/ML4MicroscopyHackathon3", options: { bullet: true } },
  ], { x: 0.5, y: 1.2, w: 9.0, h: 3.8, fontSize: 17, color: C.text1, margin: 0, valign: "top", paraSpaceAfter: 12, isTextBox: true, objectName: "Summary list" });
  notes(s);

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
