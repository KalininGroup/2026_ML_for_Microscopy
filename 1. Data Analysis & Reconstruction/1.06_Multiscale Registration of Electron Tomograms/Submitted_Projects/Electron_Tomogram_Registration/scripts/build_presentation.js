const fs = require("fs");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const md = require("react-icons/md");
const { applyTheme } = require("/Users/justin/.claude/skills/synced/44e801a4-c4f8-459c-8f90-2623734c8452_c8430d6e-df72-4cf4-8f7a-6d58c0b01faa/pptx/scripts/apply_theme.js");

const REPO = "/Users/justin/Desktop/MIC Hackathon/Multiscale Registration for Electron Tomograms/ML4MicroscopyHackathon3/";
const FIG = REPO + "docs/figures/";
const OUT = REPO + "docs/presentation.pptx";

const THEME = {
  name: "Tomogram Presentation",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B1B1B", lt1: "FFFFFF", dk2: "1F2A36", lt2: "F2F4F6",
    accent1: "F47230", accent2: "257DE0", accent3: "0AAC23", accent4: "FBB315",
    accent5: "DC3C3D", accent6: "5C5C5C", hlink: "257DE0", folHlink: "5C5C5C",
  },
};
const HEX = THEME.colors;

async function icon(name, color) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(md[name], { color: "#" + color, size: 256 }));
  return "image/png;base64," + (await sharp(Buffer.from(svg)).png().toBuffer()).toString("base64");
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9";
  pres.title = "Multiscale registration of electron tomograms";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  pres.defineSlideMaster({
    title: "Dark",
    background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.0, w: 5.3, h: 2.3, fontSize: 32, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.5, w: 5.2, h: 1.4, fontSize: 15, color: "D5DCE3", valign: "top", align: "left", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "DarkList",
    background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.45, w: 8.8, h: 0.8, fontSize: 30, bold: true, color: C.background1, valign: "top", align: "left", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "Content",
    background: { color: C.background1 },
    slideNumber: { x: 9.25, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: C.accent6 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.75, fontSize: 26, bold: true, color: C.text2, valign: "top", align: "left", margin: 0 }, text: "" } },
    ],
  });

  const T = (s, text, o) => s.addText(text, { margin: 0, isTextBox: true, ...o });
  const caption = (s, text, y, o = {}) => T(s, text, { x: 0.5, y, w: 9.0, h: 0.45, fontSize: 14, color: C.accent6, ...o });
  const iconRow = async (s, ic, head, sub, x, y, w, dark = false) => {
    s.addShape(pres.shapes.OVAL, { x, y, w: 0.62, h: 0.62, fill: { color: dark ? C.accent1 : C.background2 }, line: { type: "none" }, objectName: "Icon circle " + head });
    s.addImage({ data: await icon(ic, dark ? "FFFFFF" : HEX.accent1), x: x + 0.14, y: y + 0.14, w: 0.34, h: 0.34, objectName: "Icon " + head });
    T(s, [{ text: head, options: { bold: true, fontSize: 16, color: dark ? C.background1 : C.text2, breakLine: true } }, { text: sub, options: { fontSize: 13, color: dark ? "D5DCE3" : C.accent6 } }],
      { x: x + 0.8, y: y - 0.12, w, h: 0.86, valign: "middle" });
  };

  // 1 title
  pres.addSection({ title: "Opening" });
  let s = pres.addSlide({ masterName: "Dark", sectionTitle: "Opening" });
  s.addText("Placing 14 high-mag tomograms inside one medium-mag tomogram, automatically, with a reliability label on every result", { placeholder: "title" });
  s.addText("Challenge 1.6 · Multiscale registration for electron tomograms\nML4Microscopy Hackathon 3 · Rosalind Franklin Institute", { placeholder: "body" });
  s.addImage({ path: FIG + "footprints.png", x: 6.15, y: 0.6, w: 3.45, h: 3.45, objectName: "Footprints" });
  T(s, "13 of 14 placed: 9 reliable, 4 uncertain", { x: 6.15, y: 4.15, w: 3.45, h: 0.4, fontSize: 12, color: "B8C2CC" });
  s.addNotes("We built a pipeline that finds where each high-magnification tomogram sits in the medium-magnification one, chains through to the low-mag overview, and says how much to trust each answer. 13 of 14 placed; the one we can't confirm, we say so.");

  // 2 problem
  pres.addSection({ title: "Problem" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Problem" });
  s.addText("One cell, three zoom levels, one shared frame", { placeholder: "title" });
  s.addImage({ path: FIG + "zoom.png", x: 0.5, y: 1.25, w: 9.0, h: 9.0 * 740 / 2498, objectName: "Zoom levels" });
  const hard = [["MdZoomOutMap", "3.6× scale gap", "11 Å vs 40 Å"], ["MdLayers", "Thin specimen", "cell in z 0–40"], ["MdBlurOn", "Missing wedge", "z-elongation"], ["MdGridView", "Look-alikes", "repetitive texture"]];
  for (let k = 0; k < hard.length; k++) await iconRow(s, hard[k][0], hard[k][1], hard[k][2], 0.5 + k * 2.3, 4.35, 1.45);
  s.addNotes("Low mag 140 Å, 14 µm field. Medium 40 Å, 4.5 µm. High 11 Å, 0.6 µm, 14 tomograms. No fiducials and no stage metadata in the archives, so there is no starting guess. Outputs required: automated registration, aligned 2D/3D outputs, quantitative accuracy and reliability.");

  // 3 pipeline
  pres.addSection({ title: "Method" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Method" });
  s.addText("2D finds where on the floor plan; 3D finds the floor", { placeholder: "title" });
  s.addImage({ path: FIG + "kd/architecture.png", x: 1.4, y: 1.08, w: 7.2, h: 7.2 * 1462 / 2720, objectName: "Architecture" });
  caption(s, "Flatten both tomograms → FFT search for x, y, angle → slide the box in depth → Powell refines 7 numbers → check and label; the ML model (purple) must confirm every reliable one.", 5.05, { fontSize: 12, align: "center", h: 0.35 });
  s.addNotes("Analogy: the medium tomogram is a building, each high-mag tomogram one small room. 2D flattens both into top-down pictures and finds where on the floor plan the room is; no floor is chosen there. 3D then holds that spot, slides the box up and down to find the depth, and fine-tunes. The 2D step uses FFT-based masked normalised cross-correlation, so every position is scored at once and nothing depends on a starting guess. 3D refinement is a 7-parameter Powell optimisation (in-plane angle, two tilts, 3D shift, scale) of z(NCC) + z(NGF). Every result is restarted from perturbed starts to measure stability.");

  // 4 search
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Method" });
  s.addText("The FFT scores every position at once: no local traps", { placeholder: "title" });
  s.addImage({ path: FIG + "search.png", x: 0.9, y: 1.15, w: 8.2, h: 8.2 * 902 / 1998, objectName: "Score map" });
  caption(s, "Fused score for ts_003 at every position in the 1122 × 1122 medium image: one clear peak.", 4.95, { align: "center" });
  s.addNotes("Masked NCC: template zero-mean inside a disc mask; local sums of f and f squared computed by convolution with the mask. Cost O(N log N) per angle for all N positions.");

  // 5 joint fit
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Method" });
  s.addText("Idea 1: all tomograms share one geometry (joint fit)", { placeholder: "title" });
  T(s, [{ text: "9", options: { color: C.accent6 } }, { text: "  →  ", options: { color: "C2C2C2" } }, { text: "12", options: { color: C.accent1 } }],
    { x: 0.5, y: 1.35, w: 4.4, h: 1.5, fontSize: 76, bold: true, fontFace: THEME.headFontFace, align: "center" });
  T(s, "of 14 placed: free fit → joint fit", { x: 0.5, y: 2.9, w: 4.4, h: 0.45, fontSize: 17, color: C.text2, align: "center" });
  T(s, "Rescued ts_002 and ts_007 (wrong angle in the free fit)", { x: 0.5, y: 3.35, w: 4.4, h: 0.45, fontSize: 13, color: C.accent6, align: "center" });
  await iconRow(s, "MdRotateRight", "Rotation 1.07° ± 0.17°", "shared by all tomograms", 5.3, 1.35, 3.6);
  await iconRow(s, "MdAspectRatio", "Scale ×1.035 ± 0.003", "relative to the voxel-size ratio", 5.3, 2.35, 3.6);
  await iconRow(s, "MdFilterNone", "Leave-one-out", "estimated from 7 confident fits, never from itself", 5.3, 3.35, 3.6);
  s.addNotes("Medians of the confident free fits, leaving the tomogram under test out of its own estimate. Then rotation ±3°, tilts ±4°, scale ±1.5% around that prior: the hard 7-D search becomes a position search.");

  // 6 evidence
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Method" });
  s.addText("Idea 2: structure beats raw intensity; fusing is best", { placeholder: "title" });
  s.addImage({ path: FIG + "membrane.png", x: 0.5, y: 1.3, w: 4.7, h: 4.7 * 831 / 1713, objectName: "Membrane filter" });
  T(s, "Membrane: Sato ridge filter. MIND: local self-similarity, blind to contrast. Maps are z-scored and averaged; the 2D winner decides the position.", { x: 0.5, y: 3.75, w: 4.7, h: 0.9, fontSize: 13, color: C.accent6 });
  s.addChart(pres.charts.BAR, [{ name: "Mean margin (z)", labels: ["Intensity, whole volume", "Intensity, slab", "Membrane, slab", "MIND, slab", "Intensity + membrane", "+ MIND (used)"], values: [8.7, 12.0, 15.4, 12.6, 17.8, 22.6] }], {
    x: 5.5, y: 1.2, w: 4.1, h: 3.3, barDir: "bar", objectName: "Margin chart",
    chartColors: ["C2C2C2", "C2C2C2", "C2C2C2", "C2C2C2", "C2C2C2", HEX.accent1],
    showTitle: true, title: "How clearly the right spot wins (z)", titleFontSize: 12, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 12, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.0",
    catAxisLabelColor: HEX.accent6, catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", catAxisOrientation: "maxMin",
    valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false, barGapWidthPct: 40,
  });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 5.5, y: 4.6, w: 4.1, h: 0.45, fill: { color: C.background2 }, line: { type: "none" }, rectRadius: 0.08, objectName: "Learned tile" });
  T(s, [{ text: "Learned CNN channel: ", options: { bold: true, color: C.text2 } }, { text: "v2 (no high-mag training): 12 / 12; now part of the label", options: { color: C.accent6 } }], { x: 5.65, y: 4.6, w: 3.9, h: 0.45, fontSize: 12, valign: "middle" });
  s.addNotes("Margin = how many standard deviations the winning position stands above the best competitor elsewhere, averaged over the 12 placed tomograms. Every channel finds the same position for all 12; fusion more than doubles the margin over the baseline. Be honest: this is the 2D comparison script (competitors more than 20 px away). In the full joint fit MIND changes no placement and moves the mean margin only from 14.9 to 15.4 z. Learned channel: Siamese CNN trained on the 8 reliable placements, tested only on tomograms it never saw. It finds all 12 but with mean margin 6.6, and fused with the others gives 17.5 vs 17.8, so we do not use it. It memorises 8 training tomograms; more data is the fix.");

  // 6b NGF
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Method" });
  s.addText("Idea 3: compare edge directions in 3D (NGF)", { placeholder: "title" });
  s.addImage({ path: FIG + "poster_ngf_effect.png", x: 0.5, y: 1.1, w: 9.0, h: 9.0 * 1010 / 2578, objectName: "NGF effect" });
  T(s, [{ text: "3D objective = ½ z(patch NCC) + ½ z(NGF). ", options: { bold: true, color: C.text2 } }, { text: "NGF is 1 where edges are parallel, whatever the contrast; NCC is averaged over a 4 × 4 patch grid; both are z-scored against 16 wrong poses.", options: { color: C.accent6 } }],
    { x: 0.5, y: 4.7, w: 9.0, h: 0.5, fontSize: 13 });
  s.addNotes("Normalised gradient fields, Haber and Modersitzki 2006. Mean of (grad v · grad t)^2 over (|grad v|^2 + eps^2)(|grad t|^2 + eps^2). Weak in raw units (0.124 at the match vs about 0.10 off target), so we z-score each term against 16 deliberately shifted poses. Effect: median worst disagreement between IsoNet, raw and deconvolved placements drops from 3.3 to 1.6 nm for reliable, 37 to 8.9 nm for uncertain. Labels at that stage unchanged at 8/4/2 (the overhang term later made ts_001 reliable: final 9/3/2). Reported NCC is still plain NCC.");

  // 7 results
  pres.addSection({ title: "Results" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("9 reliable, 4 uncertain, 1 unreliable", { placeholder: "title" });
  s.addImage({ path: FIG + "footprints.png", x: 0.5, y: 1.15, w: 4.1, h: 4.1, objectName: "Footprints" });
  const leg = [[HEX.accent3, "solid", "9 reliable", "NCC ≥ 0.2, margin ≥ 4 z, restarts agree ≤ 1 voxel, CNN agrees"], [HEX.accent4, "dash", "4 uncertain", "position clear; depth loose or 3D match weak"], [HEX.accent5, "sysDot", "1 unreliable", "ts_008: weak match, candidate only"]];
  leg.forEach(([col, dash, h, t], k) => {
    const y = 1.35 + k * 1.15;
    s.addShape(pres.shapes.RECTANGLE, { x: 5.0, y: y + 0.1, w: 0.55, h: 0.55, fill: { type: "none" }, line: { color: col, width: 3, dashType: dash }, objectName: "Legend " + h });
    T(s, [{ text: h, options: { bold: true, fontSize: 17, color: C.text2, breakLine: true } }, { text: t, options: { fontSize: 13, color: C.accent6 } }], { x: 5.8, y, w: 3.7, h: 0.8, valign: "middle" });
  });
  T(s, "All three tests + CNN = reliable; two tests, or CNN disagrees = uncertain; fewer = unreliable.", { x: 5.0, y: 4.75, w: 4.5, h: 0.4, fontSize: 12, color: C.accent6 });
  s.addNotes("Be upfront: the 4.0 z margin threshold was chosen after seeing the data. Placed tomograms have 7.1–19.1, ts_008 has 2.8.");

  // 8 accuracy
  const dist = { "001": ["reliable", 0.6], "002": ["uncertain", 7.4], "003": ["reliable", 0.4], "004": ["reliable", 0.8], "005": ["uncertain", 10.6], "006": ["uncertain", 4.1], "007": ["reliable", 1.0], "008": ["unreliable", 8.5], "009": ["reliable", 1.3], "010": ["uncertain", 5.9], "011": ["reliable", 1.8], "012": ["reliable", 0.8], "013": ["reliable", 1.6], "015": ["reliable", 1.2] };
  const order = Object.keys(dist).sort((a, b) => dist[a][1] - dist[b][1]);
  const series = ["reliable", "uncertain", "unreliable"].map((lab) => ({ name: lab, labels: order, values: order.map((t) => (dist[t][0] === lab ? dist[t][1] : 0)) }));
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("Re-runs on other reconstructions agree within 4 nm", { placeholder: "title" });
  s.addChart(pres.charts.BAR, series, {
    x: 0.5, y: 1.15, w: 6.0, h: 4.05, barDir: "col", barGrouping: "stacked", objectName: "Agreement chart",
    chartColors: [HEX.accent3, HEX.accent4, HEX.accent5],
    showTitle: true, title: "Worst corner displacement vs IsoNet result (nm)", titleFontSize: 12, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
    catAxisLabelColor: HEX.accent6, catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt",
    valAxisLabelColor: HEX.accent6, valAxisLabelFontSize: 11, valAxisLabelFontFace: "+mn-lt", valAxisMaxVal: 12,
    valGridLine: { color: "E7E7E7", size: 0.75 }, catGridLine: { style: "none" },
    showLegend: true, legendPos: "t", legendFontSize: 12, legendColor: HEX.accent6, legendFontFace: "+mn-lt", barGapWidthPct: 40,
  });
  T(s, "< ½ voxel", { x: 6.9, y: 1.45, w: 2.7, h: 0.8, fontSize: 38, bold: true, color: C.accent3, fontFace: THEME.headFontFace });
  T(s, "Reliable: 0.4–1.8 nm. The medium-mag voxel is 4 nm.", { x: 6.9, y: 2.3, w: 2.6, h: 0.8, fontSize: 14, color: C.text2 });
  T(s, "Uncertain 4.1–10.6 nm, unreliable 8.5 nm: labels track error as a group.", { x: 6.9, y: 3.25, w: 2.6, h: 0.8, fontSize: 14, color: C.accent6 });
  T(s, "Precision, not ground truth: a shared bias would not show.", { x: 6.9, y: 4.2, w: 2.6, h: 0.8, fontSize: 12, italic: true, color: C.accent6 });
  s.addNotes("Raw, deconvolved and IsoNet are independent processings of the same tilt series. The whole pipeline is rerun on each and we compare the worst-corner displacement of the placed box.");

  // 9 three mags + outputs
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("Medium → low lines up all three magnifications", { placeholder: "title" });
  s.addImage({ path: FIG + "three_levels.png", x: 0.5, y: 1.15, w: 4.6, h: 4.6 * 440 / 729, objectName: "Three levels" });
  T(s, "Medium → low: rotation 2.1°, scale ×0.987, NCC 0.54, restart spread 0.3 nm", { x: 0.5, y: 4.05, w: 4.6, h: 0.6, fontSize: 12, color: C.accent6 });
  s.addImage({ path: FIG + "seam.png", x: 5.4, y: 1.15, w: 4.1, h: 4.1 * 861 / 1713, objectName: "Mosaic seam" });
  T(s, [{ text: "Outputs: ", options: { bold: true, color: C.text2 } }, { text: "4×4 transforms (voxel and Å), each tomogram resampled into the other frame (MRC), mosaic plus label volume.", options: { color: C.accent6 } }],
    { x: 5.4, y: 3.35, w: 4.1, h: 1.2, fontSize: 13 });
  s.addNotes("High to low is the product of the two transforms. In the mosaic, membranes run continuously across the pasted box edges: a visual check that needs no ground truth.");

  // 9a the result in 3D (videos)
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("The result in 3D", { placeholder: "title" });
  s.addMedia({ type: "video", path: FIG + "kd/anim/rotate3d.mp4", cover: "image/png;base64," + fs.readFileSync(FIG + "kd/anim/rotate3d_cover.png").toString("base64"),
    x: 0.5, y: 1.15, w: 4.4, h: 4.4 * 616 / 1056, objectName: "Rotating 3D view" });
  s.addMedia({ type: "video", path: FIG + "kd/anim/depth_sweep.mp4", cover: "image/png;base64," + fs.readFileSync(FIG + "kd/anim/depth_sweep_cover.png").toString("base64"),
    x: 5.1, y: 1.15, w: 4.4, h: 4.4 * 660 / 1040, objectName: "Depth sweep" });
  T(s, [{ text: "Left: ", options: { bold: true, color: C.text2 } }, { text: "all 14 boxes at their fitted depth and tilt, on the real medium image.", options: { color: C.accent6 } }], { x: 0.5, y: 4.05, w: 4.4, h: 0.75, fontSize: 13 });
  T(s, [{ text: "Right: ", options: { bold: true, color: C.text2 } }, { text: "sweeping down through ts_003; membranes run straight across the pasted edge at every depth.", options: { color: C.accent6 } }], { x: 5.1, y: 4.05, w: 4.4, h: 0.75, fontSize: 13 });
  s.addNotes("Both are videos: click to play (or they start in slideshow). The right one is the strongest visual check: if depth or tilt were wrong, membranes would jump at the orange outline as we move through depth. Files: docs/figures/kd/anim/*.mp4 and .gif.");

  // 9b low frame
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("All 14 high-mag tomograms in the low-mag frame", { placeholder: "title" });
  s.addImage({ path: REPO + "results/low_frame/mosaic_preview.png", x: 0.5, y: 1.2, w: 9.0, h: 9.0 * 649 / 1815, objectName: "Low-frame mosaic" });
  T(s, [{ text: "Low mag alone  ·  medium pasted in, high mag on top  ·  footprints ", options: { color: C.accent6 } }, { text: "(blue medium, green reliable, amber uncertain)", options: { color: C.accent6, italic: true } }], { x: 0.5, y: 4.45, w: 9.0, h: 0.35, fontSize: 12 });
  T(s, "Chained transforms M(h→l) = M(m→l) · M(h→m); sampled along the specimen plane, which sits ~3° tilted in the low frame.", { x: 0.5, y: 4.8, w: 9.0, h: 0.4, fontSize: 13, color: C.text2 });
  s.addNotes("results/low_frame holds the low crop, the medium and all 14 high-mag tomograms resampled into the low frame, the mosaic and its label volume, and transforms_low_frame.json.");

  // 9c benchmark
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("Known answers: reliable means correct", { placeholder: "title" });
  s.addImage({ path: FIG + "benchmark.png", x: 0.5, y: 1.1, w: 9.0, h: 9.0 * 782 / 2210, objectName: "Benchmark figure" });
  [["22 / 22", "synthetic tomograms labelled reliable are within 2.4 nm of the truth", C.accent3],
   ["28 / 28", "tomograms that cannot match (mirrored, rotated 90°) labelled unreliable", C.accent3],
   ["1.4 z", "largest margin any null reached; the threshold is 4 z", C.text2]].forEach(([n, t, col], k) => {
    const x = 0.5 + k * 3.05;
    T(s, n, { x, y: 4.35, w: 1.25, h: 0.6, fontSize: 26, bold: true, color: col, fontFace: THEME.headFontFace, valign: "middle" });
    T(s, t, { x: x + 1.3, y: 4.3, w: 1.65, h: 0.75, fontSize: 11, color: C.accent6, valign: "middle" });
  });
  s.addNotes("24 synthetic tomograms cut from the deconvolved medium tomogram at known poses, with fine detail, independent noise and a 60 degree missing wedge; noise calibrated so the true-pose NCC is 0.45, 0.35 or 0.25, bracketing the real 0.34-0.49. Fitted against IsoNet. 23 of 24 within 4 nm; the miss is the one labelled unreliable. Caveat: synthetic data are easier than real; none showed the restart spread of the real uncertain ones. Final pipeline (patch NCC, overhang at half weight): largest reliable error 2.33 nm (2.37 before patch NCC, 2.44 before the overhang term).");

  // 9d harder benchmark
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("Harder known answers: warping costs precision", { placeholder: "title" });
  s.addImage({ path: FIG + "kd/hard_benchmark.png", x: 0.5, y: 1.15, w: 5.6, h: 5.6 * 760 / 1793, objectName: "Hard benchmark figure" });
  [["19 / 21", "labelled reliable are within 4 nm of the truth", C.accent3], ["5.8 nm", "worst reliable: under warping the label can be ~1.5 voxels optimistic", C.accent4]].forEach(([n, t, col], k) => {
    T(s, n, { x: 6.4, y: 1.3 + k * 1.35, w: 3.1, h: 0.6, fontSize: 30, bold: true, color: col, fontFace: THEME.headFontFace });
    T(s, t, { x: 6.4, y: 1.9 + k * 1.35, w: 3.1, h: 0.6, fontSize: 13, color: C.accent6 });
  });
  T(s, "24 more synthetic tomograms: warped (up to 3 voxels), dose-blurred, and shallow (depth 0–12, where the real uncertain ones sit).", { x: 0.5, y: 3.85, w: 9.0, h: 0.7, fontSize: 14, color: C.text2 });
  s.addNotes("make_benchmark.py --distort 3 --dose 1.5 --z-range 0 12 --seed 2. Smooth displacement field, Gaussian blur plus a 15 percent contrast drift. Final pipeline (patch NCC). Before patch NCC: 19 reliable all within 3.0 nm, 5 uncertain. Patch NCC places three hard cases much better (21 to 6.3, 13.5 to 5.8, 21 to 4.1 nm) but labels two of them reliable, and loses one (1.4 to 549 nm, flagged unreliable). Kept because it is clearly better on real data. Two label checks (patch agreement, curvature error bars) were tested against fixed rules and failed.");

  // 9e depth posterior
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("How sure is each depth?", { placeholder: "title" });
  s.addImage({ path: FIG + "kd/depth_posterior.png", x: 0.5, y: 1.15, w: 9.0, h: 9.0 * 700 / 3084, objectName: "Depth posterior figure" });
  T(s, [{ text: "Reliable: ", options: { bold: true, color: C.text2 } }, { text: "one sharp depth (90% within 4–8 nm).  ", options: { color: C.accent6 } },
    { text: "Uncertain: ", options: { bold: true, color: C.text2 } }, { text: "still one depth, but a broad peak (12–16 nm), so they stay uncertain.", options: { color: C.accent6 } }],
    { x: 0.5, y: 3.4, w: 9.0, h: 0.7, fontSize: 15 });
  T(s, "The 3D score along depth, turned into a probability; the temperature is set so the reliable depths from the other two reconstructions fall inside the 90% interval (16/16).", { x: 0.5, y: 4.15, w: 9.0, h: 0.7, fontSize: 12, color: C.accent6 });
  s.addNotes("p(z) proportional to exp((J(z) - max J)/T). Grey curve: box overhang ignored; orange: overhang counted in full (earlier scans). A rescan of the final fits at half weight gives one depth mode for every tomogram (p at least 0.88); the second peaks in these curves came from alternative in-plane poses. Uncertain ones have a broad peak: 90 percent interval 12-16 nm against 4-8 nm.");

  // 9f learned cross-check
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("A learned check in every label", { placeholder: "title" });
  s.addImage({ path: FIG + "kd/learned_check.png", x: 0.5, y: 1.1, w: 5.6, h: 5.6 * 887 / 1659, objectName: "Learned check figure" });
  T(s, "A CNN that never saw high-mag data must confirm every reliable placement (within 16 nm), or it drops to uncertain.", { x: 6.4, y: 1.15, w: 3.1, h: 1.0, fontSize: 13, color: C.text2 });
  [["14 / 14", "real, on all 3 reconstructions", C.accent3], ["24 / 24", "synthetic, nothing demoted", C.accent3], ["0 / 28", "null tomograms confirmed", C.accent5]].forEach(([n, t, col], k) => {
    T(s, n, { x: 6.4, y: 2.25 + k * 0.72, w: 1.35, h: 0.6, fontSize: 22, bold: true, color: col, fontFace: THEME.headFontFace, valign: "middle" });
    T(s, t, { x: 7.8, y: 2.25 + k * 0.72, w: 1.7, h: 0.6, fontSize: 11, color: C.accent6, valign: "middle" });
  });
  T(s, "Inside the 2D score instead it moved ts_009 by 53 nm, so it only checks.", { x: 6.4, y: 4.45, w: 3.1, h: 0.6, fontSize: 11, italic: true, color: C.accent6 });
  s.addNotes("Agreement = the CNN's own best 2D peak within 4 medium voxels of the placed box. It never moves a placement, it can only demote. Rule fixed before testing: no real reliable demoted, at most one correct synthetic demoted. Result: nothing demoted, no label changes here; nulls: its peak is 108+ voxels away, so a placement with no real match would be caught. Limit: a look-alike spot that fools both (the one synthetic miss) is not caught. Version 2 of the learned channel (learned_channel.py --synthetic-source): Siamese CNN, 3000 steps on a CPU runner, 3.8 h. Version 1, trained on the 8 placements that were reliable at the time, memorised them and did not help. Whether v2 joins the fused 2D score is decided by the benchmark run learned-fusion.yml, with half-image models so no synthetic case is scored by a model that saw its region.");

  // 10 limits
  pres.addSection({ title: "Close" });
  s = pres.addSlide({ masterName: "DarkList", sectionTitle: "Close" });
  s.addText("What we can't claim yet, and what's next", { placeholder: "title" });
  await iconRow(s, "MdHelpOutline", "ts_008 unconfirmed, ts_006 weak", "Their 2D margins beat every null tomogram and the CNN agrees, but the 3D NCC is only 0.16 and 0.11.", 0.6, 1.5, 8.2, true);
  await iconRow(s, "MdLayers", "ts_002, ts_005, ts_010: depth loose", "Floor-plan position solid; the depth has one broad peak, so restarts and reconstructions disagree by 6–11 nm.", 0.6, 2.5, 8.2, true);
  await iconRow(s, "MdStraighten", "No fiducials", "True error comes from synthetic tomograms, which are easier than real data.", 0.6, 3.5, 8.2, true);
  T(s, "Next: sharper depth evidence for the uncertain four · spot checks · a CNN check for depth, not only position", { x: 0.6, y: 4.65, w: 8.8, h: 0.4, fontSize: 14, color: "B8C2CC" });

  // backups
  pres.addSection({ title: "Backup" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Backup" });
  s.addText("Backup: global layout rule (occupied-area exclusion)", { placeholder: "title" });
  await iconRow(s, "MdBlock", "Rule", "An area is not imaged twice at high mag: candidates overlapping a placed footprint by > 25% are excluded.", 0.5, 1.4, 8.3);
  await iconRow(s, "MdCheckCircleOutline", "Result on this dataset", "No change: ts_006 and ts_008 were not competing with occupied areas.", 0.5, 2.5, 8.3);
  await iconRow(s, "MdShield", "Why keep it", "A safeguard for larger datasets with more look-alike positions.", 0.5, 3.6, 8.3);

  s = pres.addSlide({ masterName: "Content", sectionTitle: "Backup" });
  s.addText("Backup: why not the organiser's SSIM score", { placeholder: "title" });
  T(s, "0.07–0.25", { x: 0.5, y: 1.4, w: 4.2, h: 1.0, fontSize: 54, bold: true, color: C.accent5, fontFace: THEME.headFontFace });
  T(s, "SSIM for high ↔ medium, even at correct placements", { x: 0.5, y: 2.45, w: 4.2, h: 0.5, fontSize: 15, color: C.text2 });
  T(s, "In the first free fit it ranked a clearly wrong placement (ts_002) highest. High- and medium-mag images differ in resolution and noise, so SSIM's contrast and structure terms stay low. We report it, but decide on NCC, margin and stability.", { x: 5.0, y: 1.45, w: 4.5, h: 2.4, fontSize: 15, color: C.accent6 });
  T(s, "Medium → low, where resolutions are closer: SSIM 0.49", { x: 0.5, y: 3.6, w: 9.0, h: 0.5, fontSize: 14, color: C.accent6 });

  s = pres.addSlide({ masterName: "Content", sectionTitle: "Backup" });
  s.addText("Backup: variants tested (round 1)", { placeholder: "title" });
  const hd = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 } } });
  const rows = [[hd("Variant"), hd("IsoNet labels"), hd("Worst cross-rec., reliable"), hd("Synthetic ≤ 4 nm"), hd("min / tomogram")],
    ["Previous (MIND + NGF)", "8 / 4 / 2", "3.8 nm", "23 / 24", "3.7"],
    ["+ wedge-aware score", "9 / 3 / 2", { text: "92 nm", options: { color: HEX.accent5 } }, "23 / 24", "6.3"],
    ["+ multistart", "9 / 4 / 1", { text: "88 nm", options: { color: HEX.accent5 } }, "23 / 24", "10.6"],
    ["+ both", "10 / 2 / 2", { text: "89 nm", options: { color: HEX.accent5 } }, "23 / 24", "15.0"],
    ["+ overhang counted in full", "10 / 3 / 1", { text: "10 nm", options: { color: HEX.accent5 } }, { text: "19 / 24", options: { color: HEX.accent5 } }, "7.0"],
    ["+ overhang at weight 0.25", "9 / 3 / 2", { text: "10 nm", options: { color: HEX.accent5 } }, "23 / 24", "5.6"],
    ["+ overhang at weight 0.5 (kept)", "9 / 3 / 2", { text: "3.8 nm", options: { color: HEX.accent3 } }, "23 / 24", "7.7"],
    ["+ depth profile", "7 / 5 / 2", { text: "5.3 nm", options: { color: HEX.accent5 } }, { text: "22 / 24", options: { color: HEX.accent5 } }, "6.6"],
    ["+ affine polish ±2%", "5 / 8 / 1", { text: "5.5 nm", options: { color: HEX.accent5 } }, "23 / 24", "14.8"],
    ["+ CNN in the 2D score", "10 / 3 / 1", { text: "53 nm", options: { color: HEX.accent5 } }, "23 / 24", "6.3"]];
  s.addTable(rows, { x: 0.5, y: 1.1, w: 9.0, colW: [2.6, 1.5, 2.1, 1.5, 1.3], fontSize: 11, color: HEX.dk1, fontFace: "Calibri", border: { type: "solid", pt: 0.75, color: "C9CED4" }, rowH: 0.28, objectName: "Variant table" });
  T(s, "Rules fixed beforehand: reliable ≤ 4 nm across reconstructions, ≥ 23/24 synthetic within 4 nm, reliable synthetic error no worse, 28/28 null unreliable. Only the overhang at weight 0.5 passed (the CNN was then adopted as a label check instead).", { x: 0.5, y: 4.4, w: 9.0, h: 0.75, fontSize: 13, color: C.accent6 });

  s = pres.addSlide({ masterName: "Content", sectionTitle: "Backup" });
  s.addText("Backup: depth variants (round 2)", { placeholder: "title" });
  const rows2 = [[hd("Variant"), hd("IsoNet labels"), hd("Worst cross-rec., reliable"), hd("Synthetic ≤ 4 nm"), hd("Reliable synth. max")],
    ["Previous (overhang 0.5)", "9 / 3 / 2", "3.8 nm", "23 / 24", "2.37 nm"],
    ["Multi-slab 2.5D search", "10 / 3 / 1", { text: "10.4 nm", options: { color: HEX.accent5 } }, "23 / 24", "2.37 nm"],
    ["Physics transfer (blur + cone)", "10 / 3 / 1", { text: "8.0 nm", options: { color: HEX.accent5 } }, "23 / 24", { text: "3.37 nm", options: { color: HEX.accent5 } }],
    ["3D MIND in the objective", "8 / 5 / 1", { text: "50.8 nm", options: { color: HEX.accent5 } }, "23 / 24", { text: "3.53 nm", options: { color: HEX.accent5 } }],
    ["Specimen mask", "9 / 4 / 1", { text: "6.5 nm", options: { color: HEX.accent5 } }, "24 / 24", { text: "2.96 nm", options: { color: HEX.accent5 } }],
    [{ text: "Patch-robust NCC (final)", options: { bold: true } }, { text: "9 / 4 / 1", options: { bold: true } }, { text: "1.8 nm", options: { bold: true, color: HEX.accent3 } }, { text: "23 / 24", options: { bold: true } }, { text: "2.33 nm", options: { bold: true, color: HEX.accent3 } }]];
  s.addTable(rows2, { x: 0.5, y: 1.1, w: 9.0, colW: [2.6, 1.5, 2.1, 1.5, 1.3], fontSize: 12, color: HEX.dk1, fontFace: "Calibri", border: { type: "solid", pt: 0.75, color: "C9CED4" }, rowH: 0.32, objectName: "Depth variant table" });
  T(s, "Same four rules. Only patch NCC passed: the box is scored as a 4 × 4 grid of patches weighted by structure, so one blank or damaged region cannot pull the depth. Fitting all three reconstructions jointly made the uncertain ones stable (11 / 2 / 1) but removes the independent cross-check, so it is not used.", { x: 0.5, y: 3.6, w: 9.0, h: 1.2, fontSize: 13, color: C.accent6 });

  s = pres.addSlide({ masterName: "Content", sectionTitle: "Backup" });
  s.addText("Backup: compute and reproducibility", { placeholder: "title" });
  await iconRow(s, "MdCloudDownload", "Streaming data", "Zenodo archives read on the fly and stopped early: 7.3 GB of 72 GB.", 0.5, 1.3, 8.3);
  await iconRow(s, "MdMemory", "CPU for everything but the CNN", "GitHub Actions and Kaggle; joint fit ~3–5 min per tomogram. CNN: 63 GPU minutes.", 0.5, 2.2, 8.3);
  await iconRow(s, "MdCode", "One command per step", "Free fit, joint fit, export, medium → low; 27 unit tests (see README).", 0.5, 3.1, 8.3);
  await iconRow(s, "MdVerified", "Clean-copy check passed", "Fresh clone on GitHub, README install: 27/27 tests pass; ts_003 and ts_012 reproduced exactly, same labels and CNN check (final pipeline, patch NCC).", 0.5, 4.0, 8.3);

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
