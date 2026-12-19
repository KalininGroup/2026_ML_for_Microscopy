// Video deck (8 slides, 16:9) for the submission video. One slide per section of docs/narration.md;
// the narration goes into the speaker notes. Every number comes from results/tables/ (no new analysis).
//
// Usage (pptxgenjs installed outside the repo):
//   NODE_PATH=D:/Proyectos/video-kit/node/node_modules node docs/slides/build_deck.js
//   optional: APPLY_THEME=<pptx skill>/scripts/apply_theme.js writes the theme colours
// Output: docs/slides/deck.pptx
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..", "..");
const FIG = (f) => path.join(ROOT, "results", "figures", f);
const OUT = path.join(__dirname, "deck.pptx");
const REPO = "github.com/Jesus-OP/ai-strain-beyond-dic";

const THEME = {
  name: "AI strain beyond DIC",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "14202C", lt1: "FFFFFF", dk2: "3B4652", lt2: "EEF2F6",
    accent1: "257DE0", // ours (same blue as the figures)
    accent2: "B8431B", // failure / do not trust (same as the confidence colormap)
    accent3: "8A949C", // baselines (grey)
    accent4: "F2A600", // highlight on dark slides (amber)
    accent5: "3B4652", accent6: "00B894",
    hlink: "257DE0", folHlink: "8A949C",
  },
};
const HEX = THEME.colors;

// ---------- speaker notes = docs/narration.md
const NARR = (() => {
  const md = fs.readFileSync(path.join(ROOT, "docs", "narration.md"), "utf8");
  const parts = md.split(/^## Slide \d+\s*$/m).slice(1);
  return parts.map((p) => p.trim().replace(/\s+/g, " "));
})();

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "AI strain beyond DIC · MicroSapiens";
pres.author = "Team MicroSapiens";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---------- layouts
pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 0.9, w: 7.0, h: 2.2, fontSize: 44, bold: true,
      align: "left", color: C.background1, valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.3, w: 7.0, h: 1.2, fontSize: 22, align: "left",
      color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 36, bold: true,
      align: "left", color: C.text1, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "MicroSapiens · Challenge 1.23 · AI strain beyond DIC", options: { x: 0.6, y: 7.0, w: 8, h: 0.3,
      fontSize: 10, color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent3, align: "right" },
});

const card = (slide, x, y, w, h, name, fill = C.background2) =>
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill },
    line: { color: fill }, objectName: name });
const tb = (slide, text, opts) => slide.addText(text, { isTextBox: true, margin: 0, ...opts });
const dot = (slide, x, y, d, opts, name) =>
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, objectName: name, ...opts });
const big = (slide, text, x, y, w, color, size = 40, h = 0.85) =>
  tb(slide, text, { x, y, w, h, fontSize: size, bold: true, color, fontFace: THEME.headFontFace, valign: "middle" });
const badge = (slide, x, y, n, name) => {
  dot(slide, x, y, 0.62, { fill: { color: HEX.accent1 }, line: { color: HEX.accent1 } }, name);
  tb(slide, String(n), { x, y, w: 0.62, h: 0.62, fontSize: 22, bold: true, color: C.background1, align: "center",
    valign: "middle", fontFace: THEME.headFontFace });
};

// ---------- 1 · title
pres.addSection({ title: "Problem" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Problem" });
s.addText("AI strain beyond DIC", { placeholder: "title" });
s.addText("Dense displacement and strain from SEM image pairs in about half a second, with a confidence map",
  { placeholder: "body" });
tb(s, [{ text: "Team MicroSapiens", options: { bold: true, color: HEX.lt1, breakLine: true } },
  { text: "Jorge Reig Calatayud · Miguel Baeza Sánchez · Luis Álvarez Mira", options: { breakLine: true } },
  { text: "José Francisco Cánovas Cerezo · Carmen Vidal Amorós · Jesús Ortiz Perona" }],
  { x: 0.8, y: 4.85, w: 7.4, h: 1.0, fontSize: 14, color: C.accent3, paraSpaceAfter: 2, objectName: "team" });
tb(s, [{ text: "Microscopy Hackathon 3 · Challenge 1.23", options: { color: HEX.accent4, breakLine: true } },
  { text: REPO, options: { color: HEX.lt1, hyperlink: { url: "https://" + REPO } } }],
  { x: 0.8, y: 6.05, w: 7.4, h: 0.75, fontSize: 14, paraSpaceAfter: 4, objectName: "event and repo" });
card(s, 8.15, 1.5, 4.6, 4.45, "hero frame", C.background1);
s.addImage({ path: FIG("hero_dense_v.png"), x: 8.35, y: 1.7, w: 4.2, h: 3.15,
  altText: "AI vertical displacement for every pixel of the real x2500 SEM pair; the crack appears as a sharp jump",
  objectName: "hero" });
tb(s, "AI displacement for every pixel of a real SEM pair. The crack is the sharp jump.", { x: 8.45, y: 4.95,
  w: 4.0, h: 0.85, fontSize: 14, italic: true, color: C.text2, align: "center", valign: "middle", objectName: "hero caption" });
s.addNotes(NARR[0]);

// ---------- 2 · problem
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem" });
s.addText("Classical DIC is accurate, but too slow for the test", { placeholder: "title" });
s.addImage({ path: FIG("problem_sem.png"), x: 0.6, y: 1.5, w: 5.2, h: 3.9,
  altText: "Deformed real SEM image at x2500 of a nickel superalloy with a fiducial cross and a crack opening at the right",
  objectName: "sem image" });
tb(s, "Real SEM image (×2500): the γ/γ′ microstructure is the speckle, a crack opens at the right.",
  { x: 0.6, y: 5.55, w: 5.2, h: 0.5, fontSize: 12, italic: true, color: C.accent3, objectName: "sem caption" });
const needs = [
  ["Before the next image", "u, v and εxx, εyy, εxy for every frame while the test runs"],
  ["DIC-level accuracy", "sub-pixel: errors of 0.01 to 0.05 px"],
  ["Know where not to trust it", "cracks, noise and weak texture must be flagged"],
];
needs.forEach(([head, lab], i) => {
  const y = 1.5 + i * 1.32;
  card(s, 6.2, y, 6.5, 1.15, `need ${i + 1}`);
  badge(s, 6.45, y + 0.26, i + 1, `need ${i + 1} badge`);
  tb(s, head, { x: 7.3, y: y + 0.12, w: 5.2, h: 0.45, fontSize: 19, bold: true, color: C.text1, valign: "middle" });
  tb(s, lab, { x: 7.3, y: y + 0.58, w: 5.2, h: 0.45, fontSize: 15, color: C.text2, valign: "middle" });
});
card(s, 6.2, 5.5, 6.5, 1.25, "dic card", C.text1);
tb(s, [{ text: "Subset DIC: ", options: { bold: true, color: HEX.accent4 } },
  { text: "one iterative optimisation per point. " },
  { text: "264 s", options: { bold: true, color: HEX.lt1 } },
  { text: " per 2048 × 1536 frame on 8 CPU threads." }],
  { x: 6.5, y: 5.6, w: 6.0, h: 1.05, fontSize: 17, color: C.background2, valign: "middle", objectName: "dic cost" });
s.addNotes(NARR[1]);

// ---------- 3 · method
pres.addSection({ title: "Method" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("Learn the correlation step for every pixel at once", { placeholder: "title" });
const steps = [
  ["Synthetic ground truth", "γ/γ′, speckle and real SEM crops warped by known fields: bands, bumps, LEFM cracks, SEM noise"],
  ["RefineNet", "warps the image back with the current estimate and predicts a correction and its uncertainty; 0.8 M parameters"],
  ["Ensemble of 3", "spread + predicted σ + forward–backward check → calibrated P(error < 0.1 px)"],
  ["Same strain operator", "one plane-fit gradient for every method, so the comparison with DIC is fair"],
];
steps.forEach(([head, lab], i) => {
  const x = 0.6 + i * 3.08, y = 1.55, w = 2.85;
  card(s, x, y, w, 3.4, `step ${i + 1}`);
  badge(s, x + 0.3, y + 0.3, i + 1, `step ${i + 1} badge`);
  tb(s, head, { x: x + 0.3, y: y + 1.12, w: w - 0.5, h: 0.75, fontSize: 19, bold: true, color: C.text1, valign: "top" });
  tb(s, lab, { x: x + 0.3, y: y + 1.85, w: w - 0.5, h: 1.45, fontSize: 14, color: C.text2, valign: "top" });
  if (i < 3) tb(s, "›", { x: x + w - 0.02, y: y + 1.25, w: 0.25, h: 0.6, fontSize: 30, color: C.accent3, align: "center" });
});
card(s, 0.6, 5.25, 7.3, 1.45, "update card", C.text1);
tb(s, [{ text: "u ← u + Net( I" }, { text: "0", options: { subscript: true } }, { text: " , I" },
  { text: "n", options: { subscript: true } }, { text: "(x + u) )" }],
  { x: 0.9, y: 5.35, w: 6.8, h: 0.7, fontSize: 24, color: C.background1, fontFace: "Cambria", italic: true,
    valign: "middle", objectName: "update rule" });
tb(s, "a learned Gauss–Newton step, repeated 3 times", { x: 0.9, y: 6.05, w: 6.8, h: 0.45, fontSize: 14,
  color: C.accent3, objectName: "update caption" });
tb(s, [{ text: "Trained only on synthetic pairs. ", options: { bold: true, color: HEX.accent1 } },
  { text: "Finite element fields and the real SEM pairs are used only for testing." }],
  { x: 8.2, y: 5.25, w: 4.5, h: 1.45, fontSize: 15, color: C.text2, valign: "middle", objectName: "test only" });
s.addNotes(NARR[2]);

// ---------- 4 · main result vs DIC
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("More accurate than DIC, and almost 500× faster", { placeholder: "title" });
const stat = (y, before, after, lab, name) => {
  card(s, 0.6, y, 6.1, 1.17, name);
  tb(s, [{ text: before, options: { color: HEX.accent3 } }, { text: "  →  ", options: { color: HEX.accent3 } },
    { text: after, options: { color: HEX.accent1 } }],
    { x: 0.9, y: y + 0.08, w: 5.6, h: 0.65, fontSize: 30, bold: true, fontFace: THEME.headFontFace, valign: "middle" });
  tb(s, lab, { x: 0.9, y: y + 0.74, w: 5.6, h: 0.35, fontSize: 14, color: C.text2 });
};
stat(1.5, "0.032", "0.022 px", "displacement error · 270 unseen synthetic pairs · DIC → ours", "syn disp");
stat(2.85, "0.070", "0.049 %", "strain error · same pairs, same strain operator", "syn strain");
stat(4.2, "0.042", "0.032 px", "displacement error · 80 finite element fields never trained on", "fem");
stat(5.55, "264 s", "0.55 s", "per frame · DIC on CPU → one network on GPU (our GPU DIC: 16 s)", "speed");
s.addChart(pres.charts.BAR, [{ name: "RMSE", labels: ["DIC", "Farnebäck", "DIS", "RAFT", "Ours (×3)"],
  values: [32, 99, 66, 122, 22] }], {
  x: 7.0, y: 1.5, w: 5.7, h: 5.2, barDir: "col", valAxisMinVal: 0, valAxisMaxVal: 140,
  chartColors: [HEX.dk2, HEX.accent3, HEX.accent3, HEX.accent3, HEX.accent1], barGapWidthPct: 55,
  showTitle: true, title: "Synthetic displacement error (px, lower is better)", titleFontFace: "+mn-lt",
  titleFontSize: 14, titleColor: HEX.dk2,
  // values are passed ×1000 and shown with a literal "0." so a Spanish-locale PowerPoint cannot print "0,032"
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '"0."000', dataLabelFontSize: 14,
  dataLabelFontFace: "+mn-lt", dataLabelColor: HEX.dk1,
  catAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 14, catAxisLabelColor: HEX.dk2,
  valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false,
  objectName: "rmse chart" });
s.addNotes(NARR[3]);

// ---------- 5 · confidence
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("A confidence map that says where not to trust it", { placeholder: "title" });
s.addImage({ path: FIG("uncertainty_examples.png"), x: 0.6, y: 1.4, w: 7.1, h: 5.26,
  altText: "Synthetic examples with a crack and a shear band: true displacement, network error and confidence, which drops exactly where the error is large",
  objectName: "confidence examples" });
const side = (y, n, lab, col, name) => {
  card(s, 8.1, y, 4.6, 1.6, name);
  big(s, n, 8.4, y + 0.1, 1.6, col, 40, 1.4);
  tb(s, lab, { x: 10.0, y: y + 0.15, w: 2.5, h: 1.3, fontSize: 14, color: C.text2, valign: "middle" });
};
side(1.45, "0.98", "AUROC: separates pixels with error below and above 0.1 px", HEX.accent1, "auroc");
side(3.25, "0.05", "calibration error: predicted confidence matches the observed hit rate", HEX.accent1, "ece");
side(5.05, "0.97", "AUROC at cracks, where every method fails", HEX.accent1, "crack auroc");
s.addNotes(NARR[4]);

// ---------- 6 · real data
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Real SEM pairs: same field as DIC, far less noise", { placeholder: "title" });
s.addImage({ path: FIG("real_bmp_x2500_fields.png"), x: 0.6, y: 1.35, w: 12.1, h: 3.41,
  altText: "Real x2500 pair: DIC (top) and AI (bottom) displacement and strain maps on the same grid; DIC strain is noise, the AI shows the crack tip",
  objectName: "real fields" });
const realc = (x, n, lab, col, name) => {
  card(s, x, 5.0, 3.9, 1.6, name);
  big(s, n, x + 0.3, 5.08, 3.4, col, 32, 0.75);
  tb(s, lab, { x: x + 0.3, y: 5.8, w: 3.4, h: 0.7, fontSize: 14, color: C.text2, valign: "top" });
};
realc(0.6, "0.037 px", "median AI–DIC difference on the ×1000 pair", HEX.accent1, "agreement");
realc(4.7, "6× smoother", "×2500 pair: point-to-point roughness 0.042 px vs 0.24 px for DIC", HEX.accent1, "roughness");
realc(8.8, "0.29", "mean confidence on the noisy ×2500 pair: the map warns the user", HEX.accent2, "low confidence");
s.addNotes(NARR[5]);

// ---------- 7 · failures
pres.addSection({ title: "Close" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Close" });
s.addText("Where it fails", { placeholder: "title" });
const fail = (x, y, n, lab, col, name) => {
  card(s, x, y, 5.95, 2.05, name);
  big(s, n, x + 0.3, y + 0.15, 2.4, col, 34, 1.75);
  tb(s, lab, { x: x + 2.8, y: y + 0.15, w: 2.95, h: 1.75, fontSize: 15, color: C.text2, valign: "middle" });
};
fail(0.6, 1.5, "0.021 vs 0.022", "uniform tension: DIC is slightly better, its affine subset is the exact model", HEX.accent3, "tension");
fail(6.75, 1.5, "0.58 px", "error inside open cracks (DIC: 0.88\u00A0px). Cracks are flagged, not measured", HEX.accent2, "cracks");
fail(0.6, 3.8, "2× worse", "self-supervised tuning of the network on the test image itself", HEX.accent2, "tta");
fail(6.75, 3.8, "≈ 0.5 %", "strain stripes along the SEM scan axes; only 2 real pairs, no real ground truth", HEX.accent2, "scan");
card(s, 0.6, 6.1, 12.1, 0.7, "speed note", C.text1);
tb(s, [{ text: "Honest note on speed: ", options: { bold: true, color: HEX.accent4 } },
  { text: "our DIC on the GPU takes 16 s per frame, so part of the speed-up is implementation." }],
  { x: 0.9, y: 6.15, w: 11.5, h: 0.6, fontSize: 16, color: C.background2, valign: "middle", objectName: "speed honesty" });
s.addNotes(NARR[6]);

// ---------- 8 · take-home
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Close" });
s.addText("Dense strain in under a second", { placeholder: "title" });
s.addText([{ text: "with a map that tells you where not to trust it.", options: { color: HEX.accent4, bold: true } }],
  { placeholder: "body" });
tb(s, [
  { text: "Every number comes from the scripts and tables in the repository", options: { bullet: true, breakLine: true } },
  { text: "Trained on synthetic data only; FEM and real pairs used only for testing", options: { bullet: true, breakLine: true } },
  { text: "Built with Claude Code (AI assistant), directed and reviewed by the team", options: { bullet: true } },
], { x: 0.8, y: 4.6, w: 7.6, h: 1.5, fontSize: 16, color: C.accent3, paraSpaceAfter: 6, objectName: "facts" });
card(s, 9.2, 1.4, 3.3, 3.3, "qr frame", C.background1);
s.addImage({ path: FIG("qr_repo.png"), x: 9.4, y: 1.6, w: 2.9, h: 2.9, altText: "QR code to the GitHub repository", objectName: "qr" });
tb(s, REPO, { x: 7.4, y: 4.95, w: 5.3, h: 0.5, fontSize: 16, bold: true, color: C.accent1, align: "right",
  hyperlink: { url: "https://" + REPO }, objectName: "repo" });
tb(s, "Team MicroSapiens · Microscopy Hackathon 3 · Challenge 1.23", { x: 0.8, y: 6.5, w: 11.7, h: 0.4, fontSize: 14,
  color: C.accent3, objectName: "team" });
s.addNotes(NARR[7]);

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (process.env.APPLY_THEME) await require(process.env.APPLY_THEME).applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
