// Video deck (8 slides, 16:9) for the submission video. One slide per section of docs/narration.md;
// the narration goes into the speaker notes. Numbers come from outputs/RESULTS.md and docs/summary.md
// (no new analysis here).
//
// Usage (pptxgenjs installed outside the repo):
//   $env:NODE_PATH = "D:\Proyectos\video-kit\node\node_modules"; node docs/slides/build_deck.js
//   optional: $env:APPLY_THEME = "<pptx skill>\scripts\apply_theme.js" writes the theme colours
// Output: docs/slides/deck.pptx
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..", "..");
const FIG = (f) => path.join(ROOT, "figures", f);
const OUT = path.join(__dirname, "deck.pptx");

const THEME = {
  name: "Can we trust the atoms",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "121A23", lt1: "FFFFFF", dk2: "3B4652", lt2: "EEF2F5",
    accent1: "1B998B", // trusted / ours (teal)
    accent2: "D1495B", // invented / erased / failure (red)
    accent3: "8A949C", // starter baselines (grey)
    accent4: "F2A541", // highlight on dark slides (amber)
    accent5: "5B7083", accent6: "6B4C9A",
    hlink: "1B998B", folHlink: "8A949C",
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
pres.title = "Can we trust the atoms? · MicroSapiens";
pres.author = "Team MicroSapiens";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---------- layouts
pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.0, w: 7.0, h: 2.6, fontSize: 44, bold: true,
      align: "left", color: C.background1, valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.8, w: 7.0, h: 1.1, fontSize: 22, align: "left",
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
    { text: { text: "MicroSapiens · Challenge 1.18 · Can we trust the atoms?", options: { x: 0.6, y: 7.0, w: 8, h: 0.3,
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
const chartBase = (title, fmt) => ({
  showTitle: true, title, titleFontFace: "+mn-lt", titleFontSize: 14, titleColor: HEX.dk2,
  // values are passed scaled and shown with a literal "." so a Spanish-locale PowerPoint cannot print "0,977"
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: fmt, dataLabelFontSize: 14,
  dataLabelFontFace: "+mn-lt", dataLabelColor: HEX.dk1,
  catAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 14, catAxisLabelColor: HEX.dk2,
  valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false,
});

// ---------- 1 · title
pres.addSection({ title: "Problem" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Problem" });
s.addText("Can we trust the atoms?", { placeholder: "title" });
s.addText("A raw-data trust layer for column measurements on enhanced STEM images", { placeholder: "body" });
tb(s, [{ text: "Team MicroSapiens", options: { bold: true, color: HEX.lt1, breakLine: true } },
  { text: "Jorge Reig Calatayud · Miguel Baeza Sánchez · Luis Álvarez Mira", options: { breakLine: true } },
  { text: "José Francisco Cánovas Cerezo · Carmen Vidal Amorós · Jesús Ortiz Perona" }],
  { x: 0.8, y: 5.2, w: 7.2, h: 1.0, fontSize: 14, color: C.accent3, paraSpaceAfter: 2, objectName: "team" });
tb(s, "Microscopy Hackathon 3 · Challenge 1.18", { x: 0.8, y: 6.45, w: 7.0, h: 0.4, fontSize: 14,
  color: C.accent4, objectName: "event" });
card(s, 7.95, 1.75, 4.8, 3.75, "hero frame", C.background1);
s.addImage({ path: FIG("fig_hero.png"), x: 8.1, y: 1.9, w: 4.5, h: 2.25,
  altText: "Raw experimental STEM image next to the same image after a misconfigured denoiser: weak columns disappear",
  objectName: "hero" });
tb(s, "The weak columns of this nanoparticle are gone after enhancement.", { x: 8.3, y: 4.35, w: 4.1, h: 0.95,
  fontSize: 14, italic: true, color: C.text2, align: "center", objectName: "hero caption" });
s.addNotes(NARR[0]);

// ---------- 2 · cleaner is not more correct
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem" });
s.addText("A cleaner image is not a more correct one", { placeholder: "title" });
const modes = [
  ["Shift", "columns move by a fraction of a pixel"],
  ["Merge", "two close columns become one"],
  ["Invent", "a column appears that is not in the data"],
  ["Erase", "a weak but real column disappears"],
];
modes.forEach(([name, lab], i) => {
  const x = 0.6 + i * 3.08, y = 1.55, w = 2.85;
  card(s, x, y, w, 2.95, `mode ${name}`);
  // mini lattice: three columns in a row, the middle one shows the failure mode
  const cy = y + 0.45, d = 0.42, gx = [x + 0.45, x + 1.21, x + 1.97];
  dot(s, gx[0], cy, d, { fill: { color: HEX.dk2 }, line: { color: HEX.dk2 } }, `${name} left`);
  dot(s, gx[2], cy, d, { fill: { color: HEX.dk2 }, line: { color: HEX.dk2 } }, `${name} right`);
  if (name === "Shift") {
    dot(s, gx[1], cy, d, { fill: { color: HEX.lt2 }, line: { color: HEX.accent3, dashType: "dash", width: 1.5 } }, "true position");
    dot(s, gx[1] + 0.22, cy + 0.2, d, { fill: { color: HEX.accent2 }, line: { color: HEX.accent2 } }, "shifted column");
  } else if (name === "Merge") {
    s.addShape(pres.shapes.OVAL, { x: gx[1] - 0.16, y: cy + 0.04, w: d + 0.32, h: d - 0.08, fill: { color: HEX.accent2 },
      line: { color: HEX.accent2 }, objectName: "merged column" });
  } else if (name === "Invent") {
    dot(s, gx[1], cy, d, { fill: { color: HEX.dk2 }, line: { color: HEX.dk2 } }, "real column");
    dot(s, gx[1] + 0.38, cy + 0.55, d, { fill: { color: HEX.lt2 }, line: { color: HEX.accent2, dashType: "dash", width: 2 } }, "invented column");
  } else {
    dot(s, gx[1], cy, d, { fill: { color: HEX.lt2 }, line: { color: HEX.accent2, dashType: "dash", width: 2 } }, "erased column");
  }
  tb(s, name, { x: x + 0.3, y: y + 1.5, w: w - 0.6, h: 0.5, fontSize: 24, bold: true, color: C.accent2,
    fontFace: THEME.headFontFace });
  tb(s, lab, { x: x + 0.3, y: y + 2.0, w: w - 0.5, h: 0.8, fontSize: 15, color: C.text2, valign: "top" });
});
card(s, 0.6, 4.85, 12.1, 1.75, "rule card", C.text1);
tb(s, [{ text: "Image-quality scores (PSNR, SSIM) cannot tell which measurements survived.", options: { breakLine: true } },
  { text: "Our rule: ", options: { bold: true, color: HEX.accent4 } },
  { text: "every reported column must be supported by the raw counts.", options: { bold: true, color: HEX.lt1 } }],
  { x: 1.0, y: 5.05, w: 11.3, h: 1.35, fontSize: 22, color: C.background2, paraSpaceAfter: 8, valign: "middle",
    objectName: "rule" });
s.addNotes(NARR[1]);

// ---------- 3 · method
pres.addSection({ title: "Method" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
s.addText("The trust layer: always go back to the raw data", { placeholder: "title" });
const steps = [
  ["Candidates", "from the enhanced image, our learned detector and a permissive finder on the raw image"],
  ["Joint fit on the raw image", "all columns together, with the real detector noise (Poisson–Gaussian weights)"],
  ["Evidence per column", [{ text: "Likelihood ratio: does the raw data need it?", options: { breakLine: true } },
    { text: "Cramér–Rao bound: how precisely is it located?" }]],
  ["Calibrated once", "on synthetic validation data → P(real column), invented / erased flags, position σ"],
];
steps.forEach(([head, lab], i) => {
  const x = 0.6 + i * 3.08, y = 1.6, w = 2.85;
  card(s, x, y, w, 3.35, `step ${i + 1}`);
  dot(s, x + 0.3, y + 0.3, 0.7, { fill: { color: HEX.accent1 }, line: { color: HEX.accent1 } }, `step ${i + 1} badge`);
  tb(s, String(i + 1), { x: x + 0.3, y: y + 0.3, w: 0.7, h: 0.7, fontSize: 24, bold: true, color: C.background1,
    align: "center", valign: "middle", fontFace: THEME.headFontFace });
  tb(s, head, { x: x + 0.3, y: y + 1.2, w: w - 0.5, h: 0.75, fontSize: 19, bold: true, color: C.text1, valign: "top" });
  tb(s, lab, { x: x + 0.3, y: y + 1.95, w: w - 0.5, h: 1.3, fontSize: 14, color: C.text2, valign: "top", paraSpaceAfter: 4 });
  if (i < 3) tb(s, "›", { x: x + w - 0.02, y: y + 1.35, w: 0.25, h: 0.6, fontSize: 30, color: C.accent3, align: "center" });
});
card(s, 0.6, 5.25, 7.3, 1.4, "model card", C.text1);
tb(s, [{ text: "I(x) = B + Σ" }, { text: "k", options: { subscript: true } }, { text: " A" },
  { text: "k", options: { subscript: true } }, { text: " · PSF(x − p" }, { text: "k", options: { subscript: true } },
  { text: ")" }], { x: 0.9, y: 5.35, w: 6.8, h: 0.7, fontSize: 24, color: C.background1,
  fontFace: "Cambria", italic: true, valign: "middle", objectName: "model" });
tb(s, "image model fitted to the raw counts", { x: 0.9, y: 6.0, w: 6.8, h: 0.45, fontSize: 14, color: C.accent3,
  objectName: "model caption" });
tb(s, [{ text: "Enhancer-agnostic: ", options: { bold: true, color: HEX.accent1 } },
  { text: "calibrated on classical denoisers, applied unchanged to unseen U-Nets. Frozen and hashed before any test data." }],
  { x: 8.2, y: 5.25, w: 4.5, h: 1.4, fontSize: 15, color: C.text2, valign: "middle", objectName: "agnostic" });
s.addNotes(NARR[2]);

// ---------- 4 · results
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Better detection and better positions", { placeholder: "title" });
const colHead = (t, x) => tb(s, t, { x, y: 1.45, w: 5.9, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
colHead("Synthetic test · 4848 unseen images", 0.6);
colHead("Experimental · 10 real images", 6.8);
const stat = (x, y, w, before, after, lab, name) => {
  card(s, x, y, w, 1.42, name);
  tb(s, [{ text: before, options: { color: HEX.accent3 } }, { text: "  →  ", options: { color: HEX.accent3 } },
    { text: after, options: { color: HEX.accent1 } }],
    { x: x + 0.3, y: y + 0.12, w: w - 0.5, h: 0.75, fontSize: 34, bold: true, fontFace: THEME.headFontFace, valign: "middle" });
  tb(s, lab, { x: x + 0.3, y: y + 0.88, w: w - 0.5, h: 0.4, fontSize: 14, color: C.text2 });
};
stat(0.6, 2.0, 5.9, "0.956", "0.996", "detection F1 · starter → ours", "syn F1");
stat(0.6, 3.6, 5.9, "0.46", "0.28 px", "mean position error (about 40 % lower)", "syn error");
stat(0.6, 5.2, 5.9, "126", "23", "failed images (F1 below 0.8)", "syn failures");
stat(6.8, 2.0, 5.9, "0.944", "0.963", "detection F1 · best starter → ours", "exp F1");
stat(6.8, 3.6, 5.9, "0.26", "0.19 px", "mean position error · best starter → ours", "exp error");
card(s, 6.8, 5.2, 5.9, 1.42, "honesty card", C.text1);
tb(s, [{ text: "Where the gain comes from: ", options: { bold: true, color: HEX.accent4 } },
  { text: "mostly our learned U-Net detector. The trust layer adds the calibrated evidence, σ and flags." }],
  { x: 7.1, y: 5.3, w: 5.35, h: 1.22, fontSize: 15, color: C.background2, valign: "middle", objectName: "gain source" });
s.addNotes(NARR[3]);

// ---------- 5 · erased atoms
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Erased atoms are caught on real data", { placeholder: "title" });
s.addImage({ path: FIG("fig_erasure_experimental.png"), x: 0.6, y: 1.5, w: 8.0, h: 3.11,
  altText: "Experimental image: reference columns, columns lost by a misspecified NLM denoiser, and the trust layer's erased flags",
  objectName: "erasure figure" });
tb(s, [{ text: "Stress test: ", options: { bold: true, color: HEX.accent2 } },
  { text: "a deliberately misconfigured denoiser (NLM, σ = 1) wipes out 102 columns on the 10 experimental images. Diamonds = columns the trust layer flags as “supported by the raw data, but missing”." }],
  { x: 0.6, y: 4.85, w: 8.0, h: 1.4, fontSize: 15, color: C.text2, valign: "top", objectName: "erasure caption" });
const side = (y, n, lab, col, name) => {
  card(s, 8.95, y, 3.75, 1.6, name);
  big(s, n, 9.2, y + 0.1, 3.3, col, 40, 0.8);
  tb(s, lab, { x: 9.2, y: y + 0.9, w: 3.35, h: 0.6, fontSize: 14, color: C.text2, valign: "top" });
};
side(1.5, "96 %", "of the erased columns are recovered by the flags", HEX.accent1, "recall");
side(3.3, "91 %", "of the flags point at real (reference) columns", HEX.accent1, "precision");
side(5.1, "39 %", "flag precision at very low dose: there, a hint only", HEX.accent2, "low dose");
s.addNotes(NARR[4]);

// ---------- 6 · invented columns + uncertainty
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
s.addText("Invented columns and calibrated uncertainty", { placeholder: "title" });
s.addChart(pres.charts.BAR, [{ name: "AUROC", labels: ["Synthetic test", "Experimental", "Very low dose", "Wei (other materials)"],
  values: [977, 721, 733, 729] }], {
  x: 0.6, y: 1.5, w: 7.4, h: 4.6, barDir: "col", valAxisMinVal: 500, valAxisMaxVal: 1000,
  chartColors: [HEX.accent1, HEX.accent3, HEX.accent3, HEX.accent3], barGapWidthPct: 55,
  ...chartBase("Invented-column detection (AUROC; axis starts at 0.5 = chance)", '"0."000'), objectName: "auroc chart" });
tb(s, "1 = perfect · 0.5 = coin flip · trust-fused method, frozen", { x: 0.6, y: 6.2, w: 7.4, h: 0.4, fontSize: 12,
  italic: true, color: C.accent3, objectName: "auroc caption" });
card(s, 8.4, 1.5, 4.3, 2.3, "hint card", C.text1);
tb(s, [{ text: "Off-domain, a flag is ", options: {} }, { text: "a hint, not a verdict", options: { bold: true, color: HEX.accent4 } }],
  { x: 8.7, y: 1.7, w: 3.75, h: 1.9, fontSize: 22, color: C.background1, fontFace: THEME.headFontFace, valign: "middle",
    objectName: "hint" });
card(s, 8.4, 4.0, 4.3, 2.6, "coverage card");
big(s, "94 %", 8.7, 4.15, 3.7, HEX.accent1, 44, 0.9);
tb(s, "of experimental position errors fall inside our predicted 95 % circles", { x: 8.7, y: 5.1, w: 3.75, h: 1.3,
  fontSize: 15, color: C.text2, valign: "top" });
s.addNotes(NARR[5]);

// ---------- 7 · failures
pres.addSection({ title: "Close" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Close" });
s.addText("Where it fails, and why", { placeholder: "title" });
s.addImage({ path: FIG("fig_overlay_one.png"), x: 0.6, y: 1.4, w: 12.1, h: 3.57,
  altText: "Raw, U-Net denoised, trust-fused detections versus reference, and the local chi-squared trust map for one experimental image",
  objectName: "overlay" });
const fail = (x, n, lab, col, name) => {
  card(s, x, 5.2, 5.9, 1.5, name);
  big(s, n, x + 0.3, 5.3, 1.9, col, 30, 1.3);
  tb(s, lab, { x: x + 2.3, y: 5.3, w: 3.4, h: 1.3, fontSize: 14, color: C.text2, valign: "middle" });
};
fail(0.6, "52 / 52", "experimental “false positives” are edge columns the references do not annotate", HEX.accent3, "edge FPs");
fail(6.8, "0.767", "Wei F1: scale estimate failed on dumbbell lattices. A post-hoc fix (0.802) hurts some simple crystals", HEX.accent2, "Wei");
s.addNotes(NARR[6]);

// ---------- 8 · take-home
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Close" });
s.addText("Don’t trust the prettier image", { placeholder: "title" });
s.addText([{ text: "Trust the evidence in the raw counts.", options: { color: HEX.accent4, bold: true } }], { placeholder: "body" });
tb(s, [
  { text: "Frozen and hash-checked before evaluation; tuned on validation data only", options: { bullet: true, breakLine: true } },
  { text: "One notebook reproduces every number", options: { bullet: true, breakLine: true } },
  { text: "Built with Claude Code (AI assistant), directed and reviewed by the team", options: { bullet: true } },
], { x: 0.8, y: 4.75, w: 7.4, h: 1.5, fontSize: 16, color: C.accent3, paraSpaceAfter: 6, objectName: "facts" });
card(s, 9.2, 1.4, 3.3, 3.3, "qr frame", C.background1);
s.addImage({ path: FIG("qr_repo.png"), x: 9.4, y: 1.6, w: 2.9, h: 2.9, altText: "QR code to the GitHub repository", objectName: "qr" });
tb(s, "github.com/Jesus-OP/can-we-trust-the-atoms", { x: 7.6, y: 4.95, w: 5.1, h: 0.5, fontSize: 16, bold: true,
  color: C.accent1, align: "right", hyperlink: { url: "https://github.com/Jesus-OP/can-we-trust-the-atoms" }, objectName: "repo" });
tb(s, "Team MicroSapiens · Microscopy Hackathon 3", { x: 0.8, y: 6.5, w: 11.7, h: 0.4, fontSize: 14, color: C.accent3,
  objectName: "team" });
s.addNotes(NARR[7]);

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (process.env.APPLY_THEME) await require(process.env.APPLY_THEME).applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
