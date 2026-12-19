// Presentation deck for the video (8 slides, same order and content as docs/slides.md / docs/narration.md).
// Run from the repo root:  node scripts/deck/build_deck.js   -> docs/slides/deck.pptx
// Every number comes from results/ (see results/key_numbers.md); hero panels from scripts/deck/make_hero.py.
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..", "..");
const FIG = (f) => path.join(ROOT, "figures", f);
const OUT = path.join(ROOT, "docs", "slides", "deck.pptx");

const THEME = {
  name: "Thermal drift",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "141B2D", lt1: "FFFFFF", dk2: "4A5568", lt2: "F2F4F7",
    accent1: "E8711A", accent2: "F5B700", accent3: "3D7EA6", accent4: "A0A7B4",
    accent5: "C8553D", accent6: "2A9D8F", hlink: "E8711A", folHlink: "C8553D",
  },
};
const K = THEME.colors;
const NAVY = K.dk1, SLATE = K.dk2, TINT = K.lt2, ORANGE = K.accent1, AMBER = K.accent2,
  GREY = K.accent4, RED = K.accent5, SOFT = "C9D1DE", FRAME = "1F2940";
const REPO = "github.com/Jesus-OP/afm-thermal-drift-twin";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "When Heat Bends the Image";
pres.author = "Team MicroSapiens";

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "DARK",
  background: { color: NAVY },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.3, w: 6.5, h: 1.9, fontFace: "Cambria",
      fontSize: 48, bold: true, color: "FFFFFF", valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CLOSING",
  background: { color: NAVY },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.3, w: 8.2, h: 2.4, fontFace: "Cambria",
      fontSize: 34, bold: true, color: "FFFFFF", valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.62, w: 12.1, h: 0.75, fontFace: "Cambria",
      fontSize: 34, bold: true, color: NAVY, valign: "top", align: "left", margin: 0 }, text: "" } },
    { text: { text: "When Heat Bends the Image  ·  Team MicroSapiens", options: { x: 0.6, y: 7.0, w: 8, h: 0.3,
      fontSize: 10, color: GREY, margin: 0 } } },
  ],
  slideNumber: { x: 12.25, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: GREY, align: "right" },
});

// ---------------------------------------------------------------- helpers
const shadow = () => ({ type: "outer", color: "000000", opacity: 0.12, blur: 8, offset: 2, angle: 90 });
function kicker(s, text, dark = false) {
  s.addText(text, { x: 0.6, y: dark ? 0.85 : 0.3, w: 9, h: 0.3, fontSize: 13, bold: true, color: ORANGE,
    charSpacing: 3, margin: 0, isTextBox: true, objectName: "kicker" });
}
function card(s, x, y, w, h, fill = TINT, name = "card") {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill },
    line: { color: fill }, shadow: shadow(), objectName: name });
}
function badge(s, x, y, label, color = ORANGE) {
  s.addShape(pres.shapes.OVAL, { x, y, w: 0.5, h: 0.5, fill: { color }, line: { color }, objectName: "badge" });
  s.addText(label, { x, y, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: "FFFFFF", align: "center",
    valign: "middle", margin: 0, isTextBox: true });
}
function stat(s, x, y, w, big, label, bigSize = 40, color = ORANGE) {
  s.addText(big, { x, y, w, h: 0.75, fontFace: "Cambria", fontSize: bigSize, bold: true, color, margin: 0,
    valign: "bottom", isTextBox: true, objectName: "stat" });
  s.addText(label, { x, y: y + 0.8, w, h: 0.62, fontSize: 14, color: SLATE, margin: 0, valign: "top",
    isTextBox: true });
}
function framedImage(s, file, x, y, w, h, pad = 0.08, fill = "FFFFFF") {
  card(s, x - pad, y - pad, w + 2 * pad, h + 2 * pad, fill, "frame");
  s.addImage({ path: FIG(file), x, y, w, h, objectName: path.basename(file) });
}
const chartStyle = (colors) => ({
  barDir: "bar", chartColors: colors, catAxisOrientation: "maxMin",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 14, dataLabelColor: NAVY,
  dataLabelFontFace: "+mn-lt", dataLabelFontBold: true,
  catAxisLabelFontSize: 14, catAxisLabelColor: NAVY, catAxisLabelFontFace: "+mn-lt", catAxisLineShow: false,
  valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" },
  showLegend: false, barGapWidthPct: 45,
});

// ---------------------------------------------------------------- 1. title
let s = pres.addSlide({ masterName: "DARK" });
kicker(s, "MICROSCOPY HACKATHON 3  ·  CHALLENGE 2.10", true);
s.addText("When Heat Bends the Image", { placeholder: "title" });
s.addText("A calibrated digital twin of thermal drift in atomic force microscopy",
  { x: 0.6, y: 3.3, w: 6.3, h: 0.9, fontSize: 21, color: SOFT, margin: 0, valign: "top", isTextBox: true });
s.addText("Team MicroSapiens", { x: 0.6, y: 4.5, w: 6, h: 0.4, fontSize: 17, bold: true, color: AMBER,
  margin: 0, isTextBox: true });
s.addText([
  { text: "Jorge Reig Calatayud · Miguel Baeza Sánchez · Luis Álvarez Mira", options: { breakLine: true } },
  { text: "José Francisco Cánovas Cerezo · Carmen Vidal Amorós · Jesús Ortiz Perona" }],
  { x: 0.6, y: 4.95, w: 6.3, h: 0.85, fontSize: 13, color: SOFT, margin: 0, valign: "top", isTextBox: true });
s.addText(REPO, { x: 0.6, y: 6.45, w: 6.3, h: 0.35, fontSize: 14, color: ORANGE, margin: 0, isTextBox: true });
const HS = 2.6;
[["hero_scanned.png", "as scanned, 10 K/min ramp", 7.45], ["hero_twin.png", "corrected by the twin", 10.25]]
  .forEach(([f, lab, x]) => {
    card(s, x - 0.08, 1.62, HS + 0.16, HS + 0.16, FRAME, "frame");
    s.addImage({ path: FIG("deck/" + f), x, y: 1.7, w: HS, h: HS, objectName: f });
    s.addText(lab, { x, y: 4.45, w: HS, h: 0.4, fontSize: 14, color: "FFFFFF", align: "center", margin: 0,
      isTextBox: true });
  });
s.addText("Simulated 1 µm AFM frame, held-out programme D", { x: 7.45, y: 4.9, w: 5.4, h: 0.3, fontSize: 11,
  color: GREY, align: "center", margin: 0, isTextBox: true });

// ---------------------------------------------------------------- 2. problem
s = pres.addSlide({ masterName: "CONTENT" });
kicker(s, "01  ·  THE PROBLEM");
s.addText("Every part of the microscope warms at its own pace", { placeholder: "title" });
[["1", "Heat spreads unevenly", "Stage, holder, scanner, frame and head warm at different rates: drift goes on after the plateau."],
 ["2", "Every pixel has its own time", "One 256-line frame takes 128 s, so the drift bends features within a single scan."],
 ["3", "No data provided", "We built a synthetic instrument: PI heater, 5-node thermal network, 4 noisy holder sensors."]]
  .forEach(([n, head, body], i) => {
    const x = 0.6 + i * 4.15;
    card(s, x, 1.6, 3.85, 1.85);
    badge(s, x + 0.25, 1.82, n);
    s.addText(head, { x: x + 0.9, y: 1.82, w: 2.8, h: 0.5, fontSize: 17, bold: true, color: NAVY, margin: 0,
      valign: "middle", isTextBox: true });
    s.addText(body, { x: x + 0.25, y: 2.45, w: 3.4, h: 0.9, fontSize: 14, color: SLATE, margin: 0, valign: "top",
      isTextBox: true });
  });
s.addImage({ path: FIG("fig02_drift_components_A.png"), x: 1.35, y: 3.75, w: 10.6, h: 3.09,
  objectName: "fig02" });

// ---------------------------------------------------------------- 3. method
s = pres.addSlide({ masterName: "CONTENT" });
kicker(s, "02  ·  METHOD");
s.addText("A small physical twin, calibrated on one programme", { placeholder: "title" });
const steps = ["Heating programme", "Holder sensor reading", "3 thermal modes + creep", "X / Y / Z drift per pixel",
  "Corrected image"];
steps.forEach((t, i) => {
  const x = 0.6 + i * 2.5, twin = i === 2;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.6, w: 2.05, h: 0.95, rectRadius: 0.1,
    fill: { color: twin ? ORANGE : TINT }, line: { color: twin ? ORANGE : TINT }, objectName: "step" });
  s.addText(t, { x: x + 0.1, y: 1.6, w: 1.85, h: 0.95, fontSize: 15, bold: true, align: "center", valign: "middle",
    color: twin ? "FFFFFF" : NAVY, margin: 0, isTextBox: true });
  if (i < steps.length - 1)
    s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.12, y: 1.92, w: 0.32, h: 0.32, fill: { color: GREY },
      line: { color: GREY }, objectName: "arrow" });
});
card(s, 0.6, 2.95, 7.3, 3.75);
s.addText("d(t) = Σₘ Aₘ · LowPass_τₘ[u](t) + v·t + c", { x: 0.9, y: 3.15, w: 6.8, h: 0.7, fontFace: "Cambria",
  fontSize: 24, color: NAVY, margin: 0, valign: "middle", isTextBox: true });
s.addText([
  { text: "Every parameter is physical: τ in s, A in nm/K, v in nm/min", options: { bullet: true, breakLine: true } },
  { text: "Calibrated on ONE heating programme with time-stamped particle tracking", options: { bullet: true, breakLine: true } },
  { text: "Variable-projection least squares, emcee posterior, block bootstrap over frames", options: { bullet: true } },
], { x: 0.9, y: 4.1, w: 6.8, h: 2.45, fontSize: 18, color: SLATE, paraSpaceAfter: 16, valign: "top", margin: 0,
  isTextBox: true });
stat(s, 8.4, 3.0, 4.3, "1173", "time-stamped particle observations");
stat(s, 8.4, 4.25, 4.3, "0.64 nm", "observation error (RMS)");
stat(s, 8.4, 5.5, 4.3, "11 s · 5 min · 2 h", "identified thermal time constants", 30);

// ---------------------------------------------------------------- 4. main result
s = pres.addSlide({ masterName: "CONTENT" });
kicker(s, "03  ·  MAIN RESULT VS BASELINE");
s.addText("Per-pixel correction beats the classical baseline", { placeholder: "title" });
const P4 = 2.75;
[["hero_ideal.png", "ideal (no drift)"], ["hero_scanned.png", "as scanned"],
 ["hero_classical.png", "classical: cross-correlation"], ["hero_twin.png", "twin correction"]]
  .forEach(([f, lab], i) => {
    const x = 0.68 + i * 3.12;
    card(s, x - 0.07, 1.55, P4 + 0.14, P4 + 0.14, i === 3 ? ORANGE : TINT, "frame");
    s.addImage({ path: FIG("deck/" + f), x, y: 1.62, w: P4, h: P4, objectName: f });
    s.addText(lab, { x: x - 0.1, y: 4.47, w: P4 + 0.2, h: 0.35, fontSize: 14, bold: i === 3,
      color: i === 3 ? ORANGE : SLATE, align: "center", margin: 0, isTextBox: true });
  });
stat(s, 0.68, 5.0, 3.9, "48 → 16 → 2.0 nm", "in-frame distortion: none → classical → twin", 30);
stat(s, 4.95, 5.0, 3.6, "51 → 3.0 nm", "absolute position: classical → twin + markers", 30);
stat(s, 8.85, 5.0, 3.9, "14.8 → 4.4 nm", "image error of this frame: classical → twin", 30);

// ---------------------------------------------------------------- 5. validation + forecast
s = pres.addSlide({ masterName: "CONTENT" });
kicker(s, "04  ·  HELD-OUT VALIDATION");
s.addText("It works on programmes it never saw", { placeholder: "title" });
framedImage(s, "fig08_validation_heldout.png", 0.75, 1.6, 6.35, 4.9);
stat(s, 7.8, 1.6, 4.9, "2–6 nm", "error on drifts of 300–1500 nm, unseen programmes", 44);
stat(s, 7.8, 3.3, 4.9, "73–99%", "coverage of the 90% block-bootstrap bands", 44);
stat(s, 7.8, 5.0, 4.9, "12 nm vs 195", "forecast error 20 min ahead (nm): twin vs persistence", 44);

// ---------------------------------------------------------------- 6. applications
// Chart values are x100 / x10 with a literal "." in the label format, so labels read 3.15 / 15.1 under any locale.
s = pres.addSlide({ masterName: "CONTENT" });
kicker(s, "05  ·  USING THE TWIN");
s.addText("Deciding when to scan, and how to heat", { placeholder: "title" });
card(s, 0.6, 1.55, 5.95, 4.55);
card(s, 6.78, 1.55, 5.95, 4.55);
s.addText("When to scan?", { x: 0.9, y: 1.75, w: 5.4, h: 0.45, fontSize: 20, bold: true, color: NAVY, margin: 0,
  isTextBox: true });
s.addText("score on 6 paired held-out episodes (higher is better)", { x: 0.9, y: 2.2, w: 5.4, h: 0.35,
  fontSize: 14, color: SLATE, margin: 0, isTextBox: true });
s.addChart(pres.charts.BAR, [{ name: "score", labels: ["Oracle (true drift)", "Claude agent", "Best rule (twin MPC)", "Fixed wait"],
  values: [315, 270, 248, 133] }], { x: 0.8, y: 2.6, w: 5.55, h: 3.3, ...chartStyle([NAVY, ORANGE, GREY, GREY]),
  dataLabelFormatCode: '0"."00', valAxisMinVal: 0, valAxisMaxVal: 380 });
s.addText("How to heat?", { x: 7.08, y: 1.75, w: 5.4, h: 0.45, fontSize: 20, bold: true, color: NAVY, margin: 0,
  isTextBox: true });
s.addText("minutes until the drift is quiet (checked on the ground truth)", { x: 7.08, y: 2.2, w: 5.4, h: 0.35,
  fontSize: 14, color: SLATE, margin: 0, isTextBox: true });
s.addChart(pres.charts.BAR, [{ name: "minutes", labels: ["Usual 4 K/min ramp", "Best plain ramp", "Twin-designed overshoot"],
  values: [151, 93, 72] }], { x: 6.98, y: 2.6, w: 5.55, h: 3.3, ...chartStyle([GREY, GREY, ORANGE]),
  dataLabelFormatCode: '0"."0', valAxisMinVal: 0, valAxisMaxVal: 180 });
s.addText([
  { text: "Live scanner steering on D: ", options: { color: SLATE } },
  { text: "region offset from up to 500 nm to at most 13 nm", options: { color: NAVY, bold: true } },
], { x: 0.6, y: 6.3, w: 12.1, h: 0.4, fontSize: 16, margin: 0, isTextBox: true });

// ---------------------------------------------------------------- 7. limitations
s = pres.addSlide({ masterName: "CONTENT" });
kicker(s, "06  ·  LIMITATIONS");
s.addText("Where it fails, reported honestly", { placeholder: "title" });
[["Synthetic only", "Instrument parameters are assumed, not measured on a real AFM."],
 ["Overconfident Bayes", "Parametric 90% bands cover only about 10%. A block bootstrap fixes it."],
 ["Kalman made it worse", "Fed with registered offsets, absolute error on D grew from 3.9 to 49 nm."],
 ["Linear twin", "Clamp backlash of about 12 nm stays in the residuals."],
 ["Too fast to image", "On programme D no strategy, not even the oracle, gets a sharp frame."],
 ["A bug we found", "Our first input forecast was biased; Claude's transcripts exposed it. Fixed."]]
  .forEach(([head, body], i) => {
    const x = 0.6 + (i % 3) * 4.15, y = 1.75 + Math.floor(i / 3) * 2.45;
    card(s, x, y, 3.85, 2.1);
    badge(s, x + 0.25, y + 0.25, "!", RED);
    s.addText(head, { x: x + 0.9, y: y + 0.25, w: 2.8, h: 0.5, fontSize: 17, bold: true, color: NAVY, margin: 0,
      valign: "middle", isTextBox: true });
    s.addText(body, { x: x + 0.25, y: y + 0.95, w: 3.4, h: 1.2, fontSize: 15, color: SLATE, margin: 0, valign: "top",
      isTextBox: true });
  });

// ---------------------------------------------------------------- 8. take-home
s = pres.addSlide({ masterName: "CLOSING" });
kicker(s, "TAKE-HOME", true);
s.addText("A small physical twin, calibrated once, corrects, forecasts and plans on programmes it never saw",
  { placeholder: "title" });
s.addText([
  { text: "Observations limit accuracy, not the model: 2–4 nm with oracle observations", options: { bullet: true, breakLine: true } },
  { text: "Bit-for-bit reproducible with one command: python scripts/run_all.py", options: { bullet: true, breakLine: true } },
  { text: "Developed with an AI coding assistant (Claude Code), directed and reviewed by the team", options: { bullet: true } },
], { x: 0.6, y: 4.0, w: 7.9, h: 2.2, fontSize: 17, color: SOFT, paraSpaceAfter: 12, valign: "top", margin: 0,
  isTextBox: true });
card(s, 9.45, 1.55, 3.3, 3.3, "FFFFFF", "qr-card");
s.addImage({ path: FIG("qr_repo.png"), x: 9.65, y: 1.75, w: 2.9, h: 2.9, objectName: "qr" });
s.addText("Code, results and docs", { x: 9.2, y: 5.05, w: 3.8, h: 0.35, fontSize: 15, color: "FFFFFF",
  align: "center", margin: 0, isTextBox: true });
s.addText(REPO, { x: 8.9, y: 5.4, w: 4.4, h: 0.35, fontSize: 13, color: ORANGE, align: "center", margin: 0,
  isTextBox: true });

// ---------------------------------------------------------------- write + theme
(async () => {
  await pres.writeFile({ fileName: OUT });
  if (process.env.PPTX_APPLY_THEME) {   // optional: writes THEME colours into the deck's theme part
    const { applyTheme } = require(process.env.PPTX_APPLY_THEME);
    await applyTheme(OUT, THEME);
  }
  console.log("wrote", OUT);
})();
