// Video deck for the 2-minute submission video (one slide per block of docs/VIDEO_SCRIPT.md v4).
// Narration is in the speaker notes. Numbers come from README / results (no new analysis here).
//
// Usage (pptxgenjs installed outside the repo):
//   $env:NODE_PATH = "<dir>\node_modules"; node docs/slides/build_deck.js
//   optional: $env:APPLY_THEME = "<pptx skill>\scripts\apply_theme.js" to write the theme colours
// Output: docs/slides/video_deck.pptx
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..", "..");
const FIG = (f) => path.join(ROOT, "figures", f);
const OUT = path.join(__dirname, "video_deck.pptx");

const THEME = {
  name: "Know when to stop",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1C2024", lt1: "FFFFFF", dk2: "3A434B", lt2: "EEF1F3",
    accent1: "D9480F", // carbide / Claude
    accent2: "1F7A5C", // high_gate
    accent3: "8A949C", // controls
    accent4: "5B7083", accent5: "C9A227", accent6: "6B4C9A",
    hlink: "D9480F", folHlink: "8A949C",
  },
};
const HEX = THEME.colors;


// ---------- speaker notes from narration.json (same source as docs/VIDEO_SCRIPT.md)
const NARR = JSON.parse(require("fs").readFileSync(path.join(__dirname, "narration.json"), "utf8"));
const mmss = (t) => `${Math.floor(t / 60)}:${String(Math.round(t % 60)).padStart(2, "0")}`;
const NOTE = (() => {
  let t = 0;
  const out = NARR.slides.map((sl, i) => {
    const w = sl.text.split(/\s+/);
    const t1 = t + (w.length / NARR.wpm) * 60 + NARR.pause_s;
    const cue = i < NARR.slides.length - 1 ? `NEXT SLIDE AFTER: "…${w.slice(-4).join(" ")}"` : "END: stop recording.";
    const n = `${mmss(t)}–${mmss(t1)}\n\n${sl.text}\n\n${cue}`;
    t = t1;
    return n;
  });
  return (i) => out[i];
})();

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.title = "Know when to stop · MicroSapiens";
pres.author = "Team MicroSapiens";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ---------- layouts
pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.5, w: 11.7, h: 2.4, fontSize: 44, bold: true, align: "left",
      color: C.background1, valign: "bottom", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.1, w: 11.7, h: 1.2, fontSize: 22, align: "left",
      color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 36, bold: true, align: "left",
      color: C.text1, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "MicroSapiens · Challenge 3.19 · Know when to stop", options: { x: 0.6, y: 7.0, w: 8, h: 0.3,
      fontSize: 10, color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent3, align: "right" },
});

const card = (slide, x, y, w, h, name, fill = C.background2) =>
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill },
    line: { color: fill }, objectName: name });
const tb = (slide, text, opts) => slide.addText(text, { isTextBox: true, margin: 0, ...opts });
const chartBase = (title) => ({
  showTitle: true, title, titleFontFace: "+mn-lt", titleFontSize: 14, titleColor: HEX.dk2,
  // values are passed x100 and shown with a literal "." so PowerPoint's locale cannot turn them into "+0,44"
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: '+0"."00;-0"."00;0"."00', dataLabelFontSize: 12,
  dataLabelFontFace: "+mn-lt", dataLabelColor: HEX.dk1,
  catAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 12, catAxisLabelColor: HEX.dk2,
  valAxisLabelFontFace: "+mn-lt", valAxisLabelFontSize: 10, valAxisLabelColor: HEX.accent3,
  valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" },
  showLegend: false,
});

// ---------- 1 · title
pres.addSection({ title: "Headline" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Headline" });
s.addText("Claude ran the microscope and lost to “always buy the good scan”", { placeholder: "title" });
s.addText("A simple abstention gate beat both, mostly on near-noise images. Suggestive, not conclusive.", { placeholder: "body" });
tb(s, [{ text: "Team MicroSapiens", options: { bold: true, color: HEX.lt1, breakLine: true } },
  { text: "Jorge Reig Calatayud · Miguel Baeza Sánchez · José Francisco Cánovas Cerezo · Luis Álvarez Mira · Carmen Vidal Amorós · Jesús Ortiz Perona" }],
  { x: 0.8, y: 5.55, w: 11.9, h: 0.75, fontSize: 13, color: C.accent3, objectName: "team" });
tb(s, "Microscopy Hackathon 3 · Challenge 3.19 “Know when to stop”", { x: 0.8, y: 6.45, w: 11.7, h: 0.4, fontSize: 14,
  color: C.accent1, objectName: "event" });
s.addNotes(NOTE(0));

// ---------- 2 · two-round table
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Headline" });
s.addText("Two pre-registered rounds, one table", { placeholder: "title" });
const H = { bold: true, color: HEX.lt1, fill: { color: HEX.dk2 } };
const hl = (t, col) => ({ text: t, options: { bold: true, color: col } });
const rows = [
  [{ text: "policy (utility, higher is better)", options: H }, { text: "round 1", options: { ...H, align: "right" } }, { text: "round 2", options: { ...H, align: "right" } }],
  ["always the cheap scan (bse_low)", "−0.20", "−0.26"],
  [hl("always the good scan (bse_high) · trivial control", HEX.dk1), hl("+0.44", HEX.dk1), hl("+0.32", HEX.dk1)],
  ["best pre-registered rule without an LLM", "+0.34", "+0.22"],
  [hl("Claude as operator (agent)", HEX.accent1), hl("+0.42 Opus · +0.41 Sonnet", HEX.accent1), hl("+0.14 Sonnet", HEX.accent1)],
  [hl("Claude-written stopping rules", HEX.accent1), "–", hl("+0.24", HEX.accent1)],
  [hl("high_gate@2/3: good scan + abstain if P(ok) < 2/3", HEX.accent2), hl("+0.49 post hoc", HEX.accent2), hl("+0.40 fixed in advance", HEX.accent2)],
  ["oracle best view (not feasible)", "+0.80", "+0.73"],
].map((r, i) => i === 0 ? r : r.map((c, j) => (typeof c === "string" ? { text: c, options: { align: j ? "right" : "left" } } :
  { ...c, options: { ...c.options, align: j ? "right" : "left" } })));
s.addTable(rows, { x: 0.6, y: 1.5, w: 12.1, colW: [6.1, 3.0, 3.0], fontFace: "+mn-lt", fontSize: 16, color: HEX.dk1,
  rowH: 0.55, border: { type: "solid", pt: 0.75, color: "DDE2E6" }, valign: "middle", objectName: "two-round table" });
tb(s, "Utility at λ = 0.1, macro over 3 specimens. Both rounds use the same 12 regions under other microscopes and voltages.",
  { x: 0.6, y: 6.15, w: 12.1, h: 0.4, fontSize: 12, italic: true, color: C.accent3, objectName: "caption" });
s.addNotes(NOTE(1));

// ---------- 3 · task
pres.addSection({ title: "Task" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Task" });
s.addText("The task: measure, then decide when to stop", { placeholder: "title" });
s.addImage({ path: FIG("views_zoom.png"), x: 0.6, y: 1.45, w: 6.35, h: 5.37, altText: "The same HCCI region in four SEM views, zoomed", objectName: "views" });
const stats = [["+1", "accepted within 5 pp", C.accent2], ["−2", "wrong stop", C.accent1], ["0", "abstain", C.text2], ["−λ·cost", "every scan you buy", C.text2]];
stats.forEach(([big, lab, col], i) => {
  const x = 7.35 + (i % 2) * 2.75, y = 1.55 + Math.floor(i / 2) * 1.75;
  card(s, x, y, 2.55, 1.55, `utility ${lab}`);
  tb(s, big, { x: x + 0.2, y: y + 0.15, w: 2.15, h: 0.8, fontSize: big.length > 3 ? 30 : 40, bold: true, color: col, fontFace: THEME.headFontFace });
  tb(s, lab, { x: x + 0.2, y: y + 0.95, w: 2.15, h: 0.45, fontSize: 14, color: C.text2 });
});
tb(s, [
  { text: "Start with the cheap noisy scan (bse_low)", options: { bullet: true, breakLine: true } },
  { text: "Buy better views, or accept a fraction, or abstain", options: { bullet: true, breakLine: true } },
  { text: "Folds by specimen; everything frozen before test", options: { bullet: true } },
], { x: 7.35, y: 5.15, w: 5.3, h: 1.5, fontSize: 16, color: C.text1, paraSpaceAfter: 6, objectName: "rules" });
s.addNotes(NOTE(2));

// ---------- 4 · why hard
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Task" });
s.addText("Why the decision is hard", { placeholder: "title" });
[["14.3 → 2.4 pp", "segmentation error: best starter baseline → our U-Net ensemble", C.accent2],
 ["43 %", "wrong stops with the cheap scan on other microscopes", C.accent1]].forEach(([big, lab, col], i) => {
  const y = 1.6 + i * 2.45;
  card(s, 0.6, y, 4.3, 2.15, `stat ${i}`);
  tb(s, big, { x: 0.85, y: y + 0.2, w: 3.9, h: 1.0, fontSize: 40, bold: true, color: col, fontFace: THEME.headFontFace });
  tb(s, lab, { x: 0.85, y: y + 1.2, w: 3.85, h: 0.8, fontSize: 14, color: C.text2 });
});
s.addImage({ path: FIG("error_confident.png"), x: 5.3, y: 1.75, w: 7.4, h: 3.26, altText: "Confident failure: the network predicts 0 % carbide with almost no ensemble spread; the reference is 20.9 %", objectName: "confident failure" });
tb(s, [{ text: "Confidence lies: ", options: { bold: true, color: HEX.accent1 } },
  { text: "the network says 0.0 % carbide with 0.02 pp spread; the truth is 20.9 %. All five ensemble members share the blind spot." }],
  { x: 5.3, y: 5.3, w: 7.4, h: 0.9, fontSize: 16, color: C.text1, objectName: "caption" });
s.addNotes(NOTE(3));

// ---------- 5 · round 1
pres.addSection({ title: "Rounds" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Rounds" });
s.addText("Round 1 · Claude runs the microscope", { placeholder: "title" });
card(s, 0.6, 1.5, 5.6, 5.2, "trace card");
tb(s, "One real decision trace (first episode, fixed rule)", { x: 0.85, y: 1.65, w: 5.1, h: 0.4, fontSize: 14, bold: true, color: C.text2 });
tb(s, [
  { text: "bse_low   → 0.708   P(ok) 0.31", options: { breakLine: true } },
  { text: "buy se_low  → 0.598   P(ok) 0.86", options: { breakLine: true } },
  { text: "buy se_high → 0.623   P(ok) 0.91", options: { breakLine: true } },
  { text: "ACCEPT 0.62 · truth 0.654 · error 3.4 pp", options: { bold: true, color: HEX.accent2 } },
], { x: 0.85, y: 2.15, w: 5.1, h: 1.9, fontSize: 15, fontFace: "Courier New", color: C.text1, paraSpaceAfter: 6, objectName: "trace" });
tb(s, "“bse_low counted the dark groove rims around the matrix islands as carbide. se_high has the best cross-fit accuracy here … The SE masks follow the smooth carbide region and leave out the rims.”",
  { x: 0.85, y: 4.0, w: 5.1, h: 2.2, fontSize: 14, italic: true, color: C.text2, objectName: "rationale" });
s.addChart(pres.charts.BAR, [{ name: "round 1", labels: ["always good scan", "Claude agent (Opus)", "Claude, no vision", "Claude agent (Sonnet)", "pre-registered bar", "high_gate (post hoc)"],
  values: [44, 42, 44, 41, 34, 49] }], {
  x: 6.6, y: 1.5, w: 6.1, h: 5.2, barDir: "bar", catAxisOrientation: "maxMin", valAxisMinVal: 0, valAxisMaxVal: 60,
  chartColors: [HEX.accent3, HEX.accent1, HEX.accent1, HEX.accent1, "C3CAD0", HEX.accent2], barGapWidthPct: 60,
  ...chartBase("Round 1 utility (48 shifted episodes, mean of 3 runs)"), objectName: "round 1 chart" });
s.addNotes(NOTE(4));

// ---------- 6 · round 2
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Rounds" });
s.addText("Round 2 · Claude writes the stopping rule", { placeholder: "title" });
card(s, 0.6, 1.5, 5.6, 5.2, "policy card");
tb(s, "A Claude-written policy (held-out: as-cast)", { x: 0.85, y: 1.65, w: 5.1, h: 0.4, fontSize: 14, bold: true, color: C.text2 });
tb(s, [
  { text: "R1 buy se_low; accept if std < 0.01", options: { breakLine: true } },
  { text: "R2 accept se_low if it agrees with bse_low", options: { breakLine: true } },
  { text: "R3 buy se_high; accept if std < 0.02", options: { breakLine: true } },
  { text: "R4 otherwise abstain" },
], { x: 0.85, y: 2.15, w: 5.1, h: 2.0, fontSize: 14, fontFace: "Courier New", color: C.text1, paraSpaceAfter: 6, objectName: "policy" });
tb(s, [{ text: "Exploratory: ", options: { bold: true, color: HEX.accent1 } },
  { text: "learned on two heat-treated specimens that SE scans are reliable. On the as-cast specimen that is false: −0.16 against +0.32 for the trivial control." }],
  { x: 0.85, y: 4.2, w: 5.1, h: 2.0, fontSize: 14, color: C.text2, objectName: "exploratory note" });
s.addChart(pres.charts.BAR, [{ name: "round 2", labels: ["always good scan", "Claude rules, with literature", "Claude rules, no literature", "Claude agent (frozen)", "high_gate (fixed in advance)"],
  values: [32, 24, 24, 14, 40] }], {
  x: 6.6, y: 1.5, w: 6.1, h: 5.2, barDir: "bar", catAxisOrientation: "maxMin", valAxisMinVal: 0, valAxisMaxVal: 60,
  chartColors: [HEX.accent3, HEX.accent1, HEX.accent1, HEX.accent1, HEX.accent2], barGapWidthPct: 60,
  ...chartBase("Round 2 utility (48 other episodes, same regions)"), objectName: "round 2 chart" });
s.addNotes(NOTE(5));

// ---------- 7 · robustness
pres.addSection({ title: "Close" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Close" });
s.addText("Careful: the gain is mostly one microscope", { placeholder: "title" });
card(s, 0.6, 1.5, 4.3, 2.3, "gap card");
tb(s, "+0.08", { x: 0.85, y: 1.6, w: 3.9, h: 1.0, fontSize: 44, bold: true, color: C.accent2, fontFace: THEME.headFontFace });
tb(s, "round-2 gain of high_gate over the trivial control; 95 % CI [−0.19, +0.38]", { x: 0.85, y: 2.65, w: 3.9, h: 1.0, fontSize: 14, color: C.text2 });
tb(s, [
  { text: "Without the VEGA3: −0.01", options: { bullet: true, breakLine: true } },
  { text: "Wrong stop costing −1 instead of −2: the gate loses (−0.06)", options: { bullet: true, breakLine: true } },
  { text: "Same 12 regions and 3 specimens in both rounds", options: { bullet: true, breakLine: true } },
  { text: "Post hoc check, from saved results", options: { italic: true, color: HEX.accent3 } },
], { x: 0.6, y: 4.1, w: 4.3, h: 2.6, fontSize: 16, color: C.text1, paraSpaceAfter: 8, objectName: "caveats" });
s.addChart(pres.charts.BAR, [
  { name: "always good scan", labels: ["Helios PFIB", "Helios NanoLab", "VEGA3", "Zeiss Gemini"], values: [71, 68, -63, 31] },
  { name: "high_gate@2/3", labels: ["Helios PFIB", "Helios NanoLab", "VEGA3", "Zeiss Gemini"], values: [75, 65, 1, 35] },
], { x: 5.3, y: 1.5, w: 7.4, h: 5.2, barDir: "col", barGrouping: "clustered", valAxisMinVal: -80, valAxisMaxVal: 100,
  chartColors: [HEX.accent3, HEX.accent2], barGapWidthPct: 70, ...chartBase("Utility per microscope (all 496 shifted episodes)"),
  showLegend: true, legendPos: "b", legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: HEX.dk2, objectName: "per-microscope chart" });
s.addNotes(NOTE(6));

// ---------- 8 · close
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Close" });
s.addText("Suggestive, not conclusive", { placeholder: "title" });
s.addText("Pre-registered tests, post hoc parts labelled, negative results included, every number reproducible.", { placeholder: "body" });
tb(s, "github.com/Jesus-OP/know-when-to-stop-sem", { x: 0.8, y: 5.9, w: 11.7, h: 0.6, fontSize: 24, bold: true, color: C.accent1,
  hyperlink: { url: "https://github.com/Jesus-OP/know-when-to-stop-sem" }, objectName: "repo" });
tb(s, "Team MicroSapiens · Microscopy Hackathon 3", { x: 0.8, y: 6.5, w: 11.7, h: 0.4, fontSize: 14, color: C.accent3, objectName: "team" });
s.addNotes(NOTE(7));

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (process.env.APPLY_THEME) await require(process.env.APPLY_THEME).applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
