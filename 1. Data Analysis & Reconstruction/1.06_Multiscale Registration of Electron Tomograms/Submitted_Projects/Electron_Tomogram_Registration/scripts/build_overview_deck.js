const fs = require("fs");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const md = require("react-icons/md");
const { applyTheme } = require("/Users/justin/.claude/skills/synced/44e801a4-c4f8-459c-8f90-2623734c8452_c8430d6e-df72-4cf4-8f7a-6d58c0b01faa/pptx/scripts/apply_theme.js");

const REPO = "/Users/justin/Desktop/MIC Hackathon/Multiscale Registration for Electron Tomograms/ML4MicroscopyHackathon3";
const FIG = REPO + "/docs/figures/";
const OUT = REPO + "/docs/overview.pptx";

const THEME = {
  name: "Tomogram Overview",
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
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

(async () => {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_16x9"; // 10 x 5.625
  pres.title = "Multiscale registration of electron tomograms: overview";
  pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
  const C = pres.SchemeColor;

  pres.defineSlideMaster({
    title: "Dark",
    background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.3, w: 5.2, h: 1.9, fontSize: 36, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
      { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.4, w: 5.0, h: 1.4, fontSize: 16, color: "D5DCE3", valign: "top", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "DarkList",
    background: { color: C.text2 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.5, w: 8.8, h: 0.8, fontSize: 32, bold: true, color: C.background1, valign: "top", align: "left", margin: 0 }, text: "" } },
    ],
  });
  pres.defineSlideMaster({
    title: "Content",
    background: { color: C.background1 },
    slideNumber: { x: 9.25, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: C.accent6 },
    objects: [
      { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.3, w: 9.0, h: 0.7, fontSize: 30, bold: true, color: C.text2, valign: "top", align: "left", margin: 0 }, text: "" } },
    ],
  });

  const caption = (s, text, y, opts = {}) =>
    s.addText(text, { x: 0.5, y, w: 9.0, h: 0.5, fontSize: 15, color: C.accent6, margin: 0, isTextBox: true, ...opts });

  // 1. title
  pres.addSection({ title: "Overview" });
  let s = pres.addSlide({ masterName: "Dark", sectionTitle: "Overview" });
  s.addText("Where does each zoomed-in image fit?", { placeholder: "title" });
  s.addText("Automatic registration of electron tomograms taken at different magnifications\nML4Microscopy Hackathon 3 · challenge 1.6", { placeholder: "body" });
  s.addImage({ path: FIG + "footprints.png", x: 6.1, y: 0.55, w: 3.5, h: 3.5, objectName: "Footprint map" });
  s.addText("Every box: one zoomed-in tomogram, placed automatically", { x: 6.1, y: 4.15, w: 3.5, h: 0.5, fontSize: 11, color: "B8C2CC", margin: 0, isTextBox: true });
  s.addNotes("One-line pitch: we built a pipeline that finds where each high-magnification tomogram sits inside a lower-magnification one, and says how much to trust each answer.");

  // 2. three zoom levels
  pres.addSection({ title: "The problem" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "The problem" });
  s.addText("Same cell, different zoom levels", { placeholder: "title" });
  s.addImage({ path: FIG + "zoom.png", x: 0.5, y: 1.3, w: 9.0, h: 9.0 * 740 / 2498, objectName: "Zoom levels" });
  caption(s, "A tomogram is a 3D image of a cell from an electron microscope. Zooming in shows more detail but a smaller area.", 4.35);
  s.addNotes("Left: medium magnification. Middle: the orange square enlarged. Right: the high-magnification tomogram of that square. Same curved membrane in both.");

  // 3. goal + data
  s = pres.addSlide({ masterName: "Content", sectionTitle: "The problem" });
  s.addText("The goal: find where each one fits", { placeholder: "title" });
  const cards = [
    ["1", "low zoom", "14 µm wide · the overview"],
    ["1", "medium zoom", "4.5 µm wide"],
    ["14", "high zoom", "0.6 µm wide each · find all of them"],
  ];
  cards.forEach(([n, a, b], i) => {
    const y = 1.3 + i * 1.25;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.5, y, w: 3.9, h: 1.05, fill: { color: C.background2 }, line: { type: "none" }, rectRadius: 0.1, objectName: "Card " + a });
    s.addText(n, { x: 0.7, y, w: 1.0, h: 1.05, fontSize: 40, bold: true, color: C.accent1, fontFace: THEME.headFontFace, valign: "middle", margin: 0, isTextBox: true });
    s.addText([{ text: a, options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } }, { text: b, options: { fontSize: 13, color: C.accent6 } }],
      { x: 1.7, y, w: 2.6, h: 1.05, valign: "middle", margin: 0, isTextBox: true });
  });
  s.addImage({ path: FIG + "three_levels.png", x: 4.75, y: 1.25, w: 4.75, h: 4.75 * 440 / 729, objectName: "Three levels" });

  // 4. how it works
  pres.addSection({ title: "How it works" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "How it works" });
  s.addText("How it works: five steps", { placeholder: "title" });
  const steps = [
    ["MdZoomIn", "Match the scale", "Shrink the zoomed-in image to the same pixel size"],
    ["MdGridOn", "Find the spot (2D)", "Flatten both to top-down pictures; score every position"],
    ["MdLayers", "Find the floor (3D)", "Slide the box up and down, then fine-tune tilt and size"],
    ["MdReplay", "Double-check", "Nudge it and re-fit: does it come back to the same place?"],
    ["MdMemory", "Second opinion (AI)", "A small neural network looks on its own: does it pick the same spot?"],
  ];
  for (let i = 0; i < steps.length; i++) {
    const [ic, h, t] = steps[i];
    const x = 0.4 + i * 1.86;
    const fill = i === 4 ? "7B3FBF" : HEX.accent1;
    s.addShape(pres.shapes.OVAL, { x: x + 0.4, y: 1.4, w: 0.9, h: 0.9, fill: { color: fill }, line: { type: "none" }, objectName: "Step circle " + (i + 1) });
    s.addImage({ data: await icon(ic, "FFFFFF"), x: x + 0.6, y: 1.6, w: 0.5, h: 0.5, objectName: "Step icon " + (i + 1) });
    s.addText(`${i + 1}. ${h}`, { x, y: 2.45, w: 1.7, h: 0.65, fontSize: 15, bold: true, color: C.text2, align: "center", valign: "top", margin: 0, isTextBox: true });
    s.addText(t, { x, y: 3.1, w: 1.7, h: 1.15, fontSize: 13, color: C.accent6, align: "center", valign: "top", margin: 0, isTextBox: true });
    if (i < steps.length - 1)
      s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 1.55, y: 1.72, w: 0.35, h: 0.26, fill: { color: "D0D5DA" }, line: { type: "none" }, objectName: "Arrow " + (i + 1) });
  }
  caption(s, "Like finding a room in a building: first where on the floor plan, then which floor. Step 2 uses the Fast Fourier Transform to check every position at once, so it never gets stuck on a wrong guess.", 4.35, { align: "center", h: 0.7 });

  // 5. search map
  s = pres.addSlide({ masterName: "Content", sectionTitle: "How it works" });
  s.addText("Step 2: score every position at once (FFT)", { placeholder: "title" });
  s.addImage({ path: FIG + "search.png", x: 0.9, y: 1.2, w: 8.2, h: 8.2 * 902 / 1998, objectName: "Score map" });
  caption(s, "One bright spot stands out clearly: that is where tomogram 003 belongs.", 4.95, { align: "center" });

  // 6. trick 1
  s = pres.addSlide({ masterName: "Content", sectionTitle: "How it works" });
  s.addText("Trick 1: all 14 were taken the same way", { placeholder: "title" });
  s.addText([{ text: "9", options: { color: C.accent6 } }, { text: "  →  ", options: { color: "C2C2C2" } }, { text: "12", options: { color: C.accent1 } }],
    { x: 0.5, y: 1.4, w: 4.6, h: 1.6, fontSize: 80, bold: true, fontFace: THEME.headFontFace, align: "center", margin: 0, isTextBox: true });
  s.addText("of 14 tomograms placed", { x: 0.5, y: 3.0, w: 4.6, h: 0.5, fontSize: 18, color: C.text2, align: "center", margin: 0, isTextBox: true });
  s.addText("each one on its own  →  sharing what they have in common", { x: 0.5, y: 3.45, w: 4.6, h: 0.5, fontSize: 13, color: C.accent6, align: "center", margin: 0, isTextBox: true });
  const facts = [["MdRotateRight", "Same rotation", "1.07° for every tomogram"], ["MdAspectRatio", "Same size ratio", "×1.035 for every tomogram"], ["MdSchool", "Learn once, reuse", "Measured from the confident ones, then used to help the hard ones"]];
  for (let i = 0; i < facts.length; i++) {
    const [ic, h, t] = facts[i];
    const y = 1.35 + i * 1.15;
    s.addShape(pres.shapes.OVAL, { x: 5.5, y, w: 0.7, h: 0.7, fill: { color: C.background2 }, line: { type: "none" }, objectName: "Fact circle " + i });
    s.addImage({ data: await icon(ic, HEX.accent1), x: 5.65, y: y + 0.15, w: 0.4, h: 0.4, objectName: "Fact icon " + i });
    s.addText([{ text: h, options: { bold: true, fontSize: 17, color: C.text2, breakLine: true } }, { text: t, options: { fontSize: 14, color: C.accent6 } }],
      { x: 6.4, y: y - 0.1, w: 3.1, h: 0.95, valign: "middle", margin: 0, isTextBox: true });
  }

  // 7. trick 2
  s = pres.addSlide({ masterName: "Content", sectionTitle: "How it works" });
  s.addText("Trick 2: look at outlines and local patterns", { placeholder: "title" });
  s.addImage({ path: FIG + "membrane.png", x: 0.5, y: 1.35, w: 5.0, h: 5.0 * 831 / 1713, objectName: "Membrane filter" });
  s.addText("Membranes are thin lines: a filter keeps only lines. A local-pattern code ignores brightness. Both make the match clearer.", { x: 0.5, y: 4.0, w: 5.0, h: 0.8, fontSize: 14, color: C.accent6, margin: 0, isTextBox: true });
  s.addChart(pres.charts.BAR, [{ name: "How clearly the right spot wins", labels: ["Raw image", "Raw, cell layer only", "Outlines only", "Local patterns only", "Raw + outlines", "All three (used)"], values: [8.7, 12.0, 15.4, 12.6, 17.8, 22.6] }], {
    x: 5.8, y: 1.2, w: 3.8, h: 3.7, barDir: "bar", objectName: "Margin chart",
    chartColors: ["C2C2C2", "C2C2C2", "C2C2C2", "C2C2C2", "C2C2C2", HEX.accent1],
    showTitle: true, title: "How clearly the right spot wins", titleFontSize: 13, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 12, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
    catAxisLabelColor: HEX.accent6, catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt", catAxisOrientation: "maxMin",
    valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false, barGapWidthPct: 40,
  });

  // 8. result
  pres.addSection({ title: "Results" });
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("Result: 13 of 14 placed", { placeholder: "title" });
  s.addImage({ path: FIG + "footprints.png", x: 0.5, y: 1.15, w: 4.15, h: 4.15, objectName: "Footprints" });
  const legend = [[HEX.accent3, "9", "reliable", "all checks pass and the AI agrees", "solid"], [HEX.accent4, "4", "uncertain", "right spot, but the depth is not settled", "dash"], [HEX.accent5, "1", "not trusted yet", "shown as a best guess only", "sysDot"]];
  legend.forEach(([col, n, h, t, dash], i) => {
    const y = 1.45 + i * 1.2;
    s.addShape(pres.shapes.RECTANGLE, { x: 5.1, y: y + 0.12, w: 0.6, h: 0.6, fill: { type: "none" }, line: { color: col, width: 3, dashType: dash }, objectName: "Legend box " + h });
    s.addText(n, { x: 5.9, y, w: 0.8, h: 0.85, fontSize: 36, bold: true, color: C.text2, fontFace: THEME.headFontFace, valign: "middle", margin: 0, isTextBox: true });
    s.addText([{ text: h, options: { bold: true, fontSize: 17, color: C.text2, breakLine: true } }, { text: t, options: { fontSize: 14, color: C.accent6 } }],
      { x: 6.7, y, w: 2.8, h: 0.85, valign: "middle", margin: 0, isTextBox: true });
  });

  // 9. trust
  const dist = { "001": ["reliable", 0.6], "002": ["uncertain", 7.4], "003": ["reliable", 0.4], "004": ["reliable", 0.8], "005": ["uncertain", 10.6], "006": ["uncertain", 4.1], "007": ["reliable", 1.0], "008": ["unreliable", 8.5], "009": ["reliable", 1.3], "010": ["uncertain", 5.9], "011": ["reliable", 1.8], "012": ["reliable", 0.8], "013": ["reliable", 1.6], "015": ["reliable", 1.2] };
  const order = Object.keys(dist).sort((a, b) => dist[a][1] - dist[b][1]);
  const series = ["reliable", "uncertain", "unreliable"].map((lab) => ({ name: lab === "unreliable" ? "not trusted yet" : lab, labels: order, values: order.map((t) => (dist[t][0] === lab ? dist[t][1] : 0)) }));
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("Can we trust it? Re-run on other data versions", { placeholder: "title" });
  s.addChart(pres.charts.BAR, series, {
    x: 0.5, y: 1.15, w: 6.0, h: 4.1, barDir: "col", barGrouping: "stacked", objectName: "Agreement chart",
    chartColors: [HEX.accent3, HEX.accent4, HEX.accent5],
    showTitle: true, title: "How far the answer moves (nm) · tomograms sorted", titleFontSize: 13, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
    catAxisLabelColor: HEX.accent6, catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt",
    valAxisLabelColor: HEX.accent6, valAxisLabelFontSize: 11, valAxisLabelFontFace: "+mn-lt", valAxisMaxVal: 12,
    valGridLine: { color: "E7E7E7", size: 0.75 }, catGridLine: { style: "none" },
    showLegend: true, legendPos: "t", legendFontSize: 12, legendColor: HEX.accent6, legendFontFace: "+mn-lt", barGapWidthPct: 40,
  });
  s.addText("< 2 nm", { x: 6.9, y: 1.5, w: 2.6, h: 0.9, fontSize: 44, bold: true, color: C.accent3, fontFace: THEME.headFontFace, margin: 0, isTextBox: true });
  s.addText("is how far any reliable placement moves: under half a pixel of the medium image.", { x: 6.9, y: 2.4, w: 2.6, h: 1.2, fontSize: 14, color: C.text2, margin: 0, isTextBox: true });
  s.addText("The uncertain ones move 4–11 nm, because their depth is not settled: the labels warn about exactly these.", { x: 6.9, y: 3.7, w: 2.6, h: 1.2, fontSize: 14, color: C.accent6, margin: 0, isTextBox: true });

  // 9b. known answers
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("Testing with known answers", { placeholder: "title" });
  s.addText("We made 24 practice images by cutting pieces out of the medium image at places we chose, then adding blur and noise until they were as hard as the real ones. We also made 28 images that cannot fit anywhere (flipped or turned sideways).", { x: 0.5, y: 1.2, w: 9.0, h: 1.0, fontSize: 15, color: C.text2, margin: 0, isTextBox: true });
  const known = [["22 / 22", "practice images marked reliable landed in the right place (within 2.4 nm)", C.accent3], ["28 / 28", "images that cannot fit were all flagged as unreliable", C.accent3], ["1", "practice image was missed, and the method flagged that one itself", C.accent4]];
  for (let i = 0; i < known.length; i++) {
    const [n, t, col] = known[i], x = 0.5 + i * 3.1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.5, w: 2.8, h: 2.5, rectRadius: 0.12, fill: { color: C.background2 }, line: { type: "none" }, objectName: "Known card " + i });
    s.addText(n, { x: x + 0.2, y: 2.7, w: 2.4, h: 0.9, fontSize: 40, bold: true, color: col, fontFace: THEME.headFontFace, margin: 0, isTextBox: true });
    s.addText(t, { x: x + 0.2, y: 3.65, w: 2.4, h: 1.2, fontSize: 14, color: C.text2, margin: 0, valign: "top", isTextBox: true });
  }

  // 9c. AI second opinion
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("A second opinion from AI", { placeholder: "title" });
  s.addText("We trained a small neural network only on the medium image, so it never saw a single answer. It looks for each zoomed-in image on its own. A placement is only called reliable if the AI picks the same spot (within 16 nm).", { x: 0.5, y: 1.15, w: 9.0, h: 1.0, fontSize: 15, color: C.text2, margin: 0, isTextBox: true });
  const ai = [["14 / 14", "real placements: the AI agrees, on all three data versions", C.accent3], ["24 / 24", "practice images: the AI agrees; no good answer was wrongly flagged", C.accent3], ["0 / 28", "images that cannot fit: the AI never agrees, so a wrong placement would be caught", HEX.accent5]];
  for (let i = 0; i < ai.length; i++) {
    const [n, t, col] = ai[i], x = 0.5 + i * 3.1;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 2.35, w: 2.8, h: 2.1, rectRadius: 0.12, fill: { color: C.background2 }, line: { type: "none" }, objectName: "AI card " + i });
    s.addText(n, { x: x + 0.2, y: 2.5, w: 2.4, h: 0.8, fontSize: 36, bold: true, color: col, fontFace: THEME.headFontFace, margin: 0, isTextBox: true });
    s.addText(t, { x: x + 0.2, y: 3.3, w: 2.4, h: 1.05, fontSize: 13, color: C.text2, margin: 0, valign: "top", isTextBox: true });
  }
  caption(s, "We also tried letting the AI vote inside the search itself. It then moved one image by 53 nm between data versions, so it only double-checks.", 4.65, { fontSize: 13, h: 0.6 });
  s.addNotes("The network is a Siamese CNN trained on the medium tomogram against a second reconstruction of itself, so no high-mag tomogram was used for training. It never moves a placement; it can only turn reliable into uncertain. On this data it changed no label. Its limit: a look-alike spot that fools both methods is not caught.");

  // 10. seam
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("Does the stitched picture look right?", { placeholder: "title" });
  s.addImage({ path: FIG + "seam.png", x: 1.2, y: 1.15, w: 7.6, h: 7.6 * 861 / 1713, objectName: "Mosaic seam" });
  caption(s, "We pasted the sharp image into the blurry one. Structures line up across the join.", 5.0, { align: "center" });

  // 10b. 3D videos
  s = pres.addSlide({ masterName: "Content", sectionTitle: "Results" });
  s.addText("See it in 3D", { placeholder: "title" });
  s.addMedia({ type: "video", path: FIG + "kd/anim/rotate3d.mp4", cover: "image/png;base64," + fs.readFileSync(FIG + "kd/anim/rotate3d_cover.png").toString("base64"),
    x: 0.5, y: 1.15, w: 4.4, h: 4.4 * 616 / 1056, objectName: "Rotating 3D view" });
  s.addMedia({ type: "video", path: FIG + "kd/anim/depth_sweep.mp4", cover: "image/png;base64," + fs.readFileSync(FIG + "kd/anim/depth_sweep_cover.png").toString("base64"),
    x: 5.1, y: 1.15, w: 4.4, h: 4.4 * 660 / 1040, objectName: "Depth sweep" });
  caption(s, "Left: every zoomed-in tomogram as a box at its depth. Right: moving down through one of them, the sharp and blurry images line up at every depth.", 4.1, { align: "center", h: 0.7 });
  s.addNotes("Click a video to play it.");

  // 11. open questions
  pres.addSection({ title: "What's next" });
  s = pres.addSlide({ masterName: "DarkList", sectionTitle: "What's next" });
  s.addText("What's still open", { placeholder: "title" });
  const open = [["MdHelpOutline", "1 tomogram (008) not confirmed", "Its best guess fits the layout and the AI agrees, but the 3D match is weak."], ["MdLayers", "4 tomograms (002, 005, 006, 010) uncertain", "Where they sit side to side is clear; how deep is less sure. The 3D score has one broad peak in depth, so they stay 'uncertain'."], ["MdStraighten", "Bending can fool the 'reliable' label", "On a harder, bent practice set 19 of 21 'reliable' ones were within 4 nm; the worst was 5.8\u00a0nm. Two checks for bending were tested; neither worked yet."]];
  for (let i = 0; i < open.length; i++) {
    const [ic, h, t] = open[i];
    const y = 1.5 + i * 1.2;
    s.addShape(pres.shapes.OVAL, { x: 0.6, y, w: 0.75, h: 0.75, fill: { color: C.accent1 }, line: { type: "none" }, objectName: "Open circle " + i });
    s.addImage({ data: await icon(ic, "FFFFFF"), x: 0.77, y: y + 0.17, w: 0.41, h: 0.41, objectName: "Open icon " + i });
    s.addText([{ text: h, options: { bold: true, fontSize: 18, color: C.background1, breakLine: true } }, { text: t, options: { fontSize: 14, color: "D5DCE3" } }],
      { x: 1.6, y: y - 0.1, w: 7.8, h: 0.95, valign: "middle", margin: 0, isTextBox: true });
  }

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
