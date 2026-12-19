const fs = require("fs");
const D = require("docx");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, ImageRun, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, LevelFormat, Footer, PageNumber, TabStopType, TableOfContents,
  Math: OMath, MathRun, MathFraction, MathSubScript, MathSuperScript, MathSubSuperScript, MathSum, MathRadical,
  MathRoundBrackets, MathSquareBrackets, MathCurlyBrackets, MathFunction,
} = D;

const REPO = "/Users/justin/Desktop/MIC Hackathon/Multiscale Registration for Electron Tomograms/ML4MicroscopyHackathon3/";
const OUT = REPO + "docs/key_documentation.docx";
const FIG = REPO + "docs/figures/";
const W = 13680; // content width, DXA (Letter landscape, 0.75" margins)
const FONT = "Calibri";

// ---------- text helpers
const runs = (t) => (Array.isArray(t) ? t : [t]).map((x) => (typeof x === "string" ? new TextRun(x) : x));
const b = (t) => new TextRun({ text: t, bold: true });
const i = (t) => new TextRun({ text: t, italics: true });
const P = (t, o = {}) => new Paragraph({ children: runs(t), spacing: { after: 120 }, ...o });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(t)] });
const bullet = (t, lvl = 0) => new Paragraph({ numbering: { reference: "bullets", level: lvl }, children: runs(t), spacing: { after: 60 } });
const numbered = (t, ref = "steps") => new Paragraph({ numbering: { reference: ref, level: 0 }, children: runs(t), spacing: { after: 60 } });

// ---------- math helpers
const r = (s) => new MathRun(s);
const ch = (x) => (Array.isArray(x) ? x : [typeof x === "string" ? r(x) : x]).map((y) => (typeof y === "string" ? r(y) : y));
const frac = (n, d) => new MathFraction({ numerator: ch(n), denominator: ch(d) });
const sub = (base, s) => new MathSubScript({ children: ch(base), subScript: ch(s) });
const sup = (base, s) => new MathSuperScript({ children: ch(base), superScript: ch(s) });
const subsup = (base, s, p) => new MathSubSuperScript({ children: ch(base), subScript: ch(s), superScript: ch(p) });
const sum = (lo, hi, body) => new MathSum({ children: ch(body), subScript: lo ? ch(lo) : undefined, superScript: hi ? ch(hi) : undefined });
const sqrt = (x) => new MathRadical({ children: ch(x) });
const par = (x) => new MathRoundBrackets({ children: ch(x) });
const sq = (x) => new MathSquareBrackets({ children: ch(x) });
const cur = (x) => new MathCurlyBrackets({ children: ch(x) });
const fn = (name, x) => new MathFunction({ name: ch(name), children: ch(x) });
const op = (name, below, x) => new MathFunction({ name: [sub(name, below)], children: ch(x) });

let eqNo = 0;
const eq = (parts) => {
  eqNo += 1;
  return new Paragraph({
    tabStops: [{ type: TabStopType.CENTER, position: W / 2 }, { type: TabStopType.RIGHT, position: W }],
    spacing: { before: 100, after: 140 },
    children: [new TextRun("\t"), new OMath({ children: ch(parts) }), new TextRun(`\t(${eqNo})`)],
  });
};
const im = (s) => new OMath({ children: ch(s) }); // inline math

// ---------- figures
let figNo = 0;
const fig = (path, pxW, pxH, caption, widthIn = 9.5) => {
  figNo += 1;
  const w = Math.round(widthIn * 96), h = Math.round((widthIn * 96 * pxH) / pxW);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: fs.readFileSync(path), transformation: { width: w, height: h },
        altText: { title: `Figure ${figNo}`, description: caption, name: `fig${figNo}` } })] }),
    new Paragraph({ style: "Caption", children: [b(`Figure ${figNo}. `), new TextRun(caption)] }),
  ];
};

// ---------- tables
let tabNo = 0;
const border = { style: BorderStyle.SINGLE, size: 4, color: "C9CED4" };
const borders = { top: border, bottom: border, left: border, right: border };
const cell = (t, w, head = false, fill, keep = true) =>
  new TableCell({
    width: { size: w, type: WidthType.DXA }, borders,
    shading: head ? { fill: "1F2A36", type: ShadingType.CLEAR, color: "auto" } : fill ? { fill, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 25, bottom: 25, left: 100, right: 100 },
    children: [new Paragraph({ keepNext: keep, children: (Array.isArray(t) ? t : [t]).map((x) => (typeof x === "string" ? new TextRun({ text: x, bold: head, color: head ? "FFFFFF" : undefined, size: 19 }) : x)) })],
  });
const table = (caption, headers, rows, fracs, fills = [], total = W) => {
  tabNo += 1;
  const widths = fracs.map((f) => Math.round(f * total));
  widths[widths.length - 1] = total - widths.slice(0, -1).reduce((a, c) => a + c, 0);
  return [
    new Paragraph({ style: "Caption", keepNext: true, children: [b(`Table ${tabNo}. `), new TextRun(caption)] }),
    new Table({
      width: { size: total, type: WidthType.DXA }, columnWidths: widths,
      rows: [new TableRow({ tableHeader: true, children: headers.map((h, k) => cell(h, widths[k], true)) }),
        ...rows.map((row, ri) => new TableRow({ cantSplit: true, children: row.map((c, k) => cell(c, widths[k], false, fills[ri], ri < rows.length - 1)) }))],
    }),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
  ];
};
const GREEN = "E2F5E5", AMBER = "FFF3D6", RED = "FBE1E1";

// ---------- poster elements
const shade = (fill) => ({ fill, type: ShadingType.CLEAR, color: "auto" });
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const noBorders = { top: none, bottom: none, left: none, right: none };
const txt = (t, o = {}) => new TextRun({ text: t, ...o });
// one-cell shaded box with a bold title and lines (each line: string or array of runs/math)
const callout = (title, lines, fill = "F2F4F6", accent = "1F2A36") => [
  new Table({
    width: { size: W, type: WidthType.DXA }, columnWidths: [W],
    rows: [new TableRow({ children: [new TableCell({
      width: { size: W, type: WidthType.DXA }, shading: shade(fill),
      borders: { top: none, bottom: none, right: none, left: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" } },
      margins: { top: 100, bottom: 100, left: 180, right: 180 },
      children: [new Paragraph({ spacing: { after: 60 }, children: [txt(title, { bold: true, color: accent, size: 22 })] }),
        ...lines.map((l) => new Paragraph({ spacing: { after: 40 }, children: runs(l) }))],
    })] })],
  }),
  new Paragraph({ spacing: { after: 80 }, children: [] }),
];
// row of stat tiles: [[number, label], ...]
const stats = (items, fill = "F2F4F6") => {
  const w = Math.floor(W / items.length);
  const ws = items.map((_, k) => (k === items.length - 1 ? W - w * (items.length - 1) : w));
  return [new Table({
    width: { size: W, type: WidthType.DXA }, columnWidths: ws,
    rows: [new TableRow({ children: items.map(([n, l], k) => new TableCell({
      width: { size: ws[k], type: WidthType.DXA }, shading: shade(fill),
      borders: { top: none, bottom: none, left: { style: BorderStyle.SINGLE, size: 12, color: "FFFFFF" }, right: { style: BorderStyle.SINGLE, size: 12, color: "FFFFFF" } },
      margins: { top: 120, bottom: 120, left: 140, right: 140 },
      children: [new Paragraph({ alignment: AlignmentType.LEFT, children: [txt(n, { bold: true, size: 40, font: "Cambria", color: "1F2A36" })] }),
        new Paragraph({ children: [txt(l, { size: 18, color: "5C5C5C" })] })],
    })) })],
  }), new Paragraph({ spacing: { after: 120 }, children: [] })];
};
// two-column "equations | key numbers" block
const twoCol = (leftTitle, leftParas, rightTitle, rightParas, split = 0.58) => {
  const a = Math.round(W * split), c = W - a;
  const col = (w, title, paras) => new TableCell({
    width: { size: w, type: WidthType.DXA }, borders: noBorders, margins: { top: 40, bottom: 40, left: 60, right: 200 },
    children: [new Paragraph({ spacing: { after: 60 }, children: [txt(title, { bold: true, color: "1F2A36", size: 22, font: "Cambria" })] }), ...paras],
  });
  return [new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: [a, c],
    rows: [new TableRow({ children: [col(a, leftTitle, leftParas), col(c, rightTitle, rightParas)] })] }),
  new Paragraph({ spacing: { after: 80 }, children: [] })];
};
// numbered equation that lives inside a narrower column (tab stops scaled)
const eqc = (parts, colW = W * 0.58 - 260) => {
  eqNo += 1;
  return new Paragraph({
    tabStops: [{ type: TabStopType.LEFT, position: 200 }, { type: TabStopType.RIGHT, position: Math.round(colW) }],
    spacing: { before: 60, after: 100 },
    children: [new TextRun("\t"), new OMath({ children: ch(parts) }), new TextRun(`\t(${eqNo})`)],
  });
};
const kv = (k, v) => new Paragraph({ spacing: { after: 50 }, children: [txt(k + "  ", { bold: true }), ...runs(v)] });
const note = (t) => new Paragraph({ spacing: { after: 50 }, children: runs(t).map((x) => x) });
const panelNB = (title, sub_) => [
  new Paragraph({ heading: HeadingLevel.HEADING_1, keepNext: true, spacing: { before: 240, after: 60 }, children: [new TextRun(title)] }),
  ...(sub_ ? [new Paragraph({ keepNext: true, spacing: { after: 120 }, children: [txt(sub_, { italics: true, color: "5C5C5C" })] })] : []),
];
const panel = (title, sub_) => [
  new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun(title)] }),
  ...(sub_ ? [new Paragraph({ spacing: { after: 120 }, children: [txt(sub_, { italics: true, color: "5C5C5C" })] })] : []),
];

// =====================================================================================
const body = [];
const add = (...x) => body.push(...x.flat());
const K = FIG + "kd/";

// one step of the walk-through: picture left, what goes in / what it does / what comes out right
const stepRow = (n, title, img, pxW, pxH, wIn, lines) => {
  const a = Math.round(W * 0.6), c = W - a;
  const wEff = Math.min(wIn, (1.55 * pxW) / pxH);
  const w = Math.round(wEff * 96), h = Math.round((wEff * 96 * pxH) / pxW);
  figNo += 1;
  const left = new TableCell({
    width: { size: a, type: WidthType.DXA }, borders: noBorders, margins: { top: 60, bottom: 60, left: 0, right: 160 },
    verticalAlign: D.VerticalAlign.CENTER,
    children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new ImageRun({ type: "png", data: fs.readFileSync(img),
      transformation: { width: w, height: h }, altText: { title: `Figure ${figNo}`, description: title, name: `fig${figNo}` } })] })],
  });
  const right = new TableCell({
    width: { size: c, type: WidthType.DXA }, borders: noBorders, shading: shade("F2F4F6"),
    margins: { top: 90, bottom: 90, left: 200, right: 200 }, verticalAlign: D.VerticalAlign.CENTER,
    children: [
      new Paragraph({ spacing: { after: 100 }, children: [txt(`Step ${n}`, { bold: true, color: "F47230", size: 22 }), txt("   " + title, { bold: true, color: "1F2A36", size: 24, font: "Cambria" })] }),
      ...lines.map(([k, v]) => new Paragraph({ spacing: { after: 70 }, children: [txt(k + "  ", { bold: true, color: "1F2A36" }), ...runs(v)] })),
    ],
  });
  return [new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: [a, c], rows: [new TableRow({ cantSplit: true, children: [left, right] })] }),
    new Paragraph({ spacing: { after: 80 }, children: [] })];
};

// two images side by side with one caption
const figPair = (p1, w1, h1, in1, p2, w2, h2, in2, caption) => {
  figNo += 1;
  const img = (p, pw, ph, wi) => new ImageRun({ type: "png", data: fs.readFileSync(p), transformation: { width: Math.round(wi * 96), height: Math.round((wi * 96 * ph) / pw) },
    altText: { title: `Figure ${figNo}`, description: caption, name: `fig${figNo}` } });
  return [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
    children: [img(p1, w1, h1, in1), new TextRun("   "), img(p2, w2, h2, in2)] }),
    new Paragraph({ style: "Caption", children: [b(`Figure ${figNo}. `), new TextRun(caption)] })];
};

// method table: name | equation (Word math) | why it is used
const mathTable = (caption, rows) => {
  tabNo += 1;
  const fr = [0.17, 0.45, 0.38], ws = fr.map((f) => Math.round(f * W));
  ws[2] = W - ws[0] - ws[1];
  const c = (children, w, head = false, fill) => new TableCell({
    width: { size: w, type: WidthType.DXA }, borders, verticalAlign: D.VerticalAlign.CENTER,
    shading: head ? shade("1F2A36") : fill ? shade(fill) : undefined, margins: { top: 50, bottom: 50, left: 110, right: 110 },
    children: [new Paragraph({ children })],
  });
  return [
    new Paragraph({ style: "Caption", keepNext: true, children: [b(`Table ${tabNo}. `), new TextRun(caption)] }),
    new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: ws, rows: [
      new TableRow({ tableHeader: true, children: ["Method", "Equation", "Why we use it"].map((h, k) => c([txt(h, { bold: true, color: "FFFFFF", size: 19 })], ws[k], true)) }),
      ...rows.map(([name, math, why], i) => new TableRow({ cantSplit: true, children: [
        c([txt(name, { bold: true, size: 19 })], ws[0], false, i % 2 ? "F7F8FA" : undefined),
        c([new OMath({ children: ch(math) })], ws[1], false, i % 2 ? "F7F8FA" : undefined),
        c(runs(why).map((x) => (x instanceof TextRun ? x : x)), ws[2], false, i % 2 ? "F7F8FA" : undefined)] })),
    ] }),
    new Paragraph({ spacing: { after: 140 }, children: [] }),
  ];
};
const small = (t) => txt(t, { size: 19 });

// ---------------------------------------------------------------- title + 1. input and output
add(
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Multiscale Registration of Electron Tomograms")] }),
  new Paragraph({ spacing: { after: 120 }, children: [txt("Key documentation · ML4Microscopy Hackathon 3, challenge 1.6 (Rosalind Franklin Institute)", { italics: true, color: "5C5C5C" })] }),
  new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("Start here: the project in plain words")] }),
);
add(...callout("The problem", [
  "An electron microscope images the same cell at several zoom levels; each image is a tomogram, a 3D picture like a stack of thin slices. Zoomed out shows a wide area with little detail, zoomed in fine detail over a tiny area. The microscope does not record exactly where each zoomed-in image was taken, so our job is to find where each of 14 small, sharp 3D images sits inside one bigger, blurrier one (and that one in a wider overview), and to say how sure we are.",
]));
add(...callout("What we did, in four sentences", [
  "1. Shrink each sharp image to the same pixel size and flatten both into top-down pictures, like floor plans.",
  "2. Score every possible position at once, combining brightness, outlines and local texture, and pick the clear winner.",
  "3. In 3D, slide the small image up and down to find its depth, fine-tune tilt and size, and refit from nudged starts.",
  "4. Label each answer reliable, uncertain or unreliable; a neural network that never saw the answers must agree.",
]));
add(...stats([["13 of 14", "placed: 9 reliable, 4 uncertain; 1 best guess"], ["< 2 nm", "reliable answers agree when redone on other data versions"], ["23 / 24", "practice images with a known answer within 4 nm"], ["28 / 28", "images that cannot fit flagged unreliable"]]));
const GL = [
  ["Tomogram", "3D image of a cell from many tilted electron images"],
  ["Low / medium / high mag", "zoom levels, from wide and blurry to small and sharp"],
  ["Voxel; Å, nm", "3D pixel (medium: 4 nm); 10 Å = 1 nm = 10⁻⁶ mm"],
  ["Transform", "4×4 matrix: shift, rotation, tilt and size of one image in another"],
  ["Reconstruction", "IsoNet, raw, deconvolved: three versions of the same data"],
  ["FFT", "maths shortcut that scores every position at once"],
  ["NCC", "match score: 1 = same pattern, 0 = unrelated"],
  ["Margin Δ (z)", "lead of the best spot over the runner-up, in spreads"],
  ["Membrane, MIND, NGF", "compare outlines, texture, edge direction, not brightness"],
  ["Powell", "standard method that fine-tunes numbers to maximise a score"],
  ["Restart spread", "how far the answer moves when refitted from nudged starts"],
  ["CNN", "small neural network; an independent second opinion"],
  ["Synthetic tomogram", "practice image cut out at a known position"],
  ["Null tomogram", "image that cannot fit anywhere (mirrored, turned)"],
];
add(...table("Words used in this document.", ["Term", "Meaning", "Term", "Meaning"],
  Array.from({ length: GL.length / 2 }, (_, k) => [[b(GL[k][0])], GL[k][1], [b(GL[k + GL.length / 2][0])], GL[k + GL.length / 2][1]]),
  [0.15, 0.35, 0.15, 0.35]));
add(
  new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new TextRun("1. Input and output")] }),
  ...fig(K + "io_overview.png", 2890, 1122, "The same cells imaged at three magnifications (left); the project asks where each zoomed-in tomogram sits inside the zoomed-out one, with proof of how well it worked (right). Real data and real results.", 7.3),
);
add(...table("Input: the data provided (IsoNet reconstructions, Zenodo).", ["Tomogram", "Count", "Voxel size", "Size (z × y × x)", "Field of view", "Role"],
  [["Low mag", "1", "140 Å", "982 × 1004 × 1004", "14 µm", "overview (secondary target)"],
   ["Medium mag", "1", "40 Å", "150 × 1122 × 1122", "4.5 µm", "reference frame (main target)"],
   ["High mag", "14", "11 Å", "68 × 552 × 552", "0.6 µm each", "to be placed"]],
  [0.15, 0.08, 0.12, 0.2, 0.15, 0.3]));
add(...table("Output: what the project asks for, and what we deliver.", ["Required output", "What we deliver", "Where"],
  [[[b("Automated registration")], "A 4×4 transform per tomogram (high → medium, medium → low, high → low), in voxel and Å units; no manual landmarks", "transforms.json"],
   [[b("Aligned 2D and 3D outputs")], "Each tomogram resampled into the other frame (MRC), a mosaic with all placements pasted in, overlays and footprint maps", "aligned/, low_frame/"],
   [[b("Accuracy and reliability")], "A label per tomogram (reliable / uncertain / unreliable), error in nm across reconstructions, and a known-answer benchmark", "results.json, benchmark/"]],
  [0.22, 0.58, 0.2]));

// ---------------------------------------------------------------- 2. step by step
add(panelNB("2. From input to output, step by step", "Steps 1–6 work in 2D and find where the tomogram sits on the floor plan (x, y, rotation). Steps 7–9 work in 3D and find its depth, tilt and exact fit, then check it. One tomogram (ts_003) is followed throughout."));
add(...stepRow(1, "Match the pixel size", FIG + "zoom.png", 2498, 740, 5.5, [
  ["In", "high-mag tomogram (11 Å voxels) and medium-mag tomogram (40 Å)"],
  ["Does", "blurs the high-mag volume, then shrinks it by 11/40 = 0.275 so one voxel means the same size in both"],
  ["Out", "a 19 × 152 × 152 template, directly comparable with the medium tomogram"]]));
add(...stepRow(2, "Keep only the specimen", K + "slab.png", 1124, 582, 3.6, [
  ["In", "the 150-slice medium tomogram"],
  ["Does", "the cell occupies only slices 0–50; the rest is ice and noise. Squash those slices into one top-down image and band-pass filter it. No depth is chosen here; that is step 7"],
  ["Out", "a clean top-down image (and the same for the template)"],
  ["Why", "the winning position stands out more: margin 8.7 → 12.0"]]));
add(...stepRow(3, "Turn the images into evidence", K + "evidence.png", 2721, 943, 5.5, [
  ["In", "the two 2D images"],
  ["Does", "computes three views of each: raw intensity, membranes only (ridge filter, left) and MIND (each pixel compared with its shifted self, right)"],
  ["Out", "three image pairs that each say where the tomogram could be"],
  ["Why", "membranes and patterns do not change with contrast, so they match across magnifications better than raw grey levels"]]));
add(...stepRow(4, "Score every position at once (FFT)", FIG + "search.png", 1998, 902, 5.5, [
  ["In", "each image pair, at every in-plane angle within ±3° of the shared angle"],
  ["Does", "slides the template over the whole image with the Fast Fourier Transform: in frequency space the correlation is one multiplication, so all ~1 million (x, y) positions are scored in one pass"],
  ["Out", "a score map per channel: bright = good match"],
  ["Why", "no starting guess is needed, so the search cannot get stuck in the wrong place"]]));
add(...stepRow(5, "Combine the evidence and pick the winner", K + "fusion.png", 2710, 885, 5.5, [
  ["In", "three score maps"],
  ["Does", "puts each map on a common scale (z-scores) and averages them; the highest peak is the position"],
  ["Out", "the (y, x) position and its margin: how far the winner stands above the best rival elsewhere"],
  ["Why", "averaging the three widens the margin from 12.0 (intensity alone) to 22.6"]]));
add(...stepRow(6, "Use what all 14 have in common", K + "jointfit.png", 2557, 954, 5.5, [
  ["In", "a first free fit of every tomogram (full 360° search)"],
  ["Does", "all 14 were recorded in one session, so they share rotation and scale. The shared values come from the confident fits, leaving out the tomogram being fitted"],
  ["Out", "rotation 1.07° ± 0.17°, scale ×1.035 ± 0.003, used as a narrow window"],
  ["Why", "fixes 3 tomograms that the free fit placed at a wrong angle: 9 → 12 placed"]]));
add(...stepRow(7, "Refine the pose in 3D", K + "ngfpeak.png", 1437, 832, 3.6, [
  ["In", "the 2D position and the shared angle and scale"],
  ["Does", "(a) holds the 2D spot and slides the 3D box up and down to find the depth; (b) Powell fine-tunes 7 numbers (angle, two tilts, x, y, depth, scale) to maximise 3D NCC plus NGF (edge-direction agreement). The NCC is scored in 4 × 4 patches, and patches with more structure count more"],
  ["Out", "the full 4×4 transform"],
  ["Why", "NGF ignores contrast differences; adding it halved the disagreement between reconstructions, and patch NCC halved it again (worst reliable 3.8 → 1.8 nm)"]]));
add(...stepRow(8, "Check that the answer is stable", K + "stability.png", 2532, 844, 5.5, [
  ["In", "the refined pose"],
  ["Does", "nudges the pose (±3°, ±2 voxels, ±2% scale) and refits 4 times; measures how far each restart lands from the answer"],
  ["Out", "the restart spread in nm: small = the answer is a real, isolated optimum"]]));
add(...stepRow(9, "Give each tomogram a label", FIG + "poster_labels.png", 2341, 944, 5.5, [
  ["In", "three numbers: 3D NCC, margin, restart spread; and the learned CNN's own best 2D spot"],
  ["Does", "asks three questions: do the volumes correlate (NCC ≥ 0.2)? is the position unique (margin ≥ 4)? is it reproducible (spread ≤ 1 voxel)? Then the CNN must confirm the position (within 16 nm)"],
  ["Out", "reliable = all three yes and the CNN agrees; uncertain = two, or the CNN disagrees; unreliable = fewer"]]));
add(...stepRow(10, "Export and chain to the low-mag tomogram", FIG + "seam.png", 1713, 861, 5.3, [
  ["In", "the 14 transforms, and one more fit of medium into low (same method, free search)"],
  ["Does", "resamples each tomogram into the other's frame, pastes them into a mosaic, and multiplies the transforms to place every high-mag tomogram in the low-mag frame"],
  ["Out", "MRC volumes, mosaic, label volume, transforms.json"],
  ["Check", "membranes run continuously across the pasted edges"]]));

// ---------------------------------------------------------------- 3. architecture
add(panelNB("3. Overall architecture", "2D answers WHERE on the floor plan; 3D answers WHICH floor and the exact fit. Numbers match the steps in Section 2."));
add(...fig(K + "architecture.png", 2720, 1462, "The pipeline. Orange: 2D search on top-down images (FFT). Blue: geometry shared by all 14 tomograms. Grey: 3D depth scan, refinement and checks. Green: the label. Purple: the learned (ML) check, which must confirm every reliable placement. Every output is made from the one 3D transform.", 9.5));

// ---------------------------------------------------------------- 4. methods
add(panel("4. Methods and equations", "Each method in one line: what it computes and why it is there. 2D methods decide where; 3D methods decide exactly how and check it."));
add(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("4.1 2D: finding the position")] }));
add(...mathTable("2D channels and search.", [
  ["Resampling", [sub("s", "0"), r(" = "), frac(sub("v", "h"), sub("v", "m")), r(" = "), frac("11 Å", "40 Å"), r(" = 0.275,   σ = "), frac([frac("1", sub("s", "0")), r(" − 1")], "2")], [small("same pixel size in both images; the blur σ avoids aliasing")]],
  ["Slab projection", [r("P"), par("y, x"), r(" = "), sum("z=0", "50", [r("V"), par("z, y, x")])], [small("only the specimen slices; empty ice would dilute the match")]],
  ["Band-pass", [sub("f", "bp"), r(" = "), sub("G", sub("σ", "1")), r(" ∗ f − "), sub("G", sub("σ", "2")), r(" ∗ f")], [small("removes pixel noise and slow brightness gradients")]],
  ["Intensity (masked NCC)", [r("NCC"), par("u"), r(" = "), frac(sum("p", "", [r("m"), par("p"), r(" "), r("t̃"), par("p"), r(" f"), par("u + p")]), [r("‖"), r("t̃"), r("‖ "), sqrt([sub("S", "2"), par("u"), r(" − "), frac(sup([sub("S", "1"), par("u")], "2"), "n")])])], [small("brightness-independent match score; its sums S₁, S₂ are FFT correlations too")]],
  ["FFT correlation", [sum("p", "", [r("t"), par("p"), r(" f"), par("u + p")]), r(" = "), sup("ℱ", "−1"), r("["), sup("ℱ[t]", "∗"), r(" · ℱ[f]"), r("]"), par("u")], [small("scores every shift u in one multiplication: N log N work instead of N², seconds per angle instead of hours")]],
  ["Membrane channel", [r("R"), par("p"), r(" = "), op("max", "σ", [r("max"), par([sub("λ", "1"), par("p"), r(", 0")])])], [small("largest Hessian eigenvalue: bright only on thin dark lines, i.e. membranes, the most distinctive structure")]],
  ["MIND channel", [r("MIND"), par("p, r"), r(" = "), sup("e", [r("−D"), par("p, r"), r(" / V"), par("p")])], [small("compares each pixel with its neighbours; describes local pattern, blind to contrast changes between magnifications")]],
  ["Fusion", [sub("Z", "k"), par("u"), r(" = "), frac([sub("S", "k"), par("u"), r(" − "), sub("μ", "k")], sub("σ", "k")), r(",   S"), par("u"), r(" = "), frac("1", "K"), sum("k", "", [sub("Z", "k"), par("u")])], [small("puts the channels on one scale and averages them; agreeing evidence adds up")]],
  ["Margin", [r("Δ = S"), par(sup("u", "∗")), r(" − "), op("max", "‖u − u*‖ > r", [r("S"), par("u")])], [small("how far the winner beats the best rival elsewhere; small Δ = ambiguous")]],
  ["Shared geometry", [sub("θ", "−i"), r(" = "), op("median", "j ∈ C, j ≠ i", [sub("θ", "j")])], [small("all 14 share rotation and scale; leave-one-out so a tomogram never sets its own prior")]],
  ["Occupied-area rule", [r("o"), par("u"), r(" = "), r("∏"), sub("", "a ∈ {y,x}"), r(" max"), par([r("0, 1 − "), frac([r("|"), sub("u", "a"), r(" − "), sub("o", "a"), r("|")], "w")]), r(" > 0.25 ⇒ excluded")], [small("the same area is not imaged twice at high mag (dose damage)")]],
]));
add(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("4.2 3D: refining and checking the pose")] }));
add(...mathTable("3D model, score and checks.", [
  ["Pose model", [sub("x", "m"), r(" = A "), sub("x", "h"), r(" + t,   A = "), sub("s", "0"), r(" ρ "), sub("R", "z"), par("θ"), r(" "), sub("R", "y"), par(sub("φ", "y")), r(" "), sub("R", "x"), par(sub("φ", "x"))], [small("7 numbers: angle, two tilts, 3D shift, scale correction ρ")]],
  ["3D NCC", [r("NCC = "), frac(sum("p", "", [r("v"), par("p"), r(" t"), par("p")]), sqrt([sum("p", "", sup("v", "2")), r(" "), sum("p", "", sup("t", "2"))]))], [small("do the two volumes have the same pattern of light and dark?")]],
  ["NGF", [r("NGF = "), op("mean", "p", [frac(sup(par([r("∇v · ∇t")]), "2"), [par([sup("|∇v|", "2"), r(" + "), sup("ε", "2")]), r(" "), par([sup("|∇t|", "2"), r(" + "), sup("ε", "2")])])])], [small("do the edges point the same way? Ignores contrast, so it works across reconstructions")]],
  ["Patch NCC", [sub("NCC", "patch"), r(" = "), frac(sum("k", "", [sub("w", "k"), r(" "), sub("NCC", "k")]), sum("k", "", sub("w", "k"))), r(",   "), sub("w", "k"), r(" = min(var "), sub("t", "k"), r(", 2·median)")], [small("NCC in each of 4 × 4 in-plane patches; patches with more structure count more, none dominates")]],
  ["Objective", [r("J = "), par("1 − w"), r(" "), sub("z", "NCC,patch"), r(" + w "), sub("z", "NGF"), r(",   w = 0.5")], [small("both terms z-scored against 16 deliberately wrong poses, so they are on the same scale")]],
  ["Overhang", [r("NCC · "), sqrt(frac(sub("E", "in"), [sub("E", "in"), r(" + λ "), sub("E", "out")])), r(",   NGF · "), frac("f", [r("f + λ"), par("1 − f")]), r(",   λ = 0.5")], [small("the part of the box outside the medium volume counts as half a mismatch (E: template energy, f: fraction inside)")]],
  ["Refinement", [sup("x", "∗"), r(" = "), op("arg max", "x", [r("J"), par("x")])], [small("Powell search, no gradients needed, within ±3° of the shared angle")]],
  ["Corner distance", [r("d"), par([sub("M", "1"), r(", "), sub("M", "2")]), r(" = "), op("max", "k = 1…8", [r("‖"), sub("M", "1"), sub("c", "k"), r(" − "), sub("M", "2"), sub("c", "k"), r("‖")])], [small("one length for the difference between two poses: the worst of the 8 box corners")]],
  ["Stability", [r("stability = "), op("median", "i", [r("d"), par([sup("M", "∗"), r(", "), sub("M", "i")])])], [small("restarts from nudged poses must come back to the same answer")]],
  ["Label", [r("reliable ⇔ NCC ≥ 0.2 ∧ Δ ≥ 4 ∧ stability ≤ 4 nm ∧ ‖"), sub("p", "CNN"), r(" − "), sub("p", "box"), r("‖ ≤ 4 voxels")], [small("two of three, or the CNN disagrees = uncertain; fewer = unreliable")]],
  ["Chaining", [sub("M", "h→l"), r(" = "), sub("M", "m→l"), r(" "), sub("M", "h→m")], [small("one more fit (medium into low) places every high-mag tomogram in the overview")]],
]));

// ---------------------------------------------------------------- 5. outputs
add(panelNB("5. Outputs", "The three outputs the project asks for, as delivered."));
add(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("5.1 Automated registration: one transform per tomogram")] }));
add(...table("Registrations produced (one command, no manual input).", ["Registration", "How many", "Result"],
  [["High → medium", "14", "13 placed (9 reliable, 4 uncertain); 1 candidate only; shared rotation 1.07°, scale ×1.035"],
   ["Medium → low", "1", "rotation 2.1°, scale ×0.987, NCC 0.54, restart spread 0.3 nm"],
   ["High → low (chained)", "14", "product of the two transforms"]],
  [0.2, 0.12, 0.68]));
add(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("5.2 Aligned 2D and 3D outputs")] }));
add(...figPair(FIG + "footprints.png", 1240, 1240, 2.55, REPO + "results/low_frame/mosaic_preview.png", 1815, 649, 5.55,
  "Left: where every high-mag tomogram lies in the medium tomogram (green solid reliable, amber dashed uncertain, red dotted unreliable). Right: all three magnifications in the low-mag frame: low mag alone, medium and high mag pasted in, footprints."));
add(...table("Files.", ["File", "Content"],
  [["transforms.json", "4×4 matrices, high → medium and high → low, in voxel and Å units, with labels"],
   ["aligned/*.mrc", "each high-mag tomogram resampled into the medium frame, and the medium crop in each high-mag frame"],
   ["mosaic.mrc, labels.mrc", "medium slab with all placements pasted in, and which tomogram each voxel came from"],
   ["low_frame/", "low-mag crop with the medium and 14 high-mag tomograms resampled into it, mosaic, transforms"]],
  [0.25, 0.75]));
add(...fig(K + "placement3d.png", 2550, 1088, "The same placements in 3D. Left: each high-mag tomogram as a box inside the medium specimen slab (depth stretched ×3). Right: the depth range each box covers. Boxes that extend past depth 0 hang partly outside the medium volume; the depth of ts_002, ts_005 and ts_010 (one broad depth peak each) is the open question. Animated: docs/figures/kd/anim/rotate3d.mp4 (the slab turning) and depth_sweep.mp4 (a sweep down through ts_003 with the high-mag tomogram pasted in).", 6.3));
add(...fig(K + "orthoslices.png", 2550, 952, "3D check for ts_003: a top cut and two side cuts through the high-mag tomogram (left) and through the medium tomogram resampled with the fitted 3D transform (middle). In the checkerboard (right) membranes run straight across tiles in all three directions, so the depth and tilt fit, not only the 2D position.", 6.3));
add(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("5.3 Quantitative accuracy and reliability")] }));
add(P("Every tomogram gets a label and three numbers (NCC, margin, restart spread). Accuracy is measured two ways: by rerunning the whole pipeline on two independently processed reconstructions of the same data, and on synthetic tomograms where the right answer is known. Both are in Section 6."));

// ---------------------------------------------------------------- 6. results
add(panelNB("6. Benchmark and results"));
const per = [["001", "reliable", "0.46", "19.1", "0.9", "0.6"], ["003", "reliable", "0.42", "17.9", "0.0", "0.4"], ["004", "reliable", "0.36", "18.8", "2.0", "0.8"],
  ["007", "reliable", "0.35", "7.4", "3.7", "1.0"], ["009", "reliable", "0.43", "16.9", "0.0", "1.3"], ["011", "reliable", "0.37", "17.4", "0.0", "1.8"],
  ["012", "reliable", "0.41", "18.8", "0.0", "0.8"], ["013", "reliable", "0.34", "16.1", "0.0", "1.6"], ["015", "reliable", "0.46", "11.4", "3.7", "1.2"],
  ["002", "uncertain", "0.50", "7.1", "4.3", "7.4"], ["005", "uncertain", "0.32", "16.4", "5.1", "10.6"], ["010", "uncertain", "0.37", "17.4", "25.5", "5.9"],
  ["006", "uncertain", "0.11", "5.9", "2.3", "4.1"], ["008", "unreliable", "0.16", "2.8", "6.4", "8.5"]];
add(...table("Per-tomogram results (IsoNet). Cross-reconstruction: worst corner distance to the raw or deconvolved re-run.", ["Tomogram", "Label", "3D NCC", "Margin Δ (z)", "Restart spread (nm)", "Cross-reconstruction (nm)"],
  per, [0.13, 0.15, 0.13, 0.16, 0.2, 0.23], per.map((x) => (x[1] === "reliable" ? GREEN : x[1] === "uncertain" ? AMBER : RED))));
add(...fig(FIG + "poster_crossrec.png", 2532, 972, "How far each placement moves when the whole pipeline is rerun on the raw and the deconvolved reconstructions. Green band: one medium-mag voxel (4 nm).", 7.6));
add(...table("Known-answer benchmark: synthetic tomograms cut from the medium tomogram at known poses, with noise calibrated to match real difficulty, plus tomograms that cannot match.", ["Test set", "n", "Within 4 nm of truth", "Median error", "Labels (rel / unc / unrel)"],
  [["Synthetic, true-pose NCC 0.45", "8", "8 / 8", "0.68 nm", "8 / 0 / 0"], ["Synthetic, true-pose NCC 0.35", "8", "8 / 8", "1.02 nm", "8 / 0 / 0"],
   ["Synthetic, true-pose NCC 0.25", "8", "7 / 8", "1.28 nm", "6 / 1 / 1"], [[b("All synthetic")], [b("24")], [b("23 / 24")], [b("0.84 nm")], [b("22 / 1 / 1")]],
   ["Null: mirrored or rotated 90° (cannot match)", "28", "n/a", "n/a", "0 / 0 / 28"]],
  [0.36, 0.08, 0.18, 0.15, 0.23], [undefined, undefined, undefined, GREEN, GREEN]));
add(...fig(FIG + "benchmark.png", 2210, 782, "Left: true error of the synthetic tomograms, coloured by label: every reliable one is within 2.4 nm. Right: margins of the null tomograms (grey) never reach the 4 z threshold.", 6.4));
add(...table("Why each piece is there: mean margin of the right position (z), 12 placed tomograms.", ["Evidence", "Intensity, whole volume", "Intensity, slab", "Membrane", "MIND", "Intensity + membrane", "All three (final)"],
  [["Margin Δ", "8.7", "12.0", "15.4", "12.6", "17.8", [b("22.6")]]], [0.16, 0.15, 0.12, 0.12, 0.1, 0.17, 0.18]));
add(...fig(K + "depth_posterior.png", 3084, 700, "How sure is each depth: the 3D score along the depth axis as a probability (temperature calibrated on the reliable tomograms, 16/16 covered). ts_001 has one sharp depth. The second peak of ts_005 and ts_010 comes from a different pose of an earlier fit; along the final pose's own depth axis every tomogram has a single peak, broad (12–16 nm) for the uncertain ones.", 7.4));
add(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun("6.1 What was tested, and what was kept")] }));
add(...table("Changes tested against rules fixed beforehand: reliable ≤ 4 nm across reconstructions, ≥ 23/24 synthetic within 4 nm, reliable synthetic error no worse, 28/28 null unreliable.", ["Change", "Labels (rel / unc / unrel)", "Worst reliable, across reconstructions", "Synthetic within 4 nm", "Verdict"],
  [["Previous pipeline (MIND + NGF)", "8 / 4 / 2", "3.8 nm", "23 / 24", "baseline"],
   ["Wedge-aware scoring / multistart", "9–10 / 2–4 / 1–2", "88–92 nm", "23 / 24", "dropped"],
   ["Overhang counted in full", "10 / 3 / 1", "10 nm", "19 / 24", "dropped"],
   [[b("Overhang at half weight")], [b("9 / 3 / 2")], [b("3.8 nm")], [b("23 / 24")], [b("kept")]],
   ["Depth-profile term", "7 / 5 / 2", "5.3 nm", "22 / 24", "dropped"],
   ["Affine polish (±2% stretch, shear)", "5 / 8 / 1", "5.5 nm", "23 / 24", "dropped"],
   ["Learned CNN in the 2D score", "10 / 3 / 1", "53 nm", "23 / 24", "dropped"],
   [[b("Learned CNN as a label check")], [b("9 / 3 / 2")], [b("3.8 nm")], [b("23 / 24")], [b("kept (label)")]],
   ["Depth round: multi-slab 2.5D search", "10 / 3 / 1", "10.4 nm", "23 / 24", "dropped"],
   ["Depth round: physics transfer (blur + wedge)", "10 / 3 / 1", "8.0 nm", "23 / 24", "dropped"],
   ["Depth round: specimen mask", "9 / 4 / 1", "6.5 nm", "24 / 24", "dropped"],
   ["Depth round: 3D MIND", "8 / 5 / 1", "51 nm", "23 / 24", "dropped"],
   [[b("Depth round: patch-robust NCC")], [b("9 / 4 / 1")], [b("1.8 nm")], [b("23 / 24")], [b("kept (final)")]]],
  [0.3, 0.17, 0.2, 0.15, 0.18], [undefined, RED, RED, GREEN, RED, RED, RED, GREEN, RED, RED, RED, RED, GREEN]));
add(...figPair(K + "hard_benchmark.png", 1793, 760, 3.7, K + "learned_check.png", 1659, 887, 3.1,
  "Left: harder synthetic tests (warped up to 3 voxels, dose-blurred, depth 0–12): 19 of 21 reliable are within 4 nm, the worst 5.8 nm, so under warping the label can be optimistic; two lost cases are labelled unreliable. Right: a learned channel trained with no high-mag data finds the same spot for all 12; it now confirms every reliable label."));


const doc = new Document({
  title: "Multiscale Registration of Electron Tomograms: key documentation",
  creator: "ML4Microscopy Hackathon 3, challenge 1.6",
  styles: {
    default: { document: { run: { font: FONT, size: 20 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: "Cambria", size: 48, bold: true, color: "1F2A36" }, paragraph: { spacing: { before: 0, after: 80 } } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: "Cambria", size: 34, bold: true, color: "1F2A36" }, paragraph: { spacing: { before: 0, after: 60 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: "Cambria", size: 26, bold: true, color: "1F2A36" }, paragraph: { spacing: { before: 200, after: 80 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 22, bold: true, color: "1F2A36" }, paragraph: { spacing: { before: 160, after: 80 }, keepNext: true, outlineLevel: 2 } },
      { id: "Caption", name: "Caption", basedOn: "Normal", next: "Normal", run: { font: FONT, size: 18, color: "4A4F55" }, paragraph: { spacing: { before: 20, after: 120 } } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    { reference: "steps", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840, orientation: D.PageOrientation.LANDSCAPE }, margin: { top: 1080, bottom: 1080, left: 1080, right: 1080 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: "Multiscale registration · key documentation · ", size: 16, color: "5C5C5C" }), new TextRun({ children: [PageNumber.CURRENT], size: 16, color: "5C5C5C" })] })] }) },
    children: body,
  }],
});
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT, "equations:", eqNo, "figures:", figNo, "tables:", tabNo); });
