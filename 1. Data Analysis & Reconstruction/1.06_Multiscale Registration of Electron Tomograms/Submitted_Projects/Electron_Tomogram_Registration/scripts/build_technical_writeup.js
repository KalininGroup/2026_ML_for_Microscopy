const fs = require("fs");
const D = require("docx");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, ImageRun, Table, TableRow, TableCell,
  WidthType, ShadingType, BorderStyle, LevelFormat, Footer, PageNumber, TabStopType, TableOfContents,
  Math: OMath, MathRun, MathFraction, MathSubScript, MathSuperScript, MathSubSuperScript, MathSum, MathRadical,
  MathRoundBrackets, MathSquareBrackets, MathCurlyBrackets, MathFunction,
} = D;

const REPO = "/Users/justin/Desktop/MIC Hackathon/Multiscale Registration for Electron Tomograms/ML4MicroscopyHackathon3/";
const OUT = REPO + "docs/technical_writeup.docx";
const W = 9360; // content width, DXA (Letter, 1" margins)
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
const fig = (path, pxW, pxH, caption, widthIn = 6.5) => {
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
const cell = (t, w, head = false, fill) =>
  new TableCell({
    width: { size: w, type: WidthType.DXA }, borders,
    shading: head ? { fill: "1F2A36", type: ShadingType.CLEAR, color: "auto" } : fill ? { fill, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ children: (Array.isArray(t) ? t : [t]).map((x) => (typeof x === "string" ? new TextRun({ text: x, bold: head, color: head ? "FFFFFF" : undefined, size: 19 }) : x)) })],
  });
const table = (caption, headers, rows, fracs, fills = []) => {
  tabNo += 1;
  const widths = fracs.map((f) => Math.round(f * W));
  widths[widths.length - 1] = W - widths.slice(0, -1).reduce((a, c) => a + c, 0);
  return [
    new Paragraph({ style: "Caption", keepNext: true, children: [b(`Table ${tabNo}. `), new TextRun(caption)] }),
    new Table({
      width: { size: W, type: WidthType.DXA }, columnWidths: widths,
      rows: [new TableRow({ tableHeader: true, children: headers.map((h, k) => cell(h, widths[k], true)) }),
        ...rows.map((row, ri) => new TableRow({ children: row.map((c, k) => cell(c, widths[k], false, fills[ri])) }))],
    }),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
  ];
};
const GREEN = "E2F5E5", AMBER = "FFF3D6", RED = "FBE1E1";

// =====================================================================================
const body = [];
const add = (...x) => body.push(...x.flat());

add(
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Multiscale Registration of Electron Tomograms")] }),
  P([i("Technical write-up · ML4Microscopy Hackathon 3, challenge 1.6 (Rosalind Franklin Institute) · status as of 17 December 2026")]),
  P([b("In one paragraph. "), "We built an automated pipeline that places each of 14 high-magnification cryo-electron tomograms inside one medium-magnification tomogram of the same cells, and the medium-magnification tomogram inside the low-magnification overview. 13 of 14 high-mag tomograms are placed (9 reliable, 4 uncertain); 1 remains an unconfirmed candidate. Every placement carries a reliability label (a reliable one must also be confirmed by a learned model that never saw high-mag data), and the reliable placements reproduce to within 0.4–1.8 nm, under half a 4 nm medium-mag voxel, when the whole pipeline is rerun on independently processed reconstructions. The final version adds two structure-only evidence terms: MIND in the 2D search and normalised gradient fields (NGF) in the 3D objective; NGF roughly halved the disagreement between reconstructions. The 3D score counts the part of a box that hangs outside the medium volume as half a mismatch, and scores NCC patch by patch (a 4 × 4 grid, weighted by structure) so that one featureless or damaged region cannot dominate. Of twelve changes tested against rules fixed beforehand, only these two passed; patch NCC cut the worst reliable disagreement between reconstructions from 3.8 to 1.8 nm. On a ground-truth benchmark of 24 synthetic tomograms at known poses, all 22 labelled reliable lie within 2.33 nm of the truth, and 28 tomograms that cannot match are all labelled unreliable. On 24 harder synthetic tomograms (warped, blurred, shallow) 19 of the 21 labelled reliable are within 4 nm, but two are 4.1 and 5.8 nm off: under warping the label can be optimistic by about 1.5 voxels."]),
  new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }),
);

// 1 ---------------------------------------------------------------------------------
add(H1("1. The problem"));
add(P("Cryo-electron tomography (cryo-ET) reconstructs a 3D image of a frozen cell from a series of 2D projections taken while the specimen is tilted. Microscopists image the same sample at several magnifications: a low-magnification overview to navigate, a medium-magnification tomogram of a region of interest, and many high-magnification tomograms that resolve molecular detail. Each acquisition has its own coordinate frame. The task is to recover the geometric transform that maps each tomogram into the frame of the next-lower magnification, so that high-resolution detail can be interpreted in its cellular context."));
add(P([b("Formally, "), "for each high-mag tomogram ", im([sub("V", "h,i")]), " we seek a 4×4 affine matrix ", im([sub("M", "i")]), " such that the medium-mag tomogram sampled through ", im([sub("M", "i")]), " matches ", im([sub("V", "h,i")]), " once both are brought to the same resolution:"]));
add(eq([sub("V", "m"), par([sub("M", "i"), r("p")]), r(" ≈ "), sub("G", "σ"), r(" ∗ "), sub("V", "h,i"), par("p")]));
add(P(["for every voxel p of ", im([sub("V", "h,i")]), ", where the Gaussian ", im([sub("G", "σ")]), " blurs the high-mag volume to the medium-mag resolution."]));
add(P("Medium ↔ high is the priority; low ↔ medium is secondary. The challenge asks for three outputs:"));
add(bullet([b("Automated registration"), " with no manual landmarks."]));
add(bullet([b("Aligned outputs"), " in 2D and 3D (transforms, resampled volumes, overlays)."]));
add(bullet([b("A quantitative assessment"), " of accuracy and reliability for every registration."]));
add(H2("Why it is hard"));
add(bullet([b("Large scale change. "), "Voxels differ by 3.6× (11 Å vs 40 Å); a high-mag tomogram covers only about 150 × 150 medium-mag pixels."]));
add(bullet([b("Thin specimen. "), "The cell occupies roughly z 0–40 of the 150-slice medium tomogram; the rest is empty ice or noise, which dilutes whole-volume correlation."]));
add(bullet([b("Missing wedge. "), "Each tomogram lacks a wedge of Fourier space (Section 8.1), so features are elongated along z, differently at each magnification."]));
add(bullet([b("Repetitive texture. "), "Membranes and vesicles look alike across the cell, so a wrong position can score almost as well as the right one."]));
add(bullet([b("No ground truth. "), "There are no fiducial markers, and the archives we could use contain no stage-position metadata to start from."]));

// 2 ---------------------------------------------------------------------------------
add(H1("2. Data provided"));
add(P("The organisers provided cryo-ET data of murine cells on Zenodo (community vcc01, licence CC-BY-4.0). Each magnification is available as three reconstructions of the same tilt series."));
add(table("Tomograms by magnification.", ["Magnification", "Count", "Voxel size", "Shape (z × y × x)", "Field of view (x, y)", "Thickness"],
  [["Low", "1 (ts_016)", "140 Å", "982 × 1004 × 1004", "14.1 µm", "13.7 µm (mostly empty)"],
   ["Medium", "1 (ts_014)", "40 Å", "150 × 1122 × 1122", "4.5 µm", "0.6 µm"],
   ["High", "14 (ts_001–013, 015)", "11 Å", "68 × 552 × 552", "0.61 µm", "75 nm"]],
  [0.14, 0.17, 0.11, 0.2, 0.18, 0.2]));
add(table("Reconstruction types (same tilt series, independent processing).", ["Type", "What it is", "Used for"],
  [["Raw", "Standard reconstruction from the tilt series (Warp).", "Accuracy check (re-run)"],
   ["Deconvolved", "Raw reconstruction with a CTF-deconvolution filter: higher contrast, same geometry.", "Accuracy check (re-run)"],
   ["IsoNet (iteration 30)", "Deep-learning correction of the missing wedge plus denoising.", "Main pipeline"]],
  [0.2, 0.55, 0.25]));
add(table("Zenodo archives.", ["Record", "Content", "Size", "How we used it"],
  [["24986409", "IsoNet, high mag (.tar.zst)", "41.1 GB", "Streamed; stopped after the needed files (first 7.3 GB)"],
   ["24981332", "IsoNet, medium mag (.tar.zst)", "23.2 GB", "Streamed; first 1.9 GB"],
   ["24980867", "IsoNet, low mag (.tar.zst)", "37.7 GB", "Streamed on a CI runner, up to 40 GB"],
   ["24967910", "Warp, all magnifications (.tar.xz)", "116.7 GB", "Not used (too large for the available disks)"]],
  [0.14, 0.3, 0.12, 0.44]));
add(P([b("Practical constraints. "), "The laptop had about 13 GB free, so archives were never stored whole: a streaming reader decompresses on the fly and keeps only the tomograms needed (about 5 GB). The IsoNet archives contain no .mdoc/.xml metadata, so the search starts from no prior position."]));

// 3 ---------------------------------------------------------------------------------
add(H1("3. Data and evidence used for assessment"));
add(P("There is no ground-truth transform, so accuracy and reliability are assessed from five independent sources. Each answers a different question."));
add(table("Assessment evidence.", ["Evidence", "Question it answers", "How"],
  [["Synthetic pairs", "Does the algorithm recover a known transform?", "Volumes warped by known rotations (37°, 120°, 211°), tilts and shifts; unit tests check recovery."],
   ["Cross-reconstruction re-runs", "Is the placement reproducible (precision)?", "Whole pipeline re-run on raw and on deconvolved reconstructions; compare with IsoNet by corner distance (Eq. 14)."],
   ["Internal confidence", "Is this particular answer unique and stable?", "Final 3D NCC, margin over the runner-up position, spread of perturbed restarts."],
   ["Visual checks", "Does it look right to a person?", "Per-tomogram overlays; mosaic with high-mag tomograms pasted in, checked for continuous membranes across seams."],
   ["Leave-one-out", "Are learned quantities free of circularity?", "Shared geometry and the learned CNN are estimated without the tomogram being evaluated."]],
  [0.2, 0.3, 0.5]));
add(P([b("Organiser metric. "), "The starter code scores alignments with SSIM (Eq. 33). We compute it for every result but do not use it for decisions: for high ↔ medium it is low everywhere (0.07–0.25), and in the first free fit it ranked a clearly wrong placement highest."]));
add(P([b("Limit. "), "Consistency across reconstructions measures precision. A systematic error shared by all three reconstructions (for example a common distortion) would not show up; only independent fiducials could reveal it. The ground-truth benchmark (Sections 4.14 and 7.6) measures true error on synthetic tomograms instead."]));

// 4 ---------------------------------------------------------------------------------
add(H1("4. Methods"));
add(P("The pipeline answers two questions in turn: where is the tomogram (a global 2D search that cannot get stuck), then exactly how is it placed (a local 3D refinement). Prior knowledge shared across tomograms, several kinds of image evidence and a global layout rule make the first question easier. Figure 1 (Section 5) shows the whole flow."));

add(H2("4.1 Transform model and conventions"));
add(P("All coordinates are voxel indices in (z, y, x) order. The transform is a scipy-style pull matrix: it maps a high-mag voxel to the position it occupies in the lower-mag volume."));
add(eq([sub("x", "l"), r(" = A "), sub("x", "h"), r(" + t,    "), r("M = "), sq([r("A  t ;  "), sup("0", "T"), r("  1")])]));
add(P("The linear part combines a scale, three rotations and an optional handedness flip F:"));
add(eq([r("A = "), sub("s", "0"), r(" ρ "), sub("R", "z"), par("θ"), sub("R", "y"), par(sub("φ", "y")), sub("R", "x"), par(sub("φ", "x")), r(" F,    "), sub("s", "0"), r(" = "), frac(sub("v", "h"), sub("v", "l")), r(" = "), frac("11 Å", "40 Å"), r(" = 0.275")]));
add(P(["Here θ is the in-plane rotation, ", im([sub("φ", "y")]), " and ", im([sub("φ", "x")]), " are tilts, and ρ is the relative scale correction (fitted, about 1.035), parameterised as ", im([r("ρ = "), sup("e", [r("κ/100")])]), " so that κ is a percentage change. An in-plane rotation acts on (y, x) as"]));
add(eq([r("y′ = y cos θ − x sin θ,    x′ = y sin θ + x cos θ")]));
add(P("Converting to physical units (Å) uses the diagonal voxel-size matrices of the two volumes:"));
add(eq([sub("M", "Å"), r(" = "), sub("D", "l"), r(" M "), sup(sub("D", "h"), "−1"), r(",    D = diag"), par([sub("v", "z"), r(", "), sub("v", "y"), r(", "), sub("v", "x"), r(", 1")])]));

add(H2("4.2 Pre-processing"));
add(P([b("Resampling. "), "The high-mag volume is blurred and resampled onto a grid s times coarser. The Gaussian blur prevents aliasing (Section 8.3):"]));
add(eq([sub("σ", "aa"), r(" = "), frac([frac("1", "s"), r(" − 1")], "2"), r("")]));
add(P("in voxels of the high-mag grid."));
add(P([b("Band-pass filtering. "), "A difference of Gaussians keeps structure between the two scales and removes slow intensity gradients:"]));
add(eq([sub("f", "bp"), r(" = "), sub("G", sub("σ", "1")), r(" ∗ f − "), sub("G", sub("σ", "2")), r(" ∗ f")]));
add(P([b("Slab projection. "), "For the 2D search the medium volume is summed only over the slices that contain specimen, which raises contrast (Table 8 shows the effect):"]));
add(eq([r("P"), par("y, x"), r(" = "), sum("z = 0", "50", [r("V"), par("z, y, x")])]));

add(H2("4.3 Exhaustive 2D search: masked NCC with the FFT"));
add(P("The projected high-mag template t (a disc of n pixels, mask m) is rotated through a range of angles. For each angle the normalised cross-correlation with the medium image f is computed at every position u at once:"));
add(eq([r("NCC"), par("u"), r(" = "), frac([sum("p", null, [r("m"), par("p"), r(" "), r("t̃"), par("p"), r(" f"), par("u + p")])], [r("‖t̃‖ "), sqrt([sub("S", "2"), par("u"), r(" − "), frac(sup(sub("S", "1"), "2"), "n")])])]));
add(P(["where ", im([r("t̃")]), " is the template made zero-mean inside the mask, and the local sums are"]));
add(eq([sub("S", "1"), par("u"), r(" = "), sum("p", null, [r("m"), par("p"), r(" f"), par("u + p")]), r(",    "), sub("S", "2"), par("u"), r(" = "), sum("p", null, [r("m"), par("p"), r(" "), sup("f", "2"), par("u + p")])]));
add(P("All three sums are correlations, so the convolution theorem (Section 8.2) evaluates each in O(N log N) for all N positions, rather than O(N n). The free fit scans 0–360° in 2° steps; the joint fit scans ±3° around the shared angle. Two diagnostics describe how unique the peak is:"));
add(eq([r("PSR = "), frac([sub("c", "max"), r(" − "), sub("μ", "side")], sub("σ", "side")), r(",    angle contrast = "), sub("c", "max"), r(" − "), op("max", "|α − α*| > 10°", sub("c", "max"))]));
add(P("PSR (peak-to-sidelobe ratio) compares the best score with the rest of the map, excluding a window around the peak; angle contrast compares it with the best score found at angles more than 10° away."));

add(H2("4.4 3D refinement"));
add(P("Starting from the 2D answer (after a sweep over depth z), the full 3D transform is refined by maximising an objective J between the resampled template T and the medium volume sampled through the current transform. J is NCC alone in the earlier versions and NCC plus NGF in the final one (Section 4.12, Eq. 28):"));
add(eq([sup("x", "*"), r(" = "), op("arg max", "x", [r("J"), par([sub("V", "m"), par([r("A"), par("x"), par("p − c"), r(" + t"), par("x")]), r(", T"), par("p")])])]));
add(eq([r("x = "), par([r("θ, "), sub("φ", "y"), r(", "), sub("φ", "x"), r(", Δz, Δy, Δx, κ")])]));
add(P("c is the template centre. The 7 parameters are optimised with Powell's derivative-free method (Section 8.5) within bounds. If less than 60% of the template falls inside the medium volume, the score is set below any real correlation, so the optimiser is pushed back inside. Several fits sit exactly at this limit; a depth scan of every fitted pose (scripts/depth_scan.py) shows why. The final pipeline therefore counts the overhanging part at half weight (Section 4.15); the variants tested are in Section 7.7."));

add(H2("4.5 Stability from perturbed restarts"));
add(P("To measure precision for each tomogram, the refinement is restarted from perturbed starting points (rotation ±3°, tilts ±2°, shifts ±2 voxels, scale ±2%). Two transforms are compared by the largest displacement of the eight corners of the template box:"));
add(eq([r("d"), par([sub("M", "1"), r(", "), sub("M", "2")]), r(" = "), op("max", "k = 1…8", [r("‖"), sub("M", "1"), sub("c", "k"), r(" − "), sub("M", "2"), sub("c", "k"), r("‖")])]));
add(eq([r("stability = "), op("median", "r", [r("d"), par([sup("M", "*"), r(", "), sub("M", "r")])])]));
add(P("A corner distance is a worst-case displacement: it combines translation, rotation and scale errors into one length."));

add(H2("4.6 Joint fit: shared geometry"));
add(P("All high-mag tomograms come from the same session and grid, so their rotation, tilts and scale relative to the medium tomogram should agree. These shared values are estimated from the confident free fits (set C), leaving the tomogram being evaluated out of its own estimate:"));
add(eq([sub("θ", [r("−i")]), r(" = "), op("median", "j ∈ C, j ≠ i", sub("θ", "j"))]));
add(P(["and likewise for ", im([sub("φ", "y")]), ", ", im([sub("φ", "x")]), " and ρ."]));
add(P("From 7 confident fits: θ = 1.07° ± 0.17°, ρ = 1.035 ± 0.003. Each tomogram is then refitted with rotation limited to ±3°, tilts to ±4° and scale to ±1.5% around these values. In intensity mode the six best 2D positions all go to 3D refinement and the best wins. The median is used because it ignores a wrong fit among the inputs (Section 8.6)."));

add(H2("4.7 Multiple kinds of evidence"));
add(P([b("Membrane channel. "), "Membranes appear as thin dark lines. A Sato-type ridge filter (scikit-image) uses the Hessian of the smoothed image at scale σ:"]));
add(eq([sub("H", "σ"), r(" = "), sup("σ", "2"), r(" "), sq([sub("f", "yy"), r("  "), sub("f", "yx"), r(" ;  "), sub("f", "xy"), r("  "), sub("f", "xx")]), r(",    "), sub("λ", "1,2"), r(" = "), frac([sub("f", "yy"), r(" + "), sub("f", "xx")], "2"), r(" ± "), sqrt([sup(par(frac([sub("f", "yy"), r(" − "), sub("f", "xx")], "2")), "2"), r(" + "), sup(sub("f", "xy"), "2")])]));
add(eq([r("R"), par("p"), r(" = "), op("max", "σ ∈ {1, 1.5, 2}", [r("max"), par([sub("λ", "1"), par([r("p ; σ")]), r(", 0")])])]));
add(P(["Across a dark line the intensity curves upwards, so the larger eigenvalue ", im([sub("λ", "1")]), " is strongly positive there and near zero elsewhere. The search (Eq. 9) is run separately on the intensity image, on the ridge image R and on the MIND channels (Section 4.12)."]));
add(P([b("Fusion. "), "Each channel k gives a score map ", im([sub("S", "k"), par("u")]), ". Maps from different channels have different scales, so each is converted to z-scores before averaging:"]));
add(eq([sub("Z", "k"), par("u"), r(" = "), frac([sub("S", "k"), par("u"), r(" − "), sub("μ", "k")], sub("σ", "k")), r(",    "), r("S"), par("u"), r(" = "), frac("1", "K"), sum("k = 1", "K", [sub("Z", "k"), par("u")])]));
add(P([b("Margin. "), "How clearly the winner stands out is measured in the same units, against the best competitor at least one template radius away:"]));
add(eq([r("Δ = S"), par(sub("u", "1")), r(" − "), op("max", "‖u − u₁‖ > r", [r("S"), par("u")])]));
add(P("In fused mode the position is decided by this 2D evidence; the 3D refinement may only polish it by ±3 voxels in y and x. The aim is to keep the position decision on the evidence that separates candidates best (Table 8)."));

add(H2("4.8 Learned channel (Siamese CNN)"));
add(P("A third evidence channel is learned from our own data. Two small convolutional encoders, one for each magnification (8 output channels, width 32, dilations 1, 2, 4, 2), map a 48-pixel high-mag template and a search window to feature maps. Their correlation over the ±32-pixel window of possible offsets gives one logit per offset j:"));
add(eq([sub("ℓ", "j"), r(" = 4 "), sup("e", "log τ"), r(" · z"), par([sub(par([sub("φ", "h"), par("T"), r(" ⋆ "), sub("φ", "l"), par("S")]), "j")]), r(",    "), sub("p", "j"), r(" = "), frac(sup("e", sub("ℓ", "j")), sum("j′", null, sup("e", sub("ℓ", "j′"))))]));
add(eq([r("𝓛 = −log "), sub("p", sup("j", "*"))]));
add(P(["The model is trained with cross-entropy on the true offset ", im([sup("j", "*")]), " (Eq. 22), with random 90° rotations for augmentation, on pairs from the 8 reliable placements (2000 steps). It is evaluated leave-one-out over those 8. A final model trained on all 8 scores the 4 uncertain tomograms and the two unplaced ones, none of which it has seen. Result (Section 7.4): it finds every position, but it does not improve the fusion, so the final pipeline does not use it."]));

add(H2("4.9 Global layout: occupied-area exclusion"));
add(P("A region is not imaged twice at high magnification, because the first exposure damages it. Once a tomogram is placed with confidence, positions u whose footprint (side w) would overlap an occupied footprint centred at o by more than 25% are excluded:"));
add(eq([r("overlap"), par("u"), r(" = "), r("max"), par([r("0, 1 − "), frac([r("|"), sub("u", "y"), r(" − "), sub("o", "y"), r("|")], "w")]), r(" · max"), par([r("0, 1 − "), frac([r("|"), sub("u", "x"), r(" − "), sub("o", "x"), r("|")], "w")]), r(" > 0.25 ⇒ excluded")]));

add(H2("4.10 Reliability labels"));
add(table("Reliability criteria. A label of reliable needs the first three and the learned check; uncertain needs two of the first three (or all three with the learned check failing); otherwise unreliable.", ["Criterion", "Threshold", "Meaning"],
  [["Final 3D NCC", "≥ 0.2", "the volumes genuinely correlate"],
   ["Margin over runner-up", "≥ 4.0 z (fused) or ≥ 0.03 NCC (intensity)", "the position is unique"],
   ["Restart stability (Eq. 15)", "median ≤ 1 low-mag voxel (4 nm)", "the precise placement is reproducible"],
   ["Learned check (7.4)", "best learned 2D peak ≤ 4 low-mag voxels (16 nm) from the placed box", "a model that never saw high-mag data confirms the position"]],
  [0.27, 0.38, 0.35]));
add(P([i("Note: "), "the 4.0 z threshold was chosen after seeing the data. Placed tomograms have margins of 7.4–22.7 z, and the weakest candidate (ts_008) has 2.1."]));
add(P([b("Learned check. "), "The learned channel v2 (Section 7.4) scores the floor plan on its own, with the fit's angles, flip and slab, and its best peak is compared with the placed box centre. It never moves a placement: it can only turn reliable into uncertain. It needs torch; without it run_joint_fit.py warns and labels with the first three criteria (--no-learned-check). The rule for adopting it was fixed before the test (Section 7.4)."]));

add(H2("4.11 Medium → low and chaining"));
add(P("The medium tomogram is placed in the low-mag tomogram with the same free pipeline (0–360° in 2° steps). High-mag tomograms are then placed in the low-mag frame by composing the two transforms:"));
add(eq([sub("M", "h→l"), r(" = "), sub("M", "m→l"), r(" "), sub("M", "h→m")]));

add(H2("4.12 Structure-only evidence: MIND (2D) and NGF (3D)"));
add(P([b("MIND. "), "The modality independent neighbourhood descriptor (Heinrich et al. 2012) describes each pixel by how similar its neighbourhood is to the neighbourhoods a short step away. It ignores brightness and contrast and keeps local structure. With patch distances D for the four offsets r ∈ {(0, ±2), (±2, 0)}:"]));
add(eq([r("D"), par("p, r"), r(" = "), sub("G", "σ"), r(" ∗ "), sup(par([r("f"), par("p"), r(" − f"), par("p + r")]), "2"), r(",    V"), par("p"), r(" = "), frac("1", "4"), sum("r", null, [r("D"), par("p, r")])]));
add(eq([r("MIND"), par("p, r"), r(" = exp"), par([r("−"), frac([r("D"), par("p, r")], [r("V"), par("p")])])]));
add(P("Each of the 4 channels is normalised by its maximum over r and then standardised. The masked NCC search (Eq. 9) runs on every channel, the 4 maps are averaged into one MIND map, and that map joins intensity and membrane in the fusion (Eq. 19)."));
add(P([b("NGF. "), "Normalised gradient fields (Haber and Modersitzki 2006) compare the direction of edges in the two volumes, whatever their contrast:"]));
add(eq([r("NGF = "), op("mean", "p", frac(sup(par([r("∇v · ∇t")]), "2"), [par([sup(r("|∇v|"), "2"), r(" + "), sup(sub("ε", "v"), "2")]), par([sup(r("|∇t|"), "2"), r(" + "), sup(sub("ε", "t"), "2")])]))]));
add(P(["v is the medium volume sampled through the current transform and t the template; ", im([sup("ε", "2")]), " = 0.5 · mean |∇|² for each volume, which stops noise gradients from counting. The term is 1 where all edges are parallel. In raw units it separates poses only weakly (0.124 at the match against about 0.10 off target), so NCC and NGF are put on a common scale before they are added:"]));
add(eq([r("J = "), par("1 − w"), r(" "), sub("z", "NCC"), r(" + w "), sub("z", "NGF"), r(",    "), sub("z", "k"), r(" = "), frac([sub("s", "k"), r(" − "), sub("μ", "k")], sub("σ", "k")), r(",    w = 0.5")]));
add(P(["The mean ", im([sub("μ", "k")]), " and spread ", im([sub("σ", "k")]), " of each term come from 16 deliberately wrong poses of the same tomogram (in-plane shifts of 6–20 voxels), recomputed at each smoothing level. The reported NCC is always plain NCC, so the reliability thresholds keep their meaning."]));

add(H2("4.13 Outputs"));
add(bullet("4×4 matrices in voxel units and in Å, in both zyx and xyz order, with labels and footprint boxes (transforms.json)."));
add(bullet("Each high-mag tomogram resampled into the medium frame, and the medium volume resampled onto each high-mag grid (MRC)."));
add(bullet("A mosaic volume with all reliable and uncertain tomograms pasted in, and a label volume recording which tomogram fills each voxel."));
add(bullet("Per-tomogram overlay figures and a summary figure."));
add(bullet("The medium tomogram and all 14 high-mag tomograms in the low-mag frame (chained transforms, Eq. 24), on a crop of the low volume, with a three-level mosaic (results/low_frame)."));

add(H2("4.14 Ground-truth benchmark and null test"));
add(P("The real data have no ground truth, so two test sets with a known answer were made (make_benchmark.py) and run through the final pipeline unchanged."));
add(P([b("Synthetic tomograms. "), "Each one is the deconvolved medium tomogram sampled on the 11 Å high-mag grid at a known pose. The pose is drawn from the shared geometry and its spread, at a random position and at a depth within the range of the real placements. To resemble real high-mag data:"]));
add(bullet("Fine detail is added. On a real high-mag tomogram, 28% of the variance lies at scales the medium grid can see, so the synthetic volume keeps that split."));
add(bullet("Independent noise is added at 1 and 3 medium voxels. This is the noise that the two volumes would not share."));
add(bullet("A ±60° missing wedge about y is applied."));
add(P("The noise level is bisected per tomogram so that the NCC at the true pose equals a target of 0.45, 0.35 or 0.25 (8 tomograms each), which brackets the real placements (0.34–0.49). The first attempt used a fixed noise level and gave true-pose NCCs of 0.78–0.90, far easier than the real data, which is why the level is calibrated. The fit aligns against the IsoNet medium tomogram, so the source and the target do not share their noise exactly. The true error is the corner distance between the fitted and the true transform:"));
add(eq([sub("e", "true"), r(" = d"), par([sub("M", "fit"), r(", "), sub("M", "true")])]));
add(P([b("Null set. "), "Every real high-mag tomogram is mirrored in x, and also rotated by 90° in-plane. The fit neither mirrors nor searches more than ±3° from the shared angle, so these 28 tomograms cannot match anywhere. Their margins show how large Δ gets by chance."]));

add(H2("4.15 Box overhang at half weight"));
add(P(["A box may hang partly above or below the medium volume. Left out of the score, that part cannot count against a pose, which favours shallow boxes sticking out of the top; counted as no match in full, it breaks synthetic tests whose true box really does overhang. The final pipeline weights it by λ = 0.5. With ", im([sub("E", "in")]), " and ", im([sub("E", "out")]), " the template energy inside and outside the volume and f the fraction of the box inside, NCC becomes ", im([r("NCC · "), sqrt(frac(sub("E", "in"), [sub("E", "in"), r(" + λ "), sub("E", "out")]))]), " and NGF becomes ", im([r("NGF · "), frac("f", [r("f + λ"), par("1 − f")])]), " (λ = 1: full penalty; λ = 0: the previous pipeline). The same weighting is used in the depth sweep, the refinement and the calibration of Eq. 28 (run_joint_fit.py --outside-weight, default 0.5)."]));

add(H2("4.16 Patch-robust NCC (final)"));
add(P(["One NCC over the whole box lets a single large, featureless or damaged region (ice, a carbon edge, a reconstruction artefact) pull the depth. The final 3D objective instead splits the box into a 4 × 4 grid of in-plane patches, each the full depth of the box, and averages their NCCs with weights ", im([sub("w", "k"), r(" = min"), par([sub("σ", "k"), r("²"), r(", 2 · median "), sub("σ", "j"), r("²")])]), " normalised to sum to one, where ", im([sub("σ", "k"), r("²")]), " is the high-mag template variance in patch k. Patches less than half inside the medium volume are skipped. The objective becomes"]));
add(eq([r("J = ½ "), sub("z", "NCC,patch"), r(" + ½ "), sub("z", "NGF")]));
add(P("with the same z-scoring, overhang weighting and stability restarts as before (run_joint_fit.py --patch-ncc, now the default; --no-patch-ncc gives the previous pipeline). It was one of five depth variants run together (Section 7.9) and the only one to pass every adoption rule."));

// 5 ---------------------------------------------------------------------------------
add(H1("5. Pipeline figures"));
add(P([b("In one sentence: 2D finds where on the floor plan, 3D finds which floor. "), "Think of the medium tomogram as a building and each high-mag tomogram as one small room. Both are flattened into top-down pictures (Eq. 3) and the room is searched for on the floor plan with the FFT (Section 4.3), giving x, y and the in-plane angle; no depth is chosen there. The 3D step (Section 4.4) holds that spot, sweeps the box through depth, then refines all 7 parameters and checks the answer."]));
add(fig(REPO + "docs/figures/kd/architecture.png", 2720, 1462, "The pipeline. Orange: 2D search on top-down images (FFT). Blue: the shared geometry learned across tomograms. Grey: 3D depth scan, Powell refinement and stability checks. Green: the reliability label. Purple: the learned (ML) check, which must confirm every reliable placement (Section 4.10). Every output is made from the one 3D transform."));
add(fig(REPO + "docs/figures/chain.png", 1590, 440, "Chaining magnifications (Eq. 24). High → medium uses the joint fit; medium → low uses a free fit.", 5.5));
add(fig(REPO + "docs/figures/zoom.png", 2498, 740, "The registration problem on real data (ts_003). Left: medium-mag slab with the placed footprint. Middle: that square enlarged. Right: the high-mag tomogram of the same area; the curved membrane appears in both."));
add(fig(REPO + "docs/figures/search.png", 1998, 902, "Step 2 (Eq. 9): fused score for every possible position of ts_003 at the shared angle. One peak stands out clearly."));
add(fig(REPO + "docs/figures/membrane.png", 1713, 831, "The membrane channel (Eq. 17–18) keeps the thin dark lines that make positions distinguishable.", 5.2));

// 6 ---------------------------------------------------------------------------------
add(H1("6. Where we are"));
add(table("Status of each component.", ["Component", "Status", "Notes"],
  [["Data streaming (early stop)", "Done", "All 44 tomograms in ~28 min, reading 7.3 GB of 72 GB"],
   ["Free fit (Sections 4.2–4.5)", "Done", "Unit tests on synthetic data pass"],
   ["Joint fit (4.6)", "Done", "From 9/14 consistent with the free fit to 12/14 placed"],
   ["Membrane channel and fusion (4.7)", "Done", "Used for the final result"],
   ["Occupied-area exclusion (4.9)", "Done", "No effect on this dataset; kept as a safeguard"],
   ["Raw / deconvolved re-runs", "Done", "Basis of the accuracy estimate"],
   ["Medium → low (4.11)", "Done", "NCC 0.54, restart spread 0.3 nm"],
   ["3D export and mosaic (4.13)", "Done", "2.2 GB of MRC files"],
   ["MIND and NGF (4.12)", "Done", "Adopted: same placements from MIND, NGF halves cross-reconstruction disagreement"],
   ["Summary figure, README, overview deck", "Done", "In the repository"],
   ["Learned channel (4.8)", "Done", "Finds all 12 positions held out; no gain in fusion, so not used"],
   ["Learned channel v2, no high-mag training data (7.4)", "Done", "Same spot for all 12, mean margin 23.2 z alone. In the fused score: not adopted (ts_009 moves 53 nm)"],
   ["Learned check in the label (4.10, 7.4)", "Adopted", "Confirms 14/14 real on all reconstructions and 24/24 synthetic, 0/28 null; no label changes"],
   ["Clean-copy check", "Done", "Fresh clone on GitHub Actions (Python 3.13, README install with torch): 27/27 tests pass; ts_003 and ts_012 reproduced exactly (0.000 nm) with the same labels and learned check (clean-copy.yml, final pipeline)"],
   ["Ground-truth benchmark and null test (4.14)", "Done", "22/22 reliable within 2.4 nm of the truth; 28/28 null tomograms unreliable"],
   ["Low-mag frame export (4.13)", "Done", "Medium and 14 high-mag tomograms in the low frame, mosaic"],
   ["3D figures and animations", "Done", "Placement view, orthogonal cuts, rotating view and depth sweep (docs/figures/kd/)"],
   ["Wedge-aware scoring, multistart (7.7)", "Tested", "Not adopted: they hide a real depth ambiguity"],
   ["Depth scan and outside penalty in full (7.7)", "Tested", "Not adopted: benchmark 23/24 → 19/24"],
   ["Overhang at half weight (4.15, 7.7)", "Adopted", "Passed every check; ts_001 becomes reliable (9 / 3 / 2)"],
   ["Patch-robust NCC (4.16, 7.9)", "Adopted", "Passed every check; worst reliable cross-reconstruction 3.8 → 1.8 nm; ts_006 becomes uncertain (9 / 4 / 1)"],
   ["Multi-slab, physics transfer, 3D MIND, specimen mask, joint reconstructions (7.9)", "Tested", "Not adopted: each fails a rule (Table 15)"],
   ["Depth-profile term, affine polish (7.7)", "Tested", "Not adopted: both worse; removed from the code"],
   ["Harder benchmark (7.6), depth posterior (7.8)", "Done", "Patch NCC: 19 of 21 reliable within 4 nm under warp and blur (worst 5.8 nm); depth probabilities per tomogram"],
   ["Label checks for warped cases (7.10)", "Tested", "Not adopted: patch agreement and calibrated error bars both fail the fixed rules"],
   ["ts_008; depth of the 4 uncertain", "Open", "ts_008 candidate only (NCC 0.16); uncertain ones have a broad depth peak (Section 7.8)"],
   ["Presentation slides", "Done", "17 slides plus 4 backups, with the 3D videos"]],
  [0.36, 0.13, 0.51],
  [GREEN, GREEN, GREEN, GREEN, GREEN, GREEN, GREEN, GREEN, GREEN, GREEN, GREEN, GREEN, GREEN, GREEN, GREEN, GREEN, GREEN, AMBER, AMBER, GREEN, AMBER, GREEN, RED, GREEN]));
add(P([b("Compute. "), "Everything except the first learned channel runs on CPU, on GitHub Actions runners and Kaggle notebooks; the joint fit takes about 3–5 minutes per tomogram (about 8 with the overhang term). GPU was used only for the first learned channel: 63 minutes on a Kaggle GPU, against a budget of 3 hours. Learned channel v2 trained on a CPU runner (3.8 h)."]));

// 7 ---------------------------------------------------------------------------------
add(H1("7. Benchmark results"));
add(H2("7.1 Synthetic recovery"));
add(P("On synthetic pairs with known transforms (rotations 37°, 120° and 211° with tilts and shifts), the free pipeline recovers the transform to about 0.1 low-mag voxel (about 0.4 nm at 40 Å). The test suite also checks the constrained fit, the shared-parameter estimate, the export line-up, the occupied-area exclusion, and the MIND and NGF terms, the partial overhang weight and the learned check; all 18 tests pass."));
add(P([b("Clean-copy check. "), "To confirm that someone else can reproduce the work, the repository was cloned fresh from GitHub and installed into a new Python 3.13 environment. All 27 tests pass (2.7 min). The documented joint-fit command reproduces the committed placements of ts_003 and ts_012 exactly (0.000 nm), with the same labels, NCC (0.423 and 0.407) and learned-check distance (1.72 and 0.97 voxels), on a GitHub Actions CPU runner (clean-copy.yml). The export command writes the transforms and both resampled volumes. The check was run on the final pipeline (patch-robust NCC, overhang at half weight, learned check in the label; run 50118710772)."]));
add(H2("7.2 Effect of each idea"));
add(table("Outcome on the 14 high-mag tomograms by method version.", ["Version", "Result", "Comment"],
  [["Free fit (each tomogram alone)", "7 confident, 3 unstable, 4 wrong angle", "Wrong fits had angles of 82–303° and NCC ≤ 0.27"],
   ["Joint fit, intensity evidence", "8 reliable, 4 uncertain, 2 unreliable", "Rescued ts_002 and ts_007"],
   ["Joint fit, fused evidence", "8 reliable, 4 uncertain, 2 unreliable", "Positions within 12 nm of the intensity fit, except ts_005 (moved 56 nm)"],
   ["+ MIND in the fusion", "unchanged", "Same placements (0.0 nm); joint-fit margin 14.9 → 15.4 z"],
   ["+ NGF in the 3D objective", "8 reliable, 4 uncertain, 2 unreliable", "Placements move 2–71 nm; reconstructions agree about twice as well (Table 10)"],
   ["+ overhang at half weight", "9 reliable, 3 uncertain, 2 unreliable", "ts_001 becomes reliable; ts_005 and ts_010 move deeper (Section 7.7)"],
   [[b("+ patch-robust NCC (final)")], [b("9 reliable, 4 uncertain, 1 unreliable")], "Reliable placements move ≤ 1.3 nm and agree across reconstructions to 0.4–1.8 nm; ts_006 placed (uncertain)"],
   ["+ occupied-area exclusion", "unchanged", "ts_006 and ts_008 unaffected"]],
  [0.33, 0.33, 0.34]));
add(table("Evidence comparison on the 12 placed tomograms: mean margin Δ (Eq. 20) in z units, from the 2D comparison script (competitors more than 20 px away). Every channel finds the same position for all 12. In the full joint fit, whose margin excludes one template radius, adding MIND moves the mean only from 14.9 to 15.4 z.", ["Evidence channel", "Mean margin (z)"],
  [["Intensity, whole volume", "8.7"], ["Intensity, specimen slab", "12.0"], ["Membrane, specimen slab", "15.4"], ["MIND, specimen slab", "12.6"], ["Intensity + membrane", "17.8"], [[b("Intensity + membrane + MIND (final)")], [b("22.6")]], ["Learned (Siamese CNN), held out", "6.6"], ["Fused + learned", "17.5"]],
  [0.6, 0.4]));
add(H2("7.3 Per-tomogram results (final: intensity + membrane + MIND, patch NCC + NGF, overhang at half weight)"));
const per = [
  ["001", "reliable", "0.46", "19.1", "0.9", "0.6"], ["003", "reliable", "0.42", "17.9", "0.0", "0.4"], ["004", "reliable", "0.36", "18.8", "2.0", "0.8"],
  ["007", "reliable", "0.35", "7.4", "3.7", "1.0"], ["009", "reliable", "0.43", "16.9", "0.0", "1.3"], ["011", "reliable", "0.37", "17.4", "0.0", "1.8"],
  ["012", "reliable", "0.41", "18.8", "0.0", "0.8"], ["013", "reliable", "0.34", "16.1", "0.0", "1.6"], ["015", "reliable", "0.46", "11.4", "3.7", "1.2"],
  ["002", "uncertain", "0.50", "7.1", "4.3", "7.4"], ["005", "uncertain", "0.32", "16.4", "5.1", "10.6"], ["010", "uncertain", "0.37", "17.4", "25.5", "5.9"],
  ["006", "uncertain", "0.11", "5.9", "2.3", "4.1"], ["008", "unreliable", "0.16", "2.8", "6.4", "8.5"]];
add(table("Per-tomogram results. Cross-reconstruction is the worst corner distance (Eq. 14) between the IsoNet result and the raw or deconvolved re-run.", ["Tomogram", "Label", "3D NCC", "Margin Δ (z)", "Restart spread (nm)", "Cross-reconstruction (nm)"],
  per, [0.13, 0.15, 0.13, 0.16, 0.2, 0.23], per.map((x) => (x[1] === "reliable" ? GREEN : x[1] === "uncertain" ? AMBER : RED))));
add(P([b("Reading the table. "), "Reliable placements reproduce to 0.4–1.8 nm across reconstructions (median 1.0 nm), all under half a medium-mag voxel. ts_002, ts_005 and ts_010 are clear on margin and NCC but fail the restart-stability test (4.3–25.5 nm), and their reconstructions disagree more (5.9–10.6 nm), so the label tracks real error. ts_006 is now stable (2.3 nm) and agrees across reconstructions (4.1 nm) but its 3D match is weak (NCC 0.11, below 0.2), so it is uncertain. ts_008 (NCC 0.16, margin 2.8 z) is a candidate only. For the uncertain ones the in-plane position is the same in every reconstruction; what is loose is the depth, which has one broad peak (Section 7.8)."]));
add(table("Effect of NGF on agreement between reconstructions: worst cross-reconstruction corner distance (nm), median and maximum per label group. Before the overhang term; labels on IsoNet are 8 / 4 / 2 in both versions.", ["Group", "NCC only: median", "NCC only: max", "NCC + NGF: median", "NCC + NGF: max"],
  [["Reliable (8)", "3.3", "6.9", "1.6", "3.8"], ["Uncertain (4)", "37.4", "60.8", "8.9", "26.9"], ["Unreliable (2)", "51.5", "69.2", "34.2", "58.7"]],
  [0.24, 0.19, 0.19, 0.19, 0.19], [GREEN, AMBER, RED]));
add(fig(REPO + "docs/figures/poster_ngf_effect.png", 2578, 1010, "Worst cross-reconstruction shift per tomogram before (NCC only) and after (NCC + NGF). The green band is one medium-mag voxel (4 nm). With NGF the raw re-run labels 7 / 6 / 1 and the deconvolved re-run 8 / 5 / 1."));
add(fig(REPO + "results/final_summary_figure.png", 1864, 1142, "Summary. A: footprints in the medium tomogram, by label. B: agreement across reconstructions (log scale; shaded band = one medium-mag voxel). C: all three magnifications in the low-mag frame."));
add(fig(REPO + "results/joint_final_isonet/aligned/mosaic_preview.png", 1540, 814, "Mosaic of the medium slab with the 13 placed high-mag tomograms pasted in (right: pasted regions outlined). Membranes continue across the seams."));
add(fig(REPO + "docs/figures/kd/placement3d.png", 2550, 1088, "The placements in 3D. Left: each high-mag tomogram as a box in the medium specimen slab (depth stretched ×3). Right: the depth range of each box; boxes past depth 0 hang partly outside the medium volume. Animated: docs/figures/kd/anim/rotate3d.mp4."));
add(fig(REPO + "docs/figures/kd/orthoslices.png", 2550, 952, "3D check for ts_003: top cut and two side cuts through the high-mag tomogram, the medium tomogram resampled with the fitted transform, and a checkerboard of the two. Membranes cross the tiles in all three directions. Animated sweep through depth: docs/figures/kd/anim/depth_sweep.mp4."));
add(H2("7.4 Learned channel"));
add(P("Run separately on a Kaggle GPU (63 minutes). In this run, reference positions come from the intensity joint fit, so the classical numbers differ slightly from Table 8. Every channel finds the reference position (within 4 pixels) for all 12 placed tomograms."));
const lrn = [["003", "14.7", "17.3", "12.3", "19.7", "21.0"], ["004", "11.0", "19.9", "7.7", "20.1", "20.5"], ["007", "6.2", "8.0", "3.8", "9.9", "9.9"], ["009", "14.2", "16.9", "3.9", "19.4", "17.5"],
  ["011", "16.9", "19.0", "5.7", "21.6", "18.9"], ["012", "15.4", "20.4", "7.9", "22.7", "22.0"], ["013", "13.7", "17.2", "7.0", "19.7", "18.9"], ["015", "5.6", "9.2", "5.9", "9.7", "10.7"],
  ["001*", "15.9", "17.3", "10.9", "22.2", "22.6"], ["002*", "3.9", "7.4", "0.8", "8.9", "9.7"], ["005*", "12.7", "18.0", "7.5", "19.8", "19.3"], ["010*", "14.2", "14.5", "6.2", "19.7", "19.1"],
  [[b("Mean")], [b("12.0")], [b("15.4")], [b("6.6")], [b("17.8")], [b("17.5")]]];
add(table("Margin Δ (z) per channel. The 8 reliable tomograms were evaluated leave-one-out; * = uncertain, scored by the final model, which never saw them.", ["Tomogram", "Intensity", "Membrane", "Learned", "Fused (classical)", "Fused + learned"],
  lrn, [0.16, 0.14, 0.14, 0.14, 0.21, 0.21]));
add(P([b("Reading the table. "), "The learned channel always finds the right position, but by a smaller margin than the classical channels. Adding it to the fusion leaves the mean unchanged (17.5 vs 17.8). With only 8 training tomograms the network memorises them (training accuracy 1.00), which limits how far it can generalise. For ts_006 every channel, the learned one included, picks (y 960, x 145). For ts_008 the learned channel agrees with membrane and fused evidence at (268, 132), while intensity alone picks (318, 633). The learned margins at these candidates are only about 1 z, so this is weak independent support, not confirmation."]));
add(P([b("Version 2: no high-mag training data. "), "The fix for memorising 8 tomograms is to train on something else. Version 2 (learned_channel.py --synthetic-source) trains on the medium tomogram against a second reconstruction of itself (deconvolved instead of IsoNet), plus three blurred or noisier copies standing in for a high-mag projection: 3000 steps, 3.8 h on a CPU runner. No high-mag tomogram is used, so all 14 are test data. It finds the same spot for all 12 placed tomograms, with a mean margin of 23.2 z alone and 26.7 z fused with intensity and membrane, against 17.8 z for those two. It helps most where they are weakest (ts_002: 8.9 → 15.5 z; ts_015: 9.7 → 28.3 z). For ts_006 and ts_008 its top peak is their current candidate position, with a score of about 16.5 z against about 5 z for the next spot. "]));
add(P([b("In the fused 2D score (not adopted). "), "Added as a fourth channel (learned-fusion.yml; on the benchmark two half-image models, so that no synthetic case is scored by a model that saw its region), it raises every margin by 3–5 z and matches the final pipeline on the benchmark (23/24 within 4 nm, largest reliable error 2.37 nm, 28/28 null unreliable; labels 10 / 3 / 1). It fails the cross-reconstruction rule: ts_009 stays reliable while its placements move 52.8 nm apart, because on the raw and deconvolved data the learned channel pulls it to a spot with a worse 3D match (NCC 0.37 against 0.43 raw, 0.27 against 0.35 deconvolved). The shared geometry is unchanged, so the shift comes from the 2D score alone."]));
add(P([b("As a reliability check (adopted). "), "Used instead as a condition on the label (Section 4.10; learned_check.py, learned-check.yml), the learned model must put its own best peak within 4 low-mag voxels of the placed box. The rule was fixed before the run: no real reliable tomogram that agrees across reconstructions may be demoted, and at most one correct reliable synthetic case. Nothing was demoted: the learned peak is 0.6–2.5 voxels from the placement for all 14 tomograms on all three reconstructions, and 0.7 voxels (median; at most 1.9) for all 24 synthetic ones. For the 28 null tomograms it is 108 voxels or more away (median 539), so none is confirmed: a placement with no real match would be caught. Its limit is a look-alike spot that fools both. The one synthetic miss (261 nm off, labelled unreliable anyway) is also the learned model's best peak."]));
add(fig(REPO + "docs/figures/kd/learned_check.png", 1659, 887, "Learned channel v2 (trained without high-mag data): 2D margin per placed tomogram, against intensity + membrane, and all three fused.", 5.6));
add(H2("7.5 Medium → low"));
add(table("Medium-mag tomogram placed in the low-mag tomogram.", ["Rotation", "Relative scale", "3D NCC", "PSR", "Angle contrast", "Restart spread", "Organiser SSIM"],
  [["2.1°", "0.987", "0.544", "14.1", "0.45", "0.02 voxels (0.29 nm)", "0.49"]], [0.12, 0.14, 0.11, 0.09, 0.15, 0.24, 0.15]));
add(fig(REPO + "results/low_frame/mosaic_preview.png", 1815, 649, "All three magnifications in the low-mag frame, sampled along the specimen plane (the medium tomogram sits about 3° tilted in the low frame). Left: low mag alone. Middle: medium pasted in, high mag on top. Right: footprints: medium (blue), reliable (green) and uncertain (amber) high mag."));

add(H2("7.6 Ground-truth benchmark and null test"));
add(table("Synthetic tomograms with a known pose, by difficulty (true-pose NCC), final pipeline.", ["True-pose NCC", "Within 4 nm", "Median true error (nm)", "Labels (rel / unc / unrel)"],
  [["0.45", "8 / 8", "0.68", "8 / 0 / 0"], ["0.35", "8 / 8", "1.02", "8 / 0 / 0"], ["0.25", "7 / 8", "1.28", "6 / 1 / 1"], [[b("All")], [b("23 / 24")], [b("0.84")], [b("22 / 1 / 1")]]],
  [0.22, 0.2, 0.28, 0.3]));
add(P([b("Reading the table. "), "All 22 tomograms labelled reliable are within 2.33 nm of the truth (median 0.82 nm; 2.37 nm before patch NCC, 2.44 nm before the overhang term). The uncertain one (1.6 nm off) has a margin of 3.9 z, just under the threshold. The only miss (236 nm) is the one labelled unreliable; its fitted NCC is 0.05. In the null set all 28 are labelled unreliable. Their margins have a median of 0.2 z and a maximum of 1.4 z, against the threshold of 4 z, and their NCC is at most 0.12. So the threshold, which was chosen after seeing the data, sits well above anything a non-matching tomogram reached. The real ts_006 (5.9 z) and ts_008 (2.8 z) beat every null margin, so their 2D candidates are probably real; only their 3D match is too weak. The synthetic set is easier than the real data. Apart from the one miss, none shows the restart spread of the real uncertain tomograms, so the benchmark tests the reliable regime well and the uncertain one only weakly; the harder set below targets that gap."]));
add(fig(REPO + "docs/figures/benchmark.png", 2210, 782, "Left: true error of the 24 synthetic tomograms (log scale), by difficulty and coloured by the label the pipeline gave. Right: margin Δ of the 28 null tomograms (grey) and of the correctly placed synthetic ones (blue); dashed line = the 4 z threshold."));
add(P([b("Harder benchmark. "), "To probe the cases that are uncertain on the real data, 24 more synthetic tomograms (make_benchmark.py --distort 3 --dose 1.5 --z-range 0 12) add a smooth displacement field of up to 3 voxels (Gaussian-smoothed noise, σ 30 voxels), a dose-like blur with a ±15% smooth contrast drift, and shallow depths, z 0–12, where the real uncertain ones sit. With the final pipeline (patch NCC), 21 are labelled reliable, median 1.7 nm from the truth; 19 are within 4 nm, but two are 4.1 and 5.8 nm off. One is uncertain (6.3 nm) and two are lost (65 and 549 nm) and labelled unreliable. Before patch NCC the same set gave 19 reliable, all within 3.0 nm, and 5 uncertain, 4 of them 13–29 nm off. Patch NCC places three of those hard cases much better (21 → 6.3, 13.5 → 5.8, 21 → 4.1 nm) but labels two of them reliable, and loses one that was right (1.4 → 549 nm): smaller patches follow local warping more than the whole-box score. It was kept because it is clearly better on the real data and the standard benchmark, but under warping the reliable label can be optimistic by up to about 1.5 voxels. Two label checks meant to catch these cases were tested and failed (Section 7.10)."]));
add(fig(REPO + "docs/figures/kd/hard_benchmark.png", 1793, 760, "Harder synthetic tests (warped, blurred, shallow): true error by label and difficulty.", 5.6));

add(H2("7.7 Variants tested: wedge-aware scoring, multistart, overhang penalties, depth profile, affine polish"));
add(P("Two further options were implemented and run on all three reconstructions and on the benchmark. Wedge-aware scoring compares the volumes only on the Fourier region that a ±55° tilt series about y measures. Measured on the data, the tilt axis is y, and the power falls off past 50–60° at both magnifications. Multistart starts Powell 6 times per candidate, and its stability restarts run the same coarse-to-fine schedule as the fit."));
add(table("Variants compared. Cross-reconstruction: the worst corner distance among tomograms labelled reliable on IsoNet.", ["Variant", "IsoNet labels", "Worst cross-reconstruction, reliable", "Synthetic within 4 nm", "Minutes per tomogram"],
  [["Previous (MIND + NGF)", "8 / 4 / 2", "3.8 nm", "23 / 24", "3.7"], ["+ wedge", "9 / 3 / 2", "92 nm", "23 / 24", "6.3"], ["+ multistart", "9 / 4 / 1", "88 nm", "23 / 24", "10.6"], ["+ wedge + multistart", "10 / 2 / 2", "89 nm", "23 / 24", "15.0"], ["+ overhang in full", "10 / 3 / 1", "10 nm", "19 / 24", "7.0"],
   ["+ overhang at weight 0.25", "9 / 3 / 2", "10 nm", "23 / 24", "5.6"], ["+ overhang at weight 0.5 (kept)", "9 / 3 / 2", "3.8 nm", "23 / 24", "7.7"], ["+ depth profile", "7 / 5 / 2", "5.3 nm", "22 / 24", "6.6"], ["+ affine polish ±2%", "5 / 8 / 1", "5.5 nm", "23 / 24", "14.8"], ["+ learned channel in the 2D score (7.4)", "10 / 3 / 1", "53 nm", "23 / 24", "6.3"]],
  [0.26, 0.16, 0.24, 0.17, 0.17], [undefined, RED, RED, RED, RED, RED, GREEN, RED, RED, RED]));
add(P([b("Reading the table. "), "Both options make the restarts agree, so more tomograms pass as reliable, and neither changes the benchmark. But ts_010, and ts_005 with the wedge option, are then labelled reliable while their IsoNet and deconvolved placements are 55–90 nm apart. In every variant and every reconstruction the in-plane position agrees within one voxel; what flips is the depth, between about 2–7 and about 18–19 medium voxels. That is a genuine two-depth ambiguity. The current pipeline reports it as uncertain, and the options would hide it, so they stay off by default."]));
add(P([b("Outside penalty. "), "Because the 3D score uses only voxels inside the medium volume, a box may hang up to 40% outside it. A depth scan of every fitted pose (scripts/depth_scan.py) showed several fits at exactly that limit, and that scoring the outside part as no match keeps all 8 reliable depths and picks one depth for ts_005 in all three reconstructions. Run as a full option (--outside-penalty), it failed the adoption tests set beforehand: the benchmark fell from 23/24 to 19/24 within 4 nm and the largest reliable error rose from 2.4 to 4.8 nm, because the 4 newly missed synthetic boxes truly overhang the volume by 1–5 voxels; and ts_005 was labelled reliable while still moving 10 nm between reconstructions. Null tests stayed 28/28 unreliable, so the full penalty was not adopted."]));
add(P([b("Overhang at half weight (adopted). "), "Counting the overhang with weight λ (Section 4.15) was then run at λ = 0.25 and 0.5 on all three reconstructions and the full benchmark, judged by the same rules: reliable tomograms agree across reconstructions to ≤ 4 nm, ≥ 23/24 synthetic within 4 nm, the largest synthetic error among reliable no worse than before (2.44 nm), all 28 null tomograms unreliable. λ = 0.25 failed the first rule (10 nm). λ = 0.5 passed all four: ts_001 becomes reliable (restarts agree to 1.1 nm instead of 11 nm, reconstructions to 1.2 nm instead of 6.1 nm), the reliable maximum is 3.8 nm, the benchmark stays 23/24 with the largest reliable error 2.37 nm, and the null set stays 28/28 unreliable. The costs: it is about twice as slow; ts_005 and ts_010, still uncertain, now differ more between reconstructions (10 and 45 nm); and ts_007 and ts_015 stay reliable with restarts agreeing to 3.4–3.7 nm instead of 0.6–1.6 nm."]));
add(P([b("Depth profile and affine polish (not adopted). "), "The depth-profile term added the correlation of the per-slice structure profile (standard deviation by depth, z-scored against depth-shifted poses) to the 3D objective: 7 / 5 / 2, 22/24 synthetic, largest reliable synthetic error 4.95 nm. The affine polish let the last refinement fit two stretches and three shears within ±2%: 5 / 8 / 1, because the extra freedom made restarts disagree. Both were removed from the code."]));

add(H2("7.8 Depth posterior"));
add(P(["The depth scan holds each fitted box's position and angles and scores it along the depth axis. Turned into probabilities, ", im([r("p"), par("z"), r(" ∝ exp"), par([frac([r("J"), par("z"), r(" − max J")], "T")])]), ". The temperature T is not guessed: it is the smallest value for which the 90% interval on IsoNet contains the raw and deconvolved depths of the reliable tomograms (16/16; T = 1 with the overhang ignored, T = 4 with it counted in full). ts_001 has one sharp depth (98% within 8 nm of the fit). A rescan of the final fits with the overhang at half weight (T = 0.5) gives one depth mode for every tomogram (probability ≥ 0.88). Earlier curves showed second peaks for ts_005 and ts_010, but those came from alternative in-plane poses, not from the depth of the chosen pose. What separates the uncertain tomograms is a broad peak: their 90% interval is 12–16 nm wide against 4–8 nm for reliable ones. The figure shows the earlier scans of the previous fits, which bracket the final objective rather than reproduce it."]));
add(fig(REPO + "docs/figures/kd/depth_posterior.png", 3084, 700, "p(depth) for a reliable reference (ts_003), the newly reliable ts_001 and the three uncertain tomograms. Grey: box overhang ignored; orange: counted in full. Markers: depth the final fit chose on each reconstruction."));

add(H2("7.9 Second round: the depth"));
add(P("With x and y agreeing to about 3 nm everywhere, the remaining disagreement between reconstructions is in depth. Five ideas aimed at it were run together on GitHub Actions on all three reconstructions and the full benchmark (depth-ideas.yml), and judged by the same four rules as before: reliable cross-reconstruction ≤ 4 nm, ≥ 23/24 synthetic within 4 nm, largest reliable synthetic error no worse than before (2.37 nm), all 28 null tomograms unreliable."));
add(table("Depth variants. Cross-reconstruction: worst corner distance among tomograms labelled reliable on IsoNet.", ["Variant", "IsoNet labels", "Worst cross-reconstruction, reliable", "Synthetic within 4 nm", "Largest reliable synthetic error", "Minutes per tomogram"],
  [["Multi-slab 2.5D search", "10 / 3 / 1", "10.4 nm", "23 / 24", "2.37 nm", "6.3"], ["Physics transfer (blur + missing cone)", "10 / 3 / 1", "8.0 nm", "23 / 24", "3.37 nm", "6.9"], ["3D MIND in the objective", "8 / 5 / 1", "50.8 nm", "23 / 24", "3.53 nm", "22.2"], ["Specimen mask", "9 / 4 / 1", "6.5 nm", "24 / 24", "2.96 nm", "9.6"], [[b("Patch-robust NCC (final)")], [b("9 / 4 / 1")], [b("1.8 nm")], [b("23 / 24")], [b("2.33 nm")], "6.1"]],
  [0.27, 0.13, 0.17, 0.14, 0.16, 0.13], [RED, RED, RED, RED, GREEN]));
add(P([b("Reading the table. "), "Every variant keeps the in-plane positions; they differ in depth. Only patch NCC passed all four rules. The physics fit itself is informative: the medium tomogram matches the high-mag one after a blur of about 0.6 voxels in-plane and in depth and a missing cone of ±70–80°, so the two reconstructions differ less than expected and a transfer model gains little. Fitting the three reconstructions jointly (one pose scored on all three) made every uncertain tomogram stable (ts_005: 4.5 → 0.2 nm; ts_010: 23 → 0 nm) and gave 11 / 2 / 1, but it removes the independence of the cross-reconstruction check and has no multi-reconstruction benchmark, so it is not adopted. Listings of the challenge archives (8–14 GB read of each) showed reconstructions and IsoNet files only, no tilt series, so a projection-domain fit is not possible with the released data."]));

add(H2("7.10 Label checks for warped cases (tested, not adopted)"));
add(P("The harder benchmark shows that a placement can be stable over restarts and still be biased when the specimen is warped. The patch-agreement check (patch_check.py; patch-check.yml) holds the fitted pose and finds, for each of the 4 × 4 patches, the local 3D shift (within ±3 medium voxels, sub-voxel) that maximises that patch's NCC. If the box is right and not warped, all patches agree; the disagreement is the weighted RMS of the patch shifts about their mean. Like the learned check it can only demote reliable to uncertain. A smoke test before the run showed that per-patch depth is noisy (ts_003, which reproduces to 0.4 nm, has 5.4 nm depth disagreement), so three rules were fixed before the benchmark run: total disagreement ≤ 4 nm; in-plane disagreement ≤ 4 nm; total disagreement ≤ the 95th percentile of the standard benchmark's correctly placed reliable cases. A rule is adopted only if no reliable case on the harder benchmark stays more than 4 nm off, at most one correct reliable case on the standard benchmark is demoted, and no reliable IsoNet tomogram is demoted."));
add(P([b("Result: patch agreement fails. "), "On real data the patches disagree by 5–10 nm, mostly in depth, even for tomograms that reproduce to 0.4 nm across reconstructions; on synthetic data by 0.8–3.2 nm. The 5.8 nm hard case shows 6.2 nm and would be caught, but the 4.1 nm case shows only 2.0 nm. Every variant misses that case, and the total-disagreement rules demote 8 or 9 of the 9 reliable IsoNet tomograms (the in-plane rule only ts_001, at 4.01 nm). ts_008, which has no real match, has the lowest disagreement (2.6 nm), because 15 of its 16 patches hit the edge of the search together: agreement alone is not evidence."]));
add(P([b("Calibrated error bars (approach 3) fail too. "), "A Laplace approximation turns the curvature of the 3D score around the fit (central differences in all 7 pose parameters) into a 90% error bar on the box corners; its temperature was calibrated so that the bar covers the true error of 90% of the standard benchmark (T = 0.073; 20 of 23 covered). It does not track the true error (correlation about −0.2 on both benchmarks), gives the two warped hard cases narrow bars (2.1 and 1.4 nm), and would demote 5 of the 9 reliable IsoNet tomograms (bars 5–8 nm although they reproduce to 0.1–0.4 nm). Curvature measures how repeatable a fit is, not whether it is biased, which is the same blind spot as the restart test. Both checks also show that the synthetic benchmark is cleaner than the real data, so thresholds calibrated on it do not carry over. Neither check is used; results/patch_check and results/uncertainty."]));

// 8 ---------------------------------------------------------------------------------
add(H1("8. Theoretical background"));
add(H2("8.1 Tomography, the Fourier slice theorem and the missing wedge"));
add(P("A transmission image is, to first order, a projection of the specimen's density along the beam. The Fourier slice theorem states that the 2D Fourier transform of a projection equals a central slice through the 3D Fourier transform of the object, perpendicular to the projection direction:"));
add(eq([sub("ℱ", "2D"), cur([sub("P", "θ")]), par("k"), r(" = "), sub("ℱ", "3D"), cur("V"), par([r("k"), r(" ⊥ "), sub("n", "θ")])]));
add(P("Tilting the specimen through a range of angles fills Fourier space with slices. The stage can tilt only to about ±60°, so a wedge-shaped region of Fourier space is never measured. In real space this missing wedge elongates features along z and suppresses membranes that lie nearly flat. IsoNet tries to fill the wedge with a neural network, which is why we use its reconstructions for the main pipeline and the raw reconstructions only as a check."));
add(H2("8.2 Cross-correlation and the convolution theorem"));
add(P("The Pearson correlation between two images a and b is"));
add(eq([r("NCC"), par("a, b"), r(" = "), frac([sum("p", null, [par([r("a"), par("p"), r(" − "), r("ā")]), par([r("b"), par("p"), r(" − "), r("b̄")])])], [sqrt([sum("p", null, sup(par([r("a"), par("p"), r(" − ā")]), "2")), r(" "), sum("p", null, sup(par([r("b"), par("p"), r(" − b̄")]), "2"))])])]));
add(P(["It is unchanged by any brightness offset and contrast scaling, ", im([r("a → αa + β")]), " with α > 0. Different magnifications and reconstructions have very different intensity scales, which makes this invariance essential. Correlating at every shift is a convolution, which the Fourier transform turns into a product:"]));
add(eq([r("f ⋆ g = "), sup("ℱ", "−1"), cur([r("ℱ"), cur("f"), r(" · "), r("ℱ"), sup(cur("g"), "*")])]));
add(P("This costs O(N log N) for all N shifts instead of O(Nn) for an n-pixel template, which is what makes exhaustive search over the whole 1122 × 1122 image and many angles affordable."));
add(H2("8.3 Sampling and anti-aliasing"));
add(P("Resampling an image to a coarser grid without first removing detail finer than the new pixel creates false patterns (aliasing). By the Nyquist criterion, a grid of spacing Δ represents frequencies only up to 1/(2Δ). Gaussian smoothing with the σ of Eq. 6 before resampling suppresses the frequencies the coarser grid cannot represent."));
add(H2("8.4 Hessian ridge detection"));
add(P("Near a line-like feature the image is curved strongly across the line and barely along it. The eigenvalues of the Hessian (Eq. 17) measure these two curvatures: one large and one near zero indicates a ridge. Scaling by σ² makes responses comparable across smoothing scales, and taking the maximum over scales detects membranes of different apparent thickness."));
add(H2("8.5 Powell's method"));
add(P("Powell's method minimises a function without derivatives by repeated line searches along a set of directions, updating the directions as it goes. It suits our objective, which is evaluated by interpolating a volume and is not smooth enough for reliable gradients. Being a local method, it relies on the 2D search for a starting point inside the right basin."));
add(H2("8.6 Robust statistics: median and z-scores"));
add(P("The median of a set is unaffected by a minority of arbitrarily wrong values (breakdown point 50%), unlike the mean. This is why the shared geometry (Eq. 16) is a median: one wrong free fit cannot shift it. Z-scores (Eq. 19) express each evidence map in units of its own spread, so maps with different dynamic ranges can be averaged and margins compared across channels."));
add(H2("8.7 Siamese networks and cross-entropy over positions"));
add(P("A Siamese tracker (SiamFC) learns feature extractors such that the correlation of template features with search features peaks at the true position. Treating the correlation map as logits over positions and minimising cross-entropy (Eqs. 21–22) trains the network to make the true peak stand out from every competitor. That is the same property the margin Δ measures."));
add(H2("8.8 Structural similarity (organiser metric)"));
add(eq([r("SSIM"), par("a, b"), r(" = "), frac([par([r("2"), sub("μ", "a"), sub("μ", "b"), r(" + "), sub("C", "1")]), par([r("2"), sub("σ", "ab"), r(" + "), sub("C", "2")])], [par([sup(sub("μ", "a"), "2"), r(" + "), sup(sub("μ", "b"), "2"), r(" + "), sub("C", "1")]), par([sup(sub("σ", "a"), "2"), r(" + "), sup(sub("σ", "b"), "2"), r(" + "), sub("C", "2")])])]));
add(P("SSIM combines local mean, contrast and structure terms. When the two images differ in resolution and noise, as high-mag and medium-mag images do, the contrast and structure terms stay low even at the correct placement. This explains why SSIM is uninformative here while NCC on band-passed images is not."));
add(H2("8.9 Notation"));
add(table("Symbols.", ["Symbol", "Meaning"],
  [[[im([sub("V", "h"), r(", "), sub("V", "m"), r(", "), sub("V", "l")])], "high-, medium-, low-mag volumes"],
   [[im("M, A, t")], "4×4 transform, its linear part and translation"],
   [[im([sub("s", "0"), r(", ρ, κ")])], "voxel-size ratio, relative scale correction, its percentage parameter"],
   [[im([r("θ, "), sub("φ", "y"), r(", "), sub("φ", "x")])], "in-plane rotation and tilts"],
   [[im("t̃, m, n")], "zero-mean template, disc mask, number of mask pixels"],
   [[im([sub("S", "k"), r(", "), sub("Z", "k"), r(", S")])], "channel score map, its z-score, fused score"],
   [[im("Δ")], "margin of the best position over the runner-up"],
   [[im([r("d"), par([sub("M", "1"), r(", "), sub("M", "2")])])], "corner distance between two transforms"],
   [[im("C")], "set of confident free fits"],
   [[im([r("MIND, NGF, J")])], "self-similarity descriptor, gradient-direction agreement, combined 3D objective"],
   [[im([sub("e", "true"), r(", "), sub("M", "true")])], "true error and true transform of a synthetic tomogram (benchmark)"]],
  [0.3, 0.7]));

body.pop();
body.push(new Paragraph({ spacing: { before: 0, after: 0, line: 20 }, children: [new TextRun({ text: "", size: 2 })] }));

// =====================================================================================
const doc = new Document({
  title: "Multiscale Registration of Electron Tomograms: technical write-up",
  creator: "ML4Microscopy Hackathon 3, challenge 1.6",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: "Cambria", size: 44, bold: true, color: "1F2A36" }, paragraph: { spacing: { before: 0, after: 120 } } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: "Cambria", size: 32, bold: true, color: "1F2A36" }, paragraph: { spacing: { before: 360, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: "Cambria", size: 26, bold: true, color: "1F2A36" }, paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 22, bold: true, color: "1F2A36" }, paragraph: { spacing: { before: 160, after: 80 }, keepNext: true, outlineLevel: 2 } },
      { id: "Caption", name: "Caption", basedOn: "Normal", next: "Normal", run: { font: FONT, size: 19, color: "4A4F55" }, paragraph: { spacing: { before: 40, after: 160 } } },
    ],
  },
  numbering: { config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } },
      { level: 1, format: LevelFormat.BULLET, text: "–", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1080, hanging: 270 } } } }] },
    { reference: "steps", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: "5C5C5C" })] })] }) },
    children: body,
  }],
});

Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(OUT, buf); console.log("wrote", OUT, "equations:", eqNo, "figures:", figNo, "tables:", tabNo); });
