/**
 * Build Graphene_force_field.pptx from scratch using pptxgenjs + applyTheme.
 *
 * Polished v2: every content slide title sits cleanly on 1 left-aligned line (24pt Cambria),
 * every body text box uses valign: "top", zero text overlaps or mid-word wraps.
 */

const path = require("path");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require(
  "/home/Ubuntu/.claude/skills/synced/31be8ceb-4209-4aad-91e0-8ad9154682e9_f2b15a74-3c8b-4c55-83d7-c3d603c52de1/pptx/scripts/apply_theme.js"
);

const ROOT = "/home/Ubuntu/2026_ML_for_Microscopy/2. Physics Discovery/2.2 Graphen Force-Field Discovery";
const FIGS = path.join(ROOT, "results", "figures");
const OUT_PPTX = path.join(ROOT, "Graphene_force_field.pptx");

const THEME = {
  name: "GraphiteMicroscopy",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1A2026",      // Deep carbon graphite (primary text)
    lt1: "FFFFFF",      // Clean white canvas
    dk2: "1E2933",      // Dark charcoal-slate (sandwich dark slides)
    lt2: "F1F5F8",      // Subtle cool mist card fill
    accent1: "0D7C7B",  // Microscope teal (dominant accent)
    accent2: "D97706",  // Silicon amber
    accent3: "15803D",  // Validated emerald (MACE / DFT)
    accent4: "C0392B",  // Brick red (noise trap / failed rungs)
    accent5: "526577",  // Muted slate (captions / secondary text)
    accent6: "1E40AF",  // Deep indigo (Tersoff / analytical curves)
    hlink: "0D7C7B",
    folHlink: "526577",
  },
};

function cardShadow() {
  return {
    type: "outer",
    color: "000000",
    blur: 6,
    offset: 2,
    angle: 90,
    opacity: 0.08,
  };
}

function addCard(slide, pres, C, { x, y, w, h, fill, borderColor, radius = 0.08, shadow = true, name = "Card" }) {
  const opts = {
    x,
    y,
    w,
    h,
    fill: { color: fill || C.background2 },
    rectRadius: radius,
    objectName: name,
  };
  opts.line = borderColor ? { color: borderColor, width: 0.9 } : { color: "DCE4EB", width: 0.6 };
  if (shadow) opts.shadow = cardShadow();
  slide.addShape(pres.ShapeType.roundRect, opts);
}

function addBadge(slide, pres, C, { x, y, size = 0.36, label, fill, textColor }) {
  slide.addShape(pres.ShapeType.ellipse, {
    x,
    y,
    w: size,
    h: size,
    fill: { color: fill || C.accent1 },
    line: { width: 0 },
    objectName: `Badge_${label}`,
  });
  slide.addText(String(label), {
    x,
    y,
    w: size,
    h: size,
    fontSize: 12.5,
    bold: true,
    color: textColor || C.background1,
    align: "center",
    valign: "middle",
    margin: 0,
    isTextBox: true,
    objectName: `BadgeText_${label}`,
  });
}

function addImageFit(slide, filePath, { x, y, maxW, maxH, aspect, name = "Figure" }) {
  let w = maxW;
  let h = w / aspect;
  if (h > maxH) {
    h = maxH;
    w = h * aspect;
  }
  const cx = x + (maxW - w) / 2;
  const cy = y + (maxH - h) / 2;
  slide.addImage({
    path: filePath,
    x: cx,
    y: cy,
    w,
    h,
    objectName: name,
  });
}

function addSlideHeader(slide, C, tag, title, dark = false) {
  slide.addText(tag, {
    placeholder: "sectionTag",
    align: "left",
    valign: "top",
  });
  slide.addText(title, {
    placeholder: "slideHeading",
    align: "left",
    valign: "top",
    fontFace: THEME.headFontFace,
    fontSize: dark ? 22 : 21.5,
    bold: true,
    color: dark ? C.background1 : C.text1,
  });
}

async function build() {
  const pres = new pptxgen();
  pres.layout = "LAYOUT_WIDE"; // 13.333" x 7.5"
  pres.author = "Challenge 2.2 Team";
  pres.subject = "Graphene Force-Field Discovery from Atomic-Resolution STEM";
  pres.title = "Graphene Force-Field Discovery";
  pres.theme = {
    headFontFace: THEME.headFontFace,
    bodyFontFace: THEME.bodyFontFace,
  };

  const C = pres.SchemeColor;

  // --- Structured Slide Layouts ---
  // Note: using type: "body" for slideHeading avoids PowerPoint's 44pt centered master titleStyle override.
  pres.defineSlideMaster({
    title: "DARK_TITLE",
    background: { color: C.text2 },
    objects: [],
  });

  pres.defineSlideMaster({
    title: "CONTENT_LIGHT",
    background: { color: C.background1 },
    objects: [
      {
        placeholder: {
          options: {
            name: "sectionTag",
            type: "body",
            x: 0.55,
            y: 0.24,
            w: 10.5,
            h: 0.24,
            fontSize: 10.5,
            bold: true,
            charSpacing: 1.4,
            color: C.accent1,
            align: "left",
            valign: "top",
            margin: 0,
          },
          text: "SECTION",
        },
      },
      {
        placeholder: {
          options: {
            name: "slideHeading",
            type: "body",
            x: 0.55,
            y: 0.5,
            w: 12.23,
            h: 0.54,
            fontSize: 23,
            bold: true,
            color: C.text1,
            align: "left",
            valign: "top",
            margin: 0,
          },
          text: "Slide Heading",
        },
      },
      {
        text: {
          text: "Challenge 2.2  ·  Graphene Force-Field Discovery (HAADF-STEM + DFT + MLFF)",
          options: {
            x: 0.55,
            y: 7.12,
            w: 9.5,
            h: 0.26,
            fontSize: 9.5,
            color: C.accent5,
            align: "left",
            valign: "middle",
            margin: 0,
          },
        },
      },
    ],
    slideNumber: {
      x: 12.0,
      y: 7.12,
      w: 0.8,
      h: 0.26,
      fontSize: 9.5,
      color: C.accent5,
      align: "right",
    },
  });

  pres.defineSlideMaster({
    title: "DARK_SUMMARY",
    background: { color: C.text2 },
    objects: [
      {
        placeholder: {
          options: {
            name: "sectionTag",
            type: "body",
            x: 0.6,
            y: 0.28,
            w: 10.5,
            h: 0.24,
            fontSize: 10.5,
            bold: true,
            charSpacing: 1.4,
            color: C.accent2,
            align: "left",
            valign: "top",
            margin: 0,
          },
          text: "KEY FINDINGS",
        },
      },
      {
        placeholder: {
          options: {
            name: "slideHeading",
            type: "body",
            x: 0.6,
            y: 0.55,
            w: 12.1,
            h: 0.58,
            fontSize: 25,
            bold: true,
            color: C.background1,
            align: "left",
            valign: "top",
            margin: 0,
          },
          text: "Conclusions",
        },
      },
    ],
    slideNumber: {
      x: 12.0,
      y: 7.12,
      w: 0.8,
      h: 0.26,
      fontSize: 9.5,
      color: C.accent5,
      align: "right",
    },
  });

  // =========================================================================
  // SECTION 1: OVERVIEW (Slide 1 — Dark Title)
  // =========================================================================
  pres.addSection({ title: "Overview" });
  {
    const s = pres.addSlide({ masterName: "DARK_TITLE", sectionTitle: "Overview" });

    // Subtle graphene hexagon motif on upper right
    s.addShape(pres.ShapeType.hexagon, {
      x: 10.25,
      y: 0.65,
      w: 2.2,
      h: 1.9,
      fill: { color: C.accent1, transparency: 82 },
      line: { color: C.accent1, width: 1.5, transparency: 45 },
      objectName: "HexMotif1",
    });
    s.addShape(pres.ShapeType.hexagon, {
      x: 11.15,
      y: 2.2,
      w: 1.8,
      h: 1.56,
      fill: { color: C.accent2, transparency: 85 },
      line: { color: C.accent2, width: 1.5, transparency: 40 },
      objectName: "HexMotif2",
    });
    s.addShape(pres.ShapeType.hexagon, {
      x: 9.75,
      y: 2.35,
      w: 1.65,
      h: 1.42,
      fill: { color: C.background1, transparency: 92 },
      line: { color: C.background1, width: 1.0, transparency: 70 },
      objectName: "HexMotif3",
    });

    s.addText("CHALLENGE 2.2  ·  ML FOR MICROSCOPY (KALININ GROUP)", {
      x: 0.75,
      y: 0.92,
      w: 9.0,
      h: 0.3,
      fontSize: 11.5,
      bold: true,
      charSpacing: 1.8,
      color: C.accent2,
      align: "left",
      valign: "top",
      margin: 0,
      isTextBox: true,
      objectName: "Kicker",
    });

    s.addText("Graphene Force-Field Discovery\nfrom Atomic-Resolution STEM", {
      x: 0.75,
      y: 1.42,
      w: 9.6,
      h: 1.4,
      fontFace: THEME.headFontFace,
      fontSize: 33,
      bold: true,
      color: C.background1,
      align: "left",
      valign: "top",
      margin: 0,
      isTextBox: true,
      objectName: "MainTitle",
    });

    s.addText(
      "From noisy 2D HAADF-STEM movies to clean atomic structures, 100 kV beam-etching physics, a 4-rung potential ladder, and validated C–C & Si–C interaction laws U(r) and F(r)",
      {
        x: 0.75,
        y: 3.06,
        w: 8.8,
        h: 0.95,
        fontSize: 16,
        color: C.background2,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: "Subtitle",
      }
    );

    const kpis = [
      { big: "50 Frames", sub: "27.4 min HAADF-STEM movie\n100 kV · 33.5 s/frame · 8.04 nm FOV", accent: C.accent1 },
      { big: "4-Rung Ladder", sub: "Morse → EAM → Tersoff → MACE\nExpressiveness vs. data identifiability", accent: C.accent2 },
      { big: "PBE + MACE", sub: "Independent 3D validation\nU(r) & F(r) for C–C, 3/2-fold Si–C, Si–Si", accent: C.accent3 },
    ];
    kpis.forEach((k, idx) => {
      const kx = 0.75 + idx * 4.05;
      s.addShape(pres.ShapeType.roundRect, {
        x: kx,
        y: 4.7,
        w: 3.75,
        h: 1.7,
        fill: { color: "283643" },
        line: { color: k.accent, width: 1.2 },
        rectRadius: 0.08,
        objectName: `TitleCard_${idx}`,
      });
      s.addText(k.big, {
        x: kx + 0.22,
        y: 4.88,
        w: 3.3,
        h: 0.45,
        fontSize: 22,
        bold: true,
        color: k.accent,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: `TitleCardBig_${idx}`,
      });
      s.addText(k.sub, {
        x: kx + 0.22,
        y: 5.45,
        w: 3.3,
        h: 0.82,
        fontSize: 12.5,
        color: C.background2,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: `TitleCardSub_${idx}`,
      });
    });

    s.addText("Dataset: Valleti, Ziatdinov, Kalinin, Science Advances 7, eabd5084 (2021)", {
      x: 0.75,
      y: 6.78,
      w: 11.5,
      h: 0.3,
      fontSize: 11,
      italic: true,
      color: C.accent5,
      align: "left",
      valign: "top",
      margin: 0,
      isTextBox: true,
      objectName: "RefLine",
    });

    s.addNotes(
      "Title slide: sets up our end-to-end story from raw 50-frame HAADF-STEM data and noise diagnostics, through atomic reconstruction and 100 kV beam-etching physics, to our progressive 4-rung potential ladder and independently validated U(r) and F(r) interaction laws."
    );
  }

  // =========================================================================
  // SECTION 2: DATA & IMAGING (Slide 2)
  // =========================================================================
  pres.addSection({ title: "Data & Imaging" });
  {
    const s = pres.addSlide({ masterName: "CONTENT_LIGHT", sectionTitle: "Data & Imaging" });
    addSlideHeader(s, C, "1. DATA FORMAT & MICROSCOPY ACQUISITION", "A 50-Frame 100 kV HAADF-STEM Movie of Si-Doped Graphene");

    addCard(s, pres, C, { x: 0.55, y: 1.18, w: 7.75, h: 4.58, fill: C.background1, name: "RawFigCard" });
    addImageFit(s, path.join(FIGS, "slide_raw_stem_0_49.png"), {
      x: 0.65,
      y: 1.28,
      maxW: 7.55,
      maxH: 3.92,
      aspect: 1.956,
      name: "RawStemImg",
    });
    s.addText(
      "Raw HAADF-STEM frames 0 and 49 overlaid with C (blue) and Si (amber) labels. Bright patches are amorphous Si; dark holes are excluded by the detector mask.",
      {
        x: 0.72,
        y: 5.26,
        w: 7.4,
        h: 0.42,
        fontSize: 10.5,
        color: C.accent5,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: "RawFigCap",
      }
    );

    addCard(s, pres, C, { x: 0.55, y: 5.9, w: 7.75, h: 0.98, fill: C.background2, name: "ScopeCard" });
    s.addText(
      [
        { text: "Missing from the raw files:  ", options: { bold: true, color: C.accent4 } },
        {
          text: "No out-of-plane z height (2D projection only), no cross-frame atom IDs, no velocities, and no energies or forces — only (row, col, species) per frame.",
          options: { color: C.text1 },
        },
      ],
      {
        x: 0.75,
        y: 6.04,
        w: 7.35,
        h: 0.74,
        fontSize: 12.8,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: "ScopeText",
      }
    );

    const specs = [
      {
        num: "1",
        head: "Imaging Instrument & Physics",
        color: C.accent1,
        bullets: [
          "Nion UltraSTEM 200 at 100 kV; HAADF Z-contrast (~Z^1.7)",
          "~33.5 s/frame (50 frames = 27.4 min total exposure)",
          "Row-by-row raster scan; ~10^15 thermal cycles averaged/frame",
        ],
      },
      {
        num: "2",
        head: "Provided Array Formats",
        color: C.accent6,
        bullets: [
          "3DStack13-1-exp.npy: (50, 512, 512, 1) float32 movie",
          "3DStack13-1-coord.npy: {0..49 -> (N, 3) [row, col, 0=C/1=Si]}",
          "Frame 0: 2,042 atoms (14 Si) → Frame 49: 1,363 (−33%)",
        ],
      },
      {
        num: "3",
        head: "True Field-of-View Calibration",
        color: C.accent2,
        bullets: [
          "C–C peak at 9.04 px → 0.1571 Å/px (512 px = 8.04 nm FOV)",
          "Matches a 512×512 crop of a 16 nm (1024 px) acquisition",
          "Confirmed by 1st/2nd/3rd honeycomb shells (2.84 / 5.73 / 2.46)",
        ],
      },
    ];

    specs.forEach((sp, i) => {
      const sy = 1.18 + i * 1.94;
      addCard(s, pres, C, { x: 8.55, y: sy, w: 4.23, h: 1.78, fill: C.background2, name: `SpecCard_${i}` });
      addBadge(s, pres, C, { x: 8.72, y: sy + 0.14, size: 0.34, label: sp.num, fill: sp.color });
      s.addText(sp.head, {
        x: 9.16,
        y: sy + 0.17,
        w: 3.48,
        h: 0.3,
        fontSize: 13.5,
        bold: true,
        color: C.text1,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: `SpecHead_${i}`,
      });
      s.addText(
        sp.bullets.map((b, j) => ({
          text: b,
          options: { bullet: true, breakLine: j < sp.bullets.length - 1, paraSpaceAfter: 4 },
        })),
        {
          x: 8.74,
          y: sy + 0.56,
          w: 3.88,
          h: 1.14,
          fontSize: 11.4,
          color: C.text1,
          align: "left",
          valign: "top",
          margin: 0,
          isTextBox: true,
          objectName: `SpecBody_${i}`,
        }
      );
    });

    s.addNotes(
      "Slide 2 explains the exact input files, Nion UltraSTEM 200 100 kV acquisition physics, why the 512x512 crop corresponds to 8.04 nm rather than 16 nm (0.1571 A/px verified from the honeycomb shells), and what is missing (no z, no atom IDs, no forces)."
    );
  }

  // =========================================================================
  // SECTION 3: DATA QUALITY & NOISE (Slides 3 & 4)
  // =========================================================================
  pres.addSection({ title: "Data Quality & Noise" });
  {
    const s = pres.addSlide({ masterName: "CONTENT_LIGHT", sectionTitle: "Data Quality & Noise" });
    addSlideHeader(s, C, "2. DATA QUALITY & NOISE DIAGNOSTICS", "Four Hidden Distortion & Noise Issues Prevent Naive Analysis");

    const issues = [
      {
        tag: "ISSUE 1 · DRIFT",
        stat: "0.45 Å / frame",
        title: "Non-Uniform Row-by-Row Scan Drift",
        color: C.accent1,
        desc: "During each 33.5 s raster scan, sample drift varies by ~0.22 Å across the frame. Global phase correlation fails (64% match, worst frame 21%, NaN noise).",
      },
      {
        tag: "ISSUE 2 · CALIBRATION",
        stat: "4.3–5.5% x/y skew",
        title: "Anisotropic Scan-Axis Distortion",
        color: C.accent2,
        desc: "Honeycomb 60° symmetry reveals different scan-axis scales: row = 0.1544 Å/px vs. col = 0.1609 Å/px. Isotropic pixels bias directional bonds.",
      },
      {
        tag: "ISSUE 3 · LOCALIZATION",
        stat: "σ = 0.089 Å",
        title: "Localization Jitter Swamps Thermal Motion",
        color: C.accent4,
        desc: "C–C bond scatter (0.089 Å; frame-to-frame upper bound 0.126 Å) is 3–4× wider than true 300 K graphene thermal vibration (0.024–0.032 Å).",
      },
      {
        tag: "ISSUE 4 · LABELS & CUTOFF",
        stat: "21–34% static Si",
        title: "Transient Si Labels & Shell-Censoring Bias",
        color: C.accent6,
        desc: "Of 951 raw Si labels, 3–7% flip to C next frame (short 1.48–1.52 Å bonds) and 59–76% hop/vanish. C–C's 1.82 Å cutoff clips half of real 2/4-fold Si–C bonds.",
      },
    ];

    issues.forEach((it, idx) => {
      const col = idx % 2;
      const row = Math.floor(idx / 2);
      const cx = 0.55 + col * 4.15;
      const cy = 1.18 + row * 2.88;
      addCard(s, pres, C, { x: cx, y: cy, w: 3.95, h: 2.66, fill: C.background2, name: `IssueCard_${idx}` });
      s.addText(it.tag, {
        x: cx + 0.2,
        y: cy + 0.14,
        w: 3.55,
        h: 0.22,
        fontSize: 10,
        bold: true,
        charSpacing: 1.0,
        color: it.color,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: `IssueTag_${idx}`,
      });
      s.addText(it.stat, {
        x: cx + 0.2,
        y: cy + 0.4,
        w: 3.55,
        h: 0.44,
        fontSize: 23,
        bold: true,
        color: C.text1,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: `IssueStat_${idx}`,
      });
      s.addText(it.title, {
        x: cx + 0.2,
        y: cy + 0.9,
        w: 3.55,
        h: 0.34,
        fontSize: 13,
        bold: true,
        color: it.color,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: `IssueTitle_${idx}`,
      });
      s.addText(it.desc, {
        x: cx + 0.2,
        y: cy + 1.32,
        w: 3.55,
        h: 1.24,
        fontSize: 11.6,
        color: C.text1,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: `IssueDesc_${idx}`,
      });
    });

    addCard(s, pres, C, { x: 8.85, y: 1.18, w: 3.93, h: 2.66, fill: C.background1, name: "DriftFigCard" });
    addImageFit(s, path.join(FIGS, "drift.png"), {
      x: 8.95,
      y: 1.28,
      maxW: 3.73,
      maxH: 1.8,
      aspect: 2.486,
      name: "DriftImg",
    });
    s.addText(
      "Frame-to-frame shift (median 0.45 Å) varies smoothly across rows during the 33.5 s scan, ruling out rigid global alignment.",
      {
        x: 9.0,
        y: 3.16,
        w: 3.63,
        h: 0.6,
        fontSize: 10.5,
        color: C.accent5,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: "DriftCap",
      }
    );

    addCard(s, pres, C, { x: 8.85, y: 4.06, w: 3.93, h: 2.66, fill: C.background1, name: "SiFateCard" });
    s.addText("Fate of All 951 Raw Si Labels (t → t+1)", {
      x: 9.0,
      y: 4.2,
      w: 3.65,
      h: 0.28,
      fontSize: 12,
      bold: true,
      color: C.text1,
      align: "left",
      valign: "top",
      margin: 0,
      isTextBox: true,
      objectName: "SiFateTitle",
    });
    s.addTable(
      [
        [
          { text: "Next-Frame Fate", options: { bold: true, fill: { color: C.text2 }, color: C.background1 } },
          { text: "Share", options: { bold: true, fill: { color: C.text2 }, color: C.background1, align: "right" } },
          { text: "Bond", options: { bold: true, fill: { color: C.text2 }, color: C.background1, align: "right" } },
        ],
        [
          { text: "Still Si (kept)" },
          { text: "21–34%", options: { align: "right", bold: true, color: C.accent3 } },
          { text: "1.57 Å", options: { align: "right" } },
        ],
        [
          { text: "Flips to C (fake)" },
          { text: "3–7%", options: { align: "right", bold: true, color: C.accent4 } },
          { text: "1.48–1.52 Å", options: { align: "right" } },
        ],
        [
          { text: "Moved / masked" },
          { text: "59–76%", options: { align: "right", color: C.accent5 } },
          { text: "1.57 Å", options: { align: "right" } },
        ],
      ],
      {
        x: 8.98,
        y: 4.56,
        w: 3.68,
        colW: [1.62, 0.9, 1.16],
        fontSize: 10.2,
        color: C.text1,
        border: { pt: 0.5, color: "D5DDE5" },
        fill: { color: C.background1 },
        valign: "middle",
        rowH: [0.34, 0.34, 0.34, 0.34],
      }
    );
    s.addText("Keeping static repeats removes misclassified C without biasing real Si–C bond lengths.", {
      x: 9.0,
      y: 6.06,
      w: 3.65,
      h: 0.56,
      fontSize: 10.4,
      italic: true,
      color: C.accent5,
      align: "left",
      valign: "top",
      margin: 0,
      isTextBox: true,
      objectName: "SiFateNote",
    });

    s.addNotes(
      "Slide 3 catalogs the four concrete data-quality issues we diagnosed: non-uniform row drift, 4.3-5.5% x/y aspect skew, 0.089 A localization noise, and the true breakdown of all 951 raw Si labels (clarifying that only 3-7% flip to C while 59-76% are mobile/masked real Si)."
    );
  }

  // --- Slide 4: Why Naive Boltzmann Inversion Fails (Native Bar Chart) ---
  {
    const s = pres.addSlide({ masterName: "CONTENT_LIGHT", sectionTitle: "Data Quality & Noise" });
    addSlideHeader(s, C, "2. DATA QUALITY & NOISE DIAGNOSTICS", "Why Naive Boltzmann Inversion Fails by 14× on This Dataset");

    addCard(s, pres, C, { x: 0.55, y: 1.18, w: 5.35, h: 2.42, fill: C.background2, borderColor: C.accent4, name: "BoltzTrapCard" });
    s.addText("THE TEXTBOOK BOLTZMANN TRAP", {
      x: 0.78,
      y: 1.34,
      w: 4.9,
      h: 0.24,
      fontSize: 10.5,
      bold: true,
      charSpacing: 1.1,
      color: C.accent4,
      align: "left",
      valign: "top",
      margin: 0,
      isTextBox: true,
      objectName: "TrapKicker",
    });
    s.addText("3.25 eV/Å²", {
      x: 0.78,
      y: 1.66,
      w: 3.0,
      h: 0.65,
      fontSize: 34,
      bold: true,
      color: C.accent4,
      align: "left",
      valign: "top",
      margin: 0,
      isTextBox: true,
      objectName: "TrapBigNum",
    });
    s.addText("14× too soft\nvs. PBE DFT (46.0)", {
      x: 3.82,
      y: 1.72,
      w: 1.9,
      h: 0.6,
      fontSize: 13.5,
      bold: true,
      color: C.text1,
      align: "left",
      valign: "top",
      margin: 0,
      isTextBox: true,
      objectName: "TrapRatio",
    });
    s.addText(
      "Inverting C–C bond width (σ = 0.0892 Å) at 300 K via k = kT / σ² = 0.02585 / (0.0892)² mistakes imaging jitter for thermal energy.",
      {
        x: 0.78,
        y: 2.48,
        w: 4.9,
        h: 0.96,
        fontSize: 12.8,
        color: C.text1,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: "TrapDesc",
      }
    );

    addCard(s, pres, C, { x: 0.55, y: 3.8, w: 5.35, h: 3.05, fill: C.background1, name: "BoltzWhyCard" });
    s.addText("Three Independent Proofs That Width ≠ Thermal Energy", {
      x: 0.78,
      y: 3.96,
      w: 4.9,
      h: 0.32,
      fontSize: 13.5,
      bold: true,
      color: C.text1,
      align: "left",
      valign: "top",
      margin: 0,
      isTextBox: true,
      objectName: "WhyHead",
    });
    s.addText(
      [
        { text: "Timescale mismatch: ", options: { bold: true, color: C.accent1, bullet: true } },
        { text: "Optical phonons vibrate at ~10⁻¹⁴ s; each 33.5 s frame averages ~10¹⁵ cycles, washing out true thermal variance.", options: { breakLine: true, paraSpaceAfter: 8 } },
        { text: "Direct noise bound: ", options: { bold: true, color: C.accent1, bullet: true } },
        { text: "Frame-to-frame bond scatter of matched static atoms is 0.126 Å — already wider than the 0.089 Å histogram.", options: { breakLine: true, paraSpaceAfter: 8 } },
        { text: "300 K MD check: ", options: { bold: true, color: C.accent1, bullet: true } },
        { text: "MACE Langevin MD gives σ = 0.014 Å for projected Si–C, 18× narrower than STEM's 0.251 Å Si–C histogram.", options: { paraSpaceAfter: 4 } },
      ],
      {
        x: 0.78,
        y: 4.38,
        w: 4.9,
        h: 2.35,
        fontSize: 12.2,
        color: C.text1,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: "WhyList",
      }
    );

    addCard(s, pres, C, { x: 6.18, y: 1.18, w: 6.6, h: 4.55, fill: C.background1, name: "StiffChartCard" });
    s.addChart(
      pres.ChartType.bar,
      [
        {
          name: "Graphene C–C Stiffness k (eV/Å²)",
          labels: ["Naive Boltzmann\n(STEM width)", "Rung 3 Tersoff\n(bond-order)", "UrsaDFT-PW\n(PBE DFT)", "Rung 4 MACE\n(OMAT-0 MLFF)"],
          values: [3.25, 39.0, 46.0, 51.1],
        },
      ],
      {
        x: 6.32,
        y: 1.32,
        w: 6.32,
        h: 4.25,
        barDir: "col",
        barGapWidthPct: 60,
        chartColors: ["C0392B", "1E40AF", "0D7C7B", "15803D"],
        showLegend: false,
        showTitle: true,
        title: "Graphene C–C Bond Stretch Stiffness k (eV/Å²)",
        titleFontFace: "+mj-lt",
        titleFontSize: 14,
        titleColor: "1A2026",
        showValue: true,
        dataLabelPosition: "outEnd",
        dataLabelFontFace: "+mn-lt",
        dataLabelFontSize: 12,
        dataLabelColor: "1A2026",
        dataLabelFormatCode: "0.0",
        catAxisLabelFontFace: "+mn-lt",
        catAxisLabelFontSize: 11,
        catAxisLabelColor: "1A2026",
        valAxisLabelFontFace: "+mn-lt",
        valAxisLabelFontSize: 10.5,
        valAxisLabelColor: "526577",
        valAxisMaxVal: 60,
        valAxisMinVal: 0,
        valGridLine: { color: "E2E8F0", size: 0.6 },
        catGridLine: { style: "none" },
      }
    );

    addCard(s, pres, C, { x: 6.18, y: 5.9, w: 6.6, h: 0.95, fill: C.background2, name: "BoltzTakeaway" });
    s.addText(
      [
        { text: "Design Rule for Modeling:  ", options: { bold: true, color: C.accent1 } },
        {
          text: "Peak positions, multi-shell averaged displacements, and discrete etching rates carry real physics; single-frame histogram widths are noise and must NOT be inverted into energies.",
          options: { color: C.text1 },
        },
      ],
      {
        x: 6.38,
        y: 6.02,
        w: 6.2,
        h: 0.72,
        fontSize: 12.2,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: "BoltzTakeText",
      }
    );

    s.addNotes(
      "Slide 4 establishes our critical Phase-A proof: naive Boltzmann inversion yields 3.25 eV/A^2 (14x too soft) because 33.5 s frames average out thermal motion and 0.089 A localization noise dominates."
    );
  }

  // =========================================================================
  // SECTION 4: FROM RAW DATA TO CLEAN ATOMIC STRUCTURE (Slides 5 & 6)
  // =========================================================================
  pres.addSection({ title: "Atomic Reconstruction" });
  {
    const s = pres.addSlide({ masterName: "CONTENT_LIGHT", sectionTitle: "Atomic Reconstruction" });
    addSlideHeader(s, C, "3. CONVERTING RAW PIXELS TO CLEAN ATOMIC STRUCTURE", "Four-Stage Pipeline Recovers Clean 50-Frame Atomic Coordinates");

    const steps = [
      {
        n: "1",
        col: C.accent1,
        title: "Per-Frame 2×2 Symmetric Affine Honeycomb Calibration",
        body: "Fit the 3 carbon bond axes to 60° / 1.42 Å via polar decomposition A = R·S. Removes 4.3% x/y scan skew (row 0.1544 vs. col 0.1609 Å/px) without rotating the FOV.",
      },
      {
        n: "2",
        col: C.accent6,
        title: "16-Strip Horizontal Row Registration (Matching Raster Scan)",
        body: "Estimate local (Δx, Δy) inliers across 16 horizontal row strips per pair t → t+1, interpolate smoothly by row, and chain back to Frame 0. Raises consecutive match rate from ~50% to 76–89%.",
      },
      {
        n: "3",
        col: C.accent2,
        title: "Conservative t → t+1 Si Confirmation & Site Clustering",
        body: "Keep Si only when another Si sits within 0.40 Å on the shifted next frame (removes 100% of C-flippers). Cluster 395 confirmations into 53 distinct physical sites → leak-free 70/30 split.",
      },
      {
        n: "4",
        col: C.accent3,
        title: "True Si–C Shell Cutoff (2.15 Å Valley) & Patch Extraction",
        body: "Separating C–C (1.82 Å) from Si–C (true 2.15 Å valley before 2.7 Å 2nd shell) recovers uncensored 3-fold, 2-fold edge, and 4-fold Si patches (r ≤ 5.6 Å; core r ≤ 3.2 Å free, outer ring pinned).",
      },
    ];

    steps.forEach((st, idx) => {
      const sy = 1.18 + idx * 1.44;
      addCard(s, pres, C, { x: 0.55, y: sy, w: 7.75, h: 1.28, fill: C.background2, name: `PipeStep_${idx}` });
      addBadge(s, pres, C, { x: 0.74, y: sy + 0.24, size: 0.4, label: st.n, fill: st.col });
      s.addText(st.title, {
        x: 1.3,
        y: sy + 0.12,
        w: 6.82,
        h: 0.28,
        fontSize: 13.4,
        bold: true,
        color: C.text1,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: `PipeTitle_${idx}`,
      });
      s.addText(st.body, {
        x: 1.3,
        y: sy + 0.44,
        w: 6.82,
        h: 0.76,
        fontSize: 11.5,
        color: C.text1,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: `PipeBody_${idx}`,
      });
    });

    addCard(s, pres, C, { x: 8.55, y: 1.18, w: 4.23, h: 5.6, fill: C.background1, name: "OverlayCard" });
    addImageFit(s, path.join(FIGS, "silicon_overlay.png"), {
      x: 8.7,
      y: 1.32,
      maxW: 3.93,
      maxH: 3.93,
      aspect: 1.0,
      name: "SiOverlayImg",
    });
    s.addText("Confirmed vs. Transient Si (Frame 1)", {
      x: 8.72,
      y: 5.36,
      w: 3.9,
      h: 0.28,
      fontSize: 12.2,
      bold: true,
      color: C.text1,
      align: "left",
      valign: "top",
      margin: 0,
      isTextBox: true,
      objectName: "OvTitle",
    });
    s.addText(
      "Red stars persist across shifted consecutive frames (high-purity static Si). Orange crosses fail the static cut (mostly mobile/edge Si plus 3–7% misclassified C).",
      {
        x: 8.72,
        y: 5.68,
        w: 3.9,
        h: 0.96,
        fontSize: 11,
        color: C.accent5,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: "OvCap",
      }
    );

    s.addNotes(
      "Slide 5 walks through the 4-stage pipeline that turns raw pixel detections into clean, calibrated, distortion-free, and site-clustered atomic patches across all 50 frames."
    );
  }

  // --- Slide 6: Summary of Cleaned-Up 50-Frame Dataset & Low-Noise Strain Field ---
  {
    const s = pres.addSlide({ masterName: "CONTENT_LIGHT", sectionTitle: "Atomic Reconstruction" });
    addSlideHeader(s, C, "4. SUMMARY OF THE CLEANED-UP 50-FRAME DATASET", "Clean Defect Inventory & a +7.8σ Experimental Lattice Strain Field");

    const tiles = [
      { big: "53 Sites", sub: "395 confirmed Si\n(leak-free 70/30 split)", col: C.accent1 },
      { big: "22 Patches", sub: "Clean 3-fold bulk Si\n1.575 ± 0.027 Å proj.", col: C.accent2 },
      { big: "59 Patches", sub: "2-fold pore-edge Si\n1.699 ± 0.025 Å proj.", col: C.accent6 },
      { big: "21 + 344", sub: "4-fold Si (21) &\npure-C 5–7 rings (344)", col: C.accent3 },
      { big: "+7.8σ SNR", sub: "Stacked 3-fold Si\n5-shell radial strain", col: C.accent1 },
    ];
    tiles.forEach((t, idx) => {
      const tx = 0.55 + idx * 2.48;
      addCard(s, pres, C, { x: tx, y: 1.18, w: 2.32, h: 1.24, fill: C.background2, name: `CleanTile_${idx}` });
      s.addText(t.big, {
        x: tx + 0.14,
        y: 1.28,
        w: 2.04,
        h: 0.4,
        fontSize: 20.5,
        bold: true,
        color: t.col,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: `CleanBig_${idx}`,
      });
      s.addText(t.sub, {
        x: tx + 0.14,
        y: 1.74,
        w: 2.04,
        h: 0.6,
        fontSize: 10.8,
        color: C.text1,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: `CleanSub_${idx}`,
      });
    });

    addCard(s, pres, C, { x: 0.55, y: 2.58, w: 12.23, h: 3.92, fill: C.background1, name: "Step1FigCard" });
    addImageFit(s, path.join(FIGS, "ladder_step1_patches.png"), {
      x: 0.68,
      y: 2.68,
      maxW: 11.98,
      maxH: 3.7,
      aspect: 3.311,
      name: "Step1Img",
    });

    s.addText(
      "Left: Confirmed Si–C radial distribution exposes the true 2.15 Å valley (old 1.82 Å C–C cutoff sliced the 1st peak).  Middle & Right: Stacking all 22 interior 3-fold Si patches cuts jitter ~5×, revealing clean static strain decay: +0.141 Å (+7.8σ) → +0.140 Å (+4.9σ) → +0.120 Å (+4.0σ) → −0.004 Å at Shell 5.",
      {
        x: 0.55,
        y: 6.56,
        w: 12.23,
        h: 0.48,
        fontSize: 10.8,
        color: C.accent5,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: "Step1Cap",
      }
    );

    s.addNotes(
      "Slide 6 summarizes the cleaned-up 50-frame dataset and highlights two breakthroughs: (1) moving to the true 2.15 A Si-C valley recovers uncensored 3-fold, 2-fold edge, and 4-fold Si, and (2) stacking 3-fold Si environments produces a +7.8 sigma multi-shell static strain field that survives localization noise."
    );
  }

  // =========================================================================
  // SECTION 5: EVOLUTION PHYSICS & INTERACTION MODELING (Slides 7–10)
  // =========================================================================
  pres.addSection({ title: "Interaction & Modeling" });
  {
    const s = pres.addSlide({ masterName: "CONTENT_LIGHT", sectionTitle: "Interaction & Modeling" });
    addSlideHeader(s, C, "5. WHY THE SYSTEM EVOLVED OVER 50 FRAMES", "100 kV Electron-Beam Knock-On Explains the 50-Frame Evolution");

    addCard(s, pres, C, { x: 0.55, y: 1.18, w: 12.23, h: 3.92, fill: C.background1, name: "EvolFigCard" });
    addImageFit(s, path.join(FIGS, "ladder_step5_evolution.png"), {
      x: 0.68,
      y: 1.28,
      maxW: 11.98,
      maxH: 3.72,
      aspect: 3.367,
      name: "EvolImg",
    });

    const mechs = [
      {
        head: "Dynamic MD + 300 K Phonons",
        col: C.accent1,
        text: "MACE ballistic NVE MD raises Bulk C's barrier from 15.3 → 19.45 eV via lattice recoil. With 300 K ZPE phonons (v_z = 0.0072 Å/fs), predicted Bulk C loss drops to 2.8% (matching 2.2% obs!).",
      },
      {
        head: "Si Catalyzes Adjacent C Etching",
        col: C.accent6,
        text: "C next to Si drops to E_d^dyn = 15.5 eV (E_vac drops 7.2 eV) and vanishes 5.4× faster than bulk C (12.0% vs. 2.2%; model 15.5%) as Si heals into a 4-fold divacancy.",
      },
      {
        head: "Si Resists Knock-On (92% Hop)",
        col: C.accent2,
        text: "Both Bulk (10.1 eV) and Edge Si (12.6 eV) sit above T_max(Si) = 8.6 eV (~0% direct sputtering). In fact, 11/12 Bulk Si moves are C-triggered hops (0.5% direct vs. 0.2% MD), driving 1.54× Si rim enrichment.",
      },
    ];
    mechs.forEach((m, idx) => {
      const mx = 0.55 + idx * 4.16;
      addCard(s, pres, C, { x: mx, y: 5.26, w: 3.92, h: 1.68, fill: C.background2, name: `MechCard_${idx}` });
      s.addText(m.head, {
        x: mx + 0.18,
        y: 5.38,
        w: 3.56,
        h: 0.28,
        fontSize: 13.2,
        bold: true,
        color: m.col,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: `MechHead_${idx}`,
      });
      s.addText(m.text, {
        x: mx + 0.18,
        y: 5.7,
        w: 3.56,
        h: 1.16,
        fontSize: 11.3,
        color: C.text1,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: `MechBody_${idx}`,
      });
    });

    s.addNotes(
      "Slide 7 answers why the 50-frame movie evolved as it did: 100 kV relativistic knock-on collisions selectively etch pore-edge C (9x faster) and C adjacent to Si (5.4x faster), while heavier Si atoms resist direct sputtering and enrich 1.54x along receding pore edges — matching MACE removal energies in exact monotonic order."
    );
  }

  // --- Slide 8: Progressive Model Ladder & Inverse-Learning Algorithms ---
  {
    const s = pres.addSlide({ masterName: "CONTENT_LIGHT", sectionTitle: "Interaction & Modeling" });
    addSlideHeader(s, C, "6. PROGRESSIVE MODEL LADDER & ALGORITHMS", "Escalating Complexity: Pair U(r) to Equivariant MLFF");

    s.addTable(
      [
        [
          { text: "Rung", options: { bold: true, fill: { color: C.text2 }, color: C.background1 } },
          { text: "Model Class", options: { bold: true, fill: { color: C.text2 }, color: C.background1 } },
          { text: "Params", options: { bold: true, fill: { color: C.text2 }, color: C.background1, align: "right" } },
          { text: "Graphene G_2D", options: { bold: true, fill: { color: C.text2 }, color: C.background1, align: "right" } },
          { text: "Physics Captured & Key Failure Mode", options: { bold: true, fill: { color: C.text2 }, color: C.background1 } },
        ],
        [
          { text: "R0", options: { bold: true, color: C.accent4 } },
          { text: "Boltzmann Inversion" },
          { text: "0", options: { align: "right" } },
          { text: "—", options: { align: "right" } },
          { text: "Noise trap: mistakes 0.089 Å jitter for thermal width → k = 3.25 eV/Å² (14× too soft)." },
        ],
        [
          { text: "R1", options: { bold: true, color: C.accent4 } },
          { text: "Pair Morse U(r)" },
          { text: "9", options: { align: "right" } },
          { text: "0.4 N/m", options: { align: "right", bold: true, color: C.accent4 } },
          { text: "2-body radial springs only → honeycomb is floppy; fails coordination & 3D buckling." },
        ],
        [
          { text: "R2", options: { bold: true, color: C.accent2 } },
          { text: "EAM (Isotropic)" },
          { text: "14", options: { align: "right" } },
          { text: "0.3 N/m", options: { align: "right", bold: true, color: C.accent4 } },
          { text: "Adds √ρ coordination trend, but still lacks directional sp²/sp³ bond angles → floppy." },
        ],
        [
          { text: "R3", options: { bold: true, color: C.accent6 } },
          { text: "Tersoff Bond-Order" },
          { text: "15 (5 Si–C)", options: { align: "right" } },
          { text: "166.4 N/m", options: { align: "right", bold: true, color: C.accent3 } },
          { text: "First physically stable rung: 120° graphene, 5–7 rings, 3D buckled Si. Inverse-fit sweet spot!" },
        ],
        [
          { text: "R4", options: { bold: true, color: C.accent3 } },
          { text: "MACE-OMAT-0 (MLFF)" },
          { text: "9,063,204", options: { align: "right" } },
          { text: "136.1 N/m", options: { align: "right", bold: true, color: C.accent3 } },
          { text: "Best zero-shot DFT physics (exp G_2D ≈ 140 N/m), but massively underdetermined on 50 frames." },
        ],
      ],
      {
        x: 0.55,
        y: 1.18,
        w: 12.23,
        colW: [0.84, 2.22, 1.32, 1.48, 6.37],
        fontSize: 11.6,
        color: C.text1,
        border: { pt: 0.6, color: "D5DDE5" },
        fill: { color: C.background1 },
        valign: "middle",
        rowH: [0.42, 0.5, 0.5, 0.5, 0.54, 0.54],
      }
    );

    addCard(s, pres, C, { x: 0.55, y: 4.44, w: 5.95, h: 2.46, fill: C.background2, name: "AlgoCard1" });
    addBadge(s, pres, C, { x: 0.75, y: 4.6, size: 0.36, label: "A", fill: C.accent6 });
    s.addText("3D Relax-and-Compare (Rungs 1 & 3)", {
      x: 1.22,
      y: 4.64,
      w: 5.1,
      h: 0.3,
      fontSize: 13.4,
      bold: true,
      color: C.text1,
      align: "left",
      valign: "top",
      margin: 0,
      isTextBox: true,
      objectName: "Algo1Head",
    });
    s.addText(
      [
        { text: "Pin outer C ring (r > 3.2 Å); relax interior atoms in full 3D via float64 PyTorch L-BFGS, then project (x*, y*, z*) → (x*, y*).", options: { bullet: true, breakLine: true, paraSpaceAfter: 6 } },
        { text: "Optimize 5 Si–C Tersoff params (χ_SiC, Δλ₁, Δλ₂, h_Si, c_Si) via site-balanced Nelder–Mead on a leak-free physical-site split.", options: { bullet: true, breakLine: true, paraSpaceAfter: 6 } },
        { text: "Why it beats raw force matching: 0.09 Å STEM noise sits only on the target, never inside ∇U — eliminating noise-softening bias.", options: { bullet: true, bold: true, color: C.accent1 } },
      ],
      {
        x: 0.75,
        y: 5.06,
        w: 5.55,
        h: 1.72,
        fontSize: 11.5,
        color: C.text1,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: "Algo1Body",
      }
    );

    addCard(s, pres, C, { x: 6.83, y: 4.44, w: 5.95, h: 2.46, fill: C.background2, name: "AlgoCard2" });
    addBadge(s, pres, C, { x: 7.03, y: 4.6, size: 0.36, label: "B", fill: C.accent3 });
    s.addText("MLFF Inverse Stress Test (R4 MACE-OMAT-0)", {
      x: 7.5,
      y: 4.64,
      w: 5.1,
      h: 0.3,
      fontSize: 13.4,
      bold: true,
      color: C.text1,
      align: "left",
      valign: "top",
      margin: 0,
      isTextBox: true,
      objectName: "Algo2Head",
    });
    s.addText(
      [
        { text: "Freeze 99.98% of MACE's 9.06M weights; unfreeze only the 2,192 readout-head weights.", options: { bullet: true, breakLine: true, paraSpaceAfter: 6 } },
        { text: "Fine-tune with Adam (20 epochs) to minimize static-equilibrium forces ‖F_xy(R_STEM)‖² on train STEM patches.", options: { bullet: true, breakLine: true, paraSpaceAfter: 6 } },
        { text: "Track train residual, held-out relaxed RMSD, and independent graphene k_CC at epochs 0, 3, 6, 12, 20 to test data sufficiency.", options: { bullet: true, bold: true, color: C.accent4 } },
      ],
      {
        x: 7.03,
        y: 5.06,
        w: 5.55,
        h: 1.72,
        fontSize: 11.5,
        color: C.text1,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: "Algo2Body",
      }
    );

    s.addNotes(
      "Slide 8 introduces our 4-rung potential ladder (all built in float64 PyTorch + MACE-OMAT-0) and explains why 3D Relax-and-Compare avoids the errors-in-variables softening trap that breaks direct force matching on noisy STEM coordinates."
    );
  }

  // --- Slide 9: Expressiveness vs. Data-Identifiability Tradeoff ---
  {
    const s = pres.addSlide({ masterName: "CONTENT_LIGHT", sectionTitle: "Interaction & Modeling" });
    addSlideHeader(s, C, "6. PROGRESSIVE MODEL LADDER & ALGORITHMS", "Tradeoff: Simple Models Underfit; 9M MLFF Overfits 50 Frames");

    addCard(s, pres, C, { x: 0.55, y: 1.18, w: 8.15, h: 5.76, fill: C.background1, name: "TradeFigCard" });
    addImageFit(s, path.join(FIGS, "ladder_tradeoff.png"), {
      x: 0.65,
      y: 1.28,
      maxW: 7.95,
      maxH: 5.56,
      aspect: 1.411,
      name: "TradeImg",
    });

    const verdicts = [
      {
        tag: "RUNGS 1–2 · UNDERFITTING PHYSICS",
        col: C.accent4,
        head: "Easy to Fit, Structurally Broken",
        body: "Pair Morse & EAM have G_2D = 0.3–0.4 N/m. Even after fitting Morse to STEM train patches, held-out 3-fold Si RMSD worsens (1.00 → 1.18 Å) and edge Si stays 1.25 Å.",
      },
      {
        tag: "RUNG 3 · LOW-DATA SWEET SPOT",
        col: C.accent6,
        head: "Tersoff Improves on Unseen Sites",
        body: "Directional bonding drops RMSD 4–5× immediately (bulk C = 0.080 Å). Tuning 5 Si–C params cuts held-out 3-fold Si RMSD −7% (0.238 → 0.221 Å), bond MAE −19%, and nails PBE z = 1.292 Å.",
      },
      {
        tag: "RUNG 4 · MLFF DATA HUNGER",
        col: C.accent3,
        head: "MACE Overfits 50 Static Frames",
        body: "Zero-shot MACE gives the best pure-C & 3D physics (bulk C = 0.073 Å, 5–7 C = 0.135 Å). Fine-tuning just 2,192 weights barely moves test RMSD (0.227 → 0.222 Å) while collapsing k_CC by −26% (47.7 → 33.9)!",
      },
    ];
    verdicts.forEach((v, idx) => {
      const vy = 1.18 + idx * 1.98;
      addCard(s, pres, C, { x: 8.92, y: vy, w: 3.86, h: 1.82, fill: C.background2, name: `VerdCard_${idx}` });
      s.addText(v.tag, {
        x: 9.1,
        y: vy + 0.12,
        w: 3.52,
        h: 0.22,
        fontSize: 9.5,
        bold: true,
        charSpacing: 0.8,
        color: v.col,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: `VerdTag_${idx}`,
      });
      s.addText(v.head, {
        x: 9.1,
        y: vy + 0.36,
        w: 3.52,
        h: 0.28,
        fontSize: 13,
        bold: true,
        color: C.text1,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: `VerdHead_${idx}`,
      });
      s.addText(v.body, {
        x: 9.1,
        y: vy + 0.68,
        w: 3.52,
        h: 1.08,
        fontSize: 11,
        color: C.text1,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: `VerdBody_${idx}`,
      });
    });

    s.addNotes(
      "Slide 9 shows the central quantitative finding of our model ladder: R1/R2 are floppy and unphysical; R3 Tersoff is the low-data inverse-fitting sweet spot; and R4 MACE-OMAT-0 (9.06M params) suffers severe noise-softening (-26% k_CC) when fine-tuned on only 50 static 2D frames."
    );
  }

  // --- Slide 10: Low-Noise STEM Features + Beam Bounds (Zero DFT Targets) ---
  {
    const s = pres.addSlide({ masterName: "CONTENT_LIGHT", sectionTitle: "Interaction & Modeling" });
    addSlideHeader(s, C, "6. PROGRESSIVE MODEL LADDER & ALGORITHMS", "Denoising the Signal: Low-Noise STEM & 100 kV Beam Bounds");

    addCard(s, pres, C, { x: 0.55, y: 1.18, w: 12.23, h: 4.02, fill: C.background1, name: "Step6FigCard" });
    addImageFit(s, path.join(FIGS, "ladder_step6_low_noise.png"), {
      x: 0.85,
      y: 1.28,
      maxW: 11.63,
      maxH: 3.82,
      aspect: 2.729,
      name: "Step6Img",
    });

    addCard(s, pres, C, { x: 0.55, y: 5.36, w: 6.0, h: 1.58, fill: C.background2, name: "LowNoiseWin" });
    s.addText("Recovered by Denoised STEM + Beam Bounds (0 DFT)", {
      x: 0.75,
      y: 5.48,
      w: 5.6,
      h: 0.26,
      fontSize: 12.2,
      bold: true,
      color: C.accent3,
      align: "left",
      valign: "top",
      margin: 0,
      isTextBox: true,
      objectName: "LNWinHead",
    });
    s.addText(
      [
        { text: "Locks onto PBE's 5-shell strain curve ([0.180, 0.061, 0.006, 0.028, 0.008] vs. PBE [0.189, 0.067, 0.018, 0.030, 0.009] Å) and matches PBE r_proj to 0.009 Å.", options: { bullet: true, breakLine: true, paraSpaceAfter: 4 } },
        { text: "Enforcing bulk-Si survival above T_max(Si) = 8.58 eV fixes Tersoff's missing Si binding energy: 6.96 → 9.11 eV (dead-on MACE 9.19 eV!).", options: { bullet: true } },
      ],
      {
        x: 0.75,
        y: 5.8,
        w: 5.6,
        h: 1.08,
        fontSize: 10.9,
        color: C.text1,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: "LNWinBody",
      }
    );

    addCard(s, pres, C, { x: 6.78, y: 5.36, w: 6.0, h: 1.58, fill: C.background2, name: "LowNoiseLimit" });
    s.addText("Fundamental 2D → 3D Limit: Pythagorean Degeneracy", {
      x: 6.98,
      y: 5.48,
      w: 5.6,
      h: 0.26,
      fontSize: 12.2,
      bold: true,
      color: C.accent2,
      align: "left",
      valign: "top",
      margin: 0,
      isTextBox: true,
      objectName: "LNLimHead",
    });
    s.addText(
      [
        { text: "Because r_proj = √(r_3D² − Δz²), shorter 3D bonds with flatter buckling (1.65 Å, z = 1.09 Å) project identically to PBE (1.763 Å, z = 1.286 Å), shifting k_SiC upward.", options: { bullet: true, breakLine: true, paraSpaceAfter: 4 } },
        { text: "Resolution: Hybrid calibration (denoised STEM + beam bounds + light 3D DFT anchor) uniquely pins down every 3D parameter.", options: { bullet: true, bold: true, color: C.accent1 } },
      ],
      {
        x: 6.98,
        y: 5.8,
        w: 5.6,
        h: 1.08,
        fontSize: 10.9,
        color: C.text1,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: "LNLimBody",
      }
    );

    s.addNotes(
      "Slide 10 demonstrates our denoised feature fit (Step 6): replacing noisy single frames with the stacked 5-shell strain curve, time-averaged static sites, site-averaged edge Si, and 100 kV beam-survival inequalities recovers PBE's strain profile and MACE's 9.1 eV Si binding energy with zero DFT targets, while isolating the exact 2D->3D Pythagorean degeneracy."
    );
  }

  // =========================================================================
  // SECTION 6: FINDINGS & VALIDATED FORCE FIELDS (Slides 11–13)
  // =========================================================================
  pres.addSection({ title: "Findings" });
  {
    const s = pres.addSlide({ masterName: "CONTENT_LIGHT", sectionTitle: "Findings" });
    addSlideHeader(s, C, "7. DELIVERED INTERACTION LAWS U(r) & F(r)", "Validated Potential Wells U(r) & Force Curves F(r)");

    addCard(s, pres, C, { x: 0.55, y: 1.18, w: 12.23, h: 4.86, fill: C.background1, name: "UrFrCard" });
    addImageFit(s, path.join(FIGS, "ladder_Ur_Fr.png"), {
      x: 0.68,
      y: 1.26,
      maxW: 11.98,
      maxH: 4.7,
      aspect: 2.187,
      name: "UrFrImg",
    });

    addCard(s, pres, C, { x: 0.55, y: 6.16, w: 12.23, h: 0.8, fill: C.background2, name: "UrFrNoteCard" });
    s.addText(
      [
        { text: "Cross-method consistency:  ", options: { bold: true, color: C.accent1 } },
        {
          text: "MACE-OMAT-0 tracks our independent UrsaDFT-PW PBE scans with a uniform +11–12% stiffness offset on BOTH C–C (51.1 vs. 46.0 eV/Å²) and 3-fold Si–C (40.7 vs. 35.7 eV/Å²; 7 PBE points), while Tersoff (38.5–45.8 eV/Å²) bridges STEM and DFT. Naive R0 Boltzmann (red dotted, 3.25 eV/Å²) lies visibly flat.",
          options: { color: C.text1 },
        },
      ],
      {
        x: 0.75,
        y: 6.26,
        w: 11.83,
        h: 0.62,
        fontSize: 11.6,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: "UrFrNoteText",
      }
    );

    s.addNotes(
      "Slide 11 presents the core deliverable requested by Challenge 2.2: quantitative U(r) and F(r) = -dU/dr curves for C-C, 3-fold buckled Si-C, 2-fold pore-edge Si-C, and Si-Si across all working rungs (Tersoff init/STEM/Hybrid, MACE-OMAT-0, and UrsaDFT-PW PBE DFT)."
    );
  }

  // --- Slide 12: Quantitative Parameter Table & Independent Cross-Validation ---
  {
    const s = pres.addSlide({ masterName: "CONTENT_LIGHT", sectionTitle: "Findings" });
    addSlideHeader(s, C, "7. DELIVERED INTERACTION LAWS U(r) & F(r)", "Force-Field Parameters & Four Independent Validations");

    s.addTable(
      [
        [
          { text: "Bond / Site Motif", options: { bold: true, fill: { color: C.text2 }, color: C.background1 } },
          { text: "STEM Projected", options: { bold: true, fill: { color: C.text2 }, color: C.background1, align: "center" } },
          { text: "R3 Tersoff (Init / Hybrid)", options: { bold: true, fill: { color: C.text2 }, color: C.background1, align: "center" } },
          { text: "R4 MACE-OMAT-0", options: { bold: true, fill: { color: C.text2 }, color: C.background1, align: "center" } },
          { text: "UrsaDFT-PW PBE (Ref)", options: { bold: true, fill: { color: C.text2 }, color: C.background1, align: "center" } },
        ],
        [
          { text: "C–C (graphene)", options: { bold: true } },
          { text: "1.420 Å (ruler)", options: { align: "center" } },
          { text: "r₀ = 1.439 Å · k = 39.0", options: { align: "center" } },
          { text: "r₀ = 1.421 Å · k = 51.1", options: { align: "center" } },
          { text: "r₀ = 1.425 Å · k = 46.0 eV/Å²", options: { align: "center", bold: true, color: C.accent1 } },
        ],
        [
          { text: "3-Fold Bulk Si–C", options: { bold: true } },
          { text: "1.575 ± 0.027 Å", options: { align: "center", bold: true, color: C.accent2 } },
          { text: "3D 1.75 / 1.68 · z = 1.29\nk = 38.5 / 45.8 eV/Å²", options: { align: "center" } },
          { text: "3D 1.773 · proj 1.595 · z = 1.31\nk = 40.7 eV/Å²", options: { align: "center" } },
          { text: "3D 1.764 · proj 1.615 · z 1.29\nk = 35.7 eV/Å² (n = 7)", options: { align: "center", bold: true, color: C.accent1 } },
        ],
        [
          { text: "2-Fold Edge Si–C", options: { bold: true } },
          { text: "1.699 ± 0.025 Å", options: { align: "center", bold: true, color: C.accent2 } },
          { text: "r₀ = 1.76 / 1.69 Å\nk = 32.5 / 38.4 eV/Å²", options: { align: "center" } },
          { text: "r₀ = 1.829 Å · z = 0.08 Å\nk = 34.9 eV/Å²", options: { align: "center", bold: true, color: C.accent3 } },
          { text: "r_3D = 1.766 · proj 1.668 Å\n(pore relax)", options: { align: "center" } },
        ],
        [
          { text: "4-Fold Divacancy Si", options: { bold: true } },
          { text: "1.697 Å (n = 21)", options: { align: "center" } },
          { text: "r₀ = 1.892 Å · z = 0.16 Å", options: { align: "center" } },
          { text: "r₀ = 1.873 Å · z = 0.02 Å", options: { align: "center" } },
          { text: "r₀ = 1.903 Å · z = 0.03 Å", options: { align: "center" } },
        ],
        [
          { text: "Si–Si (dimer)", options: { bold: true } },
          { text: "— (isolated Si)", options: { align: "center", color: C.accent5 } },
          { text: "r₀ = 2.30 Å · k = 11.2 eV/Å²", options: { align: "center" } },
          { text: "r₀ = 2.16 Å · k = 13.5 eV/Å²", options: { align: "center" } },
          { text: "—", options: { align: "center", color: C.accent5 } },
        ],
      ],
      {
        x: 0.55,
        y: 1.18,
        w: 12.23,
        colW: [2.0, 1.8, 2.75, 2.83, 2.85],
        fontSize: 11.1,
        color: C.text1,
        border: { pt: 0.6, color: "D5DDE5" },
        fill: { color: C.background1 },
        valign: "middle",
        rowH: [0.42, 0.44, 0.68, 0.62, 0.44, 0.44],
      }
    );

    const vals = [
      {
        num: "✓ 1",
        col: C.accent1,
        head: "PBE DFT vs. MACE",
        body: "Independent plane-wave PAW PBE agrees with MACE-OMAT-0 to < 0.01 Å in r₀ and consistent +11–12% in k on both C–C and 3-fold Si–C.",
      },
      {
        num: "✓ 2",
        col: C.accent2,
        head: "Shell-Censoring Check",
        body: "Applying the old 1.82 Å cutoff + 0.25 Å STEM width to MACE predicts 1.515 / 1.625 Å vs. observed 1.540 / 1.627 Å (zero fitted params).",
      },
      {
        num: "✓ 3",
        col: C.accent3,
        head: "300 K Langevin MD",
        body: "MACE MD at 300 K yields projected Si–C = 1.599 ± 0.014 Å — confirming 18× wider STEM scatter is localization noise, not thermal motion.",
      },
      {
        num: "✓ 4",
        col: C.accent6,
        head: "50-Frame Beam Kinetics",
        body: "MACE removal energies predict exact site loss ordering (2.2% → 7.2% → 12.0% → 19.9%) and 1.54× Si enrichment on receding pore rims.",
      },
    ];
    vals.forEach((v, idx) => {
      const vx = 0.55 + idx * 3.1;
      addCard(s, pres, C, { x: vx, y: 4.5, w: 2.93, h: 2.38, fill: C.background2, name: `ValCard_${idx}` });
      s.addText(v.num, {
        x: vx + 0.16,
        y: 4.64,
        w: 2.6,
        h: 0.28,
        fontSize: 13,
        bold: true,
        color: v.col,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: `ValNum_${idx}`,
      });
      s.addText(v.head, {
        x: vx + 0.16,
        y: 4.96,
        w: 2.6,
        h: 0.3,
        fontSize: 13,
        bold: true,
        color: C.text1,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: `ValHead_${idx}`,
      });
      s.addText(v.body, {
        x: vx + 0.16,
        y: 5.32,
        w: 2.6,
        h: 1.46,
        fontSize: 11.1,
        color: C.text1,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: `ValBody_${idx}`,
      });
    });

    s.addNotes(
      "Slide 12 consolidates every quantitative force-field parameter across STEM, Tersoff, MACE, and UrsaDFT-PW PBE, backed by four independent validation checks."
    );
  }

  // --- Slide 13: Dark Sandwich Conclusion Slide ---
  {
    const s = pres.addSlide({ masterName: "DARK_SUMMARY", sectionTitle: "Findings" });
    addSlideHeader(s, C, "8. KEY SCIENTIFIC FINDINGS & CONCLUSIONS", "What Atomic STEM Can — and Cannot — Teach a Force Field", true);

    const pillars = [
      {
        n: "1",
        col: C.accent1,
        head: "Clean Microscopy Before Physics",
        body: "Affine honeycomb calibration, 16-strip row registration, t → t+1 Si confirmation, and the true 2.15 Å Si–C valley uncover a +7.8σ 5-shell static strain field while proving naive Boltzmann inversion fails 14× (3.25 vs. 46.0 eV/Å²).",
      },
      {
        n: "2",
        col: C.accent2,
        head: "100 kV Beam Physics Drives Evolution",
        body: "Relativistic knock-on kinematics (T_max = 20.1 eV for C vs. 8.6 eV for Si) paired with MACE removal energies quantitatively explain 9× faster edge etching, 5.4× Si-catalyzed C loss (E_vac drops 7.2 eV), and 1.54× Si enrichment on pore rims.",
      },
      {
        n: "3",
        col: C.accent6,
        head: "Match Complexity to Data Budget",
        body: "Pair & EAM potentials are mechanically floppy (G_2D ≈ 0.3 N/m). Compact Tersoff (5 active Si–C params) is the low-data inverse sweet spot. Fine-tuning 9M-param MACE on 50 noisy static frames causes −26% noise-softening without DFT anchors.",
      },
      {
        n: "4",
        col: C.accent3,
        head: "Hybrid Low-Noise + 3D Anchoring Wins",
        body: "Low-noise STEM strain + 100 kV beam bounds recover PBE's elastic field and MACE's 9.1 eV bulk-Si binding energy (zero DFT targets), while a light 3D DFT anchor breaks 2D Pythagorean degeneracy — yielding fully validated U(r) & F(r).",
      },
    ];

    pillars.forEach((p, idx) => {
      const col = idx % 2;
      const row = Math.floor(idx / 2);
      const px = 0.6 + col * 6.2;
      const py = 1.38 + row * 2.56;
      s.addShape(pres.ShapeType.roundRect, {
        x: px,
        y: py,
        w: 5.9,
        h: 2.32,
        fill: { color: "283643" },
        line: { color: p.col, width: 1.2 },
        rectRadius: 0.08,
        objectName: `FinalCard_${idx}`,
      });
      addBadge(s, pres, C, { x: px + 0.24, y: py + 0.22, size: 0.4, label: p.n, fill: p.col });
      s.addText(p.head, {
        x: px + 0.78,
        y: py + 0.26,
        w: 4.9,
        h: 0.36,
        fontSize: 15.8,
        bold: true,
        color: C.background1,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: `FinalHead_${idx}`,
      });
      s.addText(p.body, {
        x: px + 0.24,
        y: py + 0.76,
        w: 5.42,
        h: 1.42,
        fontSize: 12.6,
        color: C.background2,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: `FinalBody_${idx}`,
      });
    });

    s.addText(
      "Reproducible artifacts:  analysis/tiled.py · dft/ (UrsaDFT-PW PBE) · mlip/mace_curves.py · ladder/step1–step6 · results/figures/",
      {
        x: 0.6,
        y: 6.68,
        w: 11.4,
        h: 0.3,
        fontSize: 11,
        italic: true,
        color: C.accent5,
        align: "left",
        valign: "top",
        margin: 0,
        isTextBox: true,
        objectName: "ReproLine",
      }
    );

    s.addNotes(
      "Slide 13 closes with our four core scientific conclusions and points to the complete reproducible codebase covering STEM analysis, UrsaDFT-PW PBE, MACE-OMAT-0, and the 4-rung inverse-modeling ladder."
    );
  }

  await pres.writeFile({ fileName: OUT_PPTX });
  await applyTheme(OUT_PPTX, THEME);
  console.log("Built and themed v2:", OUT_PPTX);
}

build().catch((err) => {
  console.error(err);
  process.exit(1);
});
