"use strict";
// Animation for the submission video: 1920 x 1080, drawn again from nothing for every time t (seconds).
// renderAt(t) is the only entry point; there are no timers and no CSS transitions, so every frame can be repeated.
// Everything that may change on Thursday morning (times, words, scene run) is in CONFIG.
// MCP logo: Model Context Protocol project (github.com/modelcontextprotocol/docs, favicon.svg, MIT licence),
// taken from Wikimedia Commons, File:Model_Context_Protocol_logo.svg; a trademark of its owner.

const CONFIG = {
  fps: 30,
  duration: 116.8,                            // version 8: the recording from 3.40 s to 120.20 s (after the spoken count, before the stop)
  // start of each part, seconds; the scene is laid over by join.ps1 from part.scene for scene.length seconds
  // version 8 (2026-12-17): every time below follows the users' voice recording (Recording_Candidate0, cut from 3.40 s);
  // word times from video/transcribe.py; the table is in knowledge_base/plans/2026-12-17-video-plan.md
  part: { hook: 0, agent: 7.8, mcp: 10.8, quality: 20.7, tuning: 40.6, overview: 52.4, scene: 55.5, final: 102.2 },
  tools: ["Quality check", "Tuning", "Tip alarm", "Tip shape", "Report"],
  hectorName: "Hector",                       // label below Hector's feet; "" hides it
  webcamBox: true,                            // empty box where the webcam inset is laid over later

  // all times below are seconds after the start of their part
  hook: { marks: [{ word: "Tip", at: 4.45 }, { word: "Noise", at: 5.0 }, { word: "Settings", at: 5.65 }] },
  agent: {
    enter: [0.0, 1.0],
    hector: { lines: ["Help me!"], from: 0.8, to: 1.85 },
    reply: { lines: ["Say no more."], from: 1.95, to: 3.5 }
  },
  mcp: { logoAt: 0.75, word: "MCP", boxAt: 4.7, wrenchAt: 6.0, shrink: [7.2, 9.7] },
  quality: {
    badge: "REAL SCAN, Nanosurf",
    challenge: "Challenge 1.12", label: "Scan quality\u2003Clara_B_3",       // drawn over the picture's own small label
    line: "Scan from the data of challenge 1.12, Nanosurf",
    steps: [4.9, 12.6],                       // the sketch appears, then the 15 nm box with the headline
    bubbles: [{ lines: ["Trust this", "down to 15 nm."], size: 24, from: 15.3, to: 19.6 }],
    score: { title: "Image quality score", value: "15 nm", words: ["smallest", "reliable detail"], note: "tip error unknown" },   // our box, third step
    zoomOut: { centre: [1510, 290], to: 3, time: 0.8 }                 // into the feedback-lag label, as the tuning slide comes
  },
  overview: {                                 // the quality slide once more, then into the tip of its sketch
    zoomAt: 1.5, centre: [1290, 250], to: 6
  },
  tuning: {
    wrenchAt: 0.5,
    badge: "SIMULATION",
    line: "Two separate results, each against a constant speed",
    a: { title: "Tuning", sub: "goal: same quality in less scan time", rows: ["default settings", "tuned"],
         tunes: "Our tuning loop sets gains (Ki, Kp), setpoint and scan speed, guided by the quality score",
         range: [1.4, 2.8], inner: ["2.8 times less", "1.4 times less"], value: ["same error,", "1.4 to 2.8 times less scan time"], axis: "scan time, default settings = 1", grow: [3.9, 6.4] },
    b: { title: "Variable speed", sub: "equal error, structured samples", rows: ["constant speed", "variable speed"], factor: 2,
         tunes: "Our speed planner decides line by line where to scan slow and where fast",
         value: "about half the scan time", axis: "scan time, constant speed = 1", grow: [8.6, 10.4] },
    note: "", noteAt: 10.6,                    // users, 2026-12-17: the note "The recorded scene uses a constant, tuned speed." is dropped (version 9); the report states it
    bubbles: [{ lines: ["Same quality,", "faster."], size: 24, from: 6.9, to: 11.4 }]
  },
  scene: {
    length: 46.7,                             // h24_net_v8.mp4: 4 s still start, track B's 35 s, the pause before the decision held 7.7 s more
    run: "h24_net",
    // seconds from the start of the scene video (track B); shape = lopsided shape visible; error = tip shape error in nm
    // without and with the estimate, for the final screen. Only h24's pair is track B's wording; h29's delivered tip is 6.7.
    runs: {
      h24: { alarm: 10.2, hold: 13.1, decision: [16.1, 19.6], shape: 22.9, truth: 31.0, error: [7.5, 1.8] },
      h21: { alarm: 10.6, hold: 16.4, decision: [19.4, 22.9], shape: 15.7, truth: 31.0, error: [7.5, 2.0] },
      h25: { alarm: 10.6, hold: 13.5, decision: [16.5, 20.0], shape: 21.9, truth: 31.0, error: [7.5, 2.1] },
      h29: { alarm: 10.2, hold: 13.1, decision: [16.1, 19.6], shape: 21.8, truth: 31.0, error: [6.7, 2.5] },
      h22: { alarm: 10.0, hold: 15.8, decision: [18.8, 22.3], shape: 15.4, truth: 31.0, error: [7.5, 3.0] },
      g1_lopsided: { alarm: 9.9, hold: 12.8, decision: [15.8, 19.3], shape: 21.9, truth: 31.0, error: [7.65, 2.1] },
      // network versions (free-shape network, new runs of the agent, 2026-12-17); tip: source named on the free line
      // h24_net for `h24_net_v8.mp4`: track B's times plus the 4 s still start (quality number, tip blue = shape, alarm,
      // hold); the decision PAGE of the scene shows from 26.9 to 30.4 s, the truth page from 42.7 s. `decision` here is
      // when the VOICE speaks of the decision (Report tile and bubble); `lines` = [from, tool, text key] by the voice.
      h24_net: { quality: 7.67, alarm: 15.0, hold: 18.2, decision: [34.6, 39.3], shape: 10.9, truth: 42.7, error: [7.5, 0.9], tip: "network",
                 lines: [[0, 1, "lineTuned"], [7.67, 0, "lineQuality"], [10.9, 3, "src"], [15.0, 2, "lineAlarm"], [18.2, 3, "src"],
                         [23.6, 0, "lineNewQuality"], [33.2, 4, "lineDecision"], [40.2, 3, "src"], [42.7, 3, "lineTruth"]] },
      // h21_net: shape is NOT confirmed for the new scene style (tip grey until the first estimate)
      h21_net: { alarm: 11.4, hold: 17.8, decision: [18.8, 22.3], shape: 12.4, truth: 31.0, error: [7.6, 0.8], tip: "network" }
    },
    lineBefore: "Live scan, simulated microscope",
    lineAlarm: "The agent gets notified",
    tipSource: "classical",
    tipSourceText: { classical: "Tip picture: reconstructed from the scan lines",
                     network: "Tip picture: estimated by our neural network" },
    lineTruth: "The true tip is used only on this page, as a check",
    lineDecision: "The agent decides if the goal demands a tip change",
    lineTuned: "Settings for this scan: chosen with the tuning tool",
    lineQuality: "Quality is estimated while the scan runs",
    lineNewQuality: "New quality determined",
    bubble: { lines: ["I decide", "what to do."], size: 25, before: 0.2, after: 0.5 }
  },
  final: {
    grow: [0.0, 1.5],
    bubble: { lines: ["I decide, with your tools."], from: 1.7, to: 4.4 },
    fly: [4.0, 5.6], happyAt: 5.3, listAt: 7.1, rowStep: 1.15, belowAt: 0.4,     // belowAt: tour, address, names and credits, seconds after the list starts
    rows: [
      "Noise estimate checked on 33 pairs of real repeat scans",
      "Same image error, 1.4 to 2.8 times less scan time (simulation)",
      "30 of 40 tip changes found, organisers' baseline 2 (simulated validation scans)",
      null,                                   // tip shape: built from the scene run's error pair, see finalRow()
      "Right decision in 30 of 36 runs, fixed rule 24 (simulation)"
    ],
    tipRow: "Worn tip, shape error {without} nm without estimate, {with} nm with it (chosen simulated scan)",
    order: [0, 1, 3, 2, 4],                   // rows of the last slide, as indices into tools: tip shape before tip alarm
    challenge: ["1.12", "1.12", "3.10", "3.10", "3.10"],     // small box right of each tool name, in the order of tools
    wave: 3.6,                                // seconds at the very end in which Hector and the agent wave, one swing a second
    tour: "Details: guided tour in the repository",
    repo: "github.com/TimS57gtw/MiniMagic_MicHack26",
    names: "Tim Seifert, Niclas Tim Przibylla",
    credit: "Microscopy Hackathon, challenges 3.10 (Mohtadin Hashemi, Auburn University) and 1.12 (Hector Corte-Leon, Hans Gunstheimer, Nanosurf).",
    credit2: "Real scans: data of challenge 1.12, Nanosurf. MCP logo: Model Context Protocol project, MIT licence."
  }
};

// ---------------------------------------------------------------------------------------------- helpers
const INK = "#1a1a1a", BLUE = "#2580e0", PALE = "#a9cdf3", SOFT = "#6b6b6b", FAINT = "#c4c4c4", GREY = "#e4e4e4", W = 5;
const FONT = "'Segoe UI', 'Helvetica Neue', Arial, sans-serif";
const CONTENT = { w: 1690, h: 950 };
const RAIL = { x: 1805, head: [1805, 118, 56], logo: [1805, 354, 78], wrench: i => [1805, 464 + 92 * i, 76] };
const STAGE_A = { ground: 930, hector: 850, agent: 1210, logo: [1520, 600, 150], wrench: [1740, 424, 124] };
const STAGE_B = { ground: 930, hector: 420, agent: 860, logo: [1180, 600, 150], wrench: i => [1340 + 92 * i, 600, 76],
                  fly: i => [420 + [-184, -92, 0, 92, 184][i], 930 + [-500, -560, -590, -560, -500][i], 76] };
const SCENE_FADE = { in: 0.3, out: 0.5 };     // seconds; the same two numbers are the defaults of join.ps1
const BODY_TO_HEAD = 0.567;                   // scale at which the agent's body is as wide as the head on the rail

const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const lerp = (a, b, p) => a + (b - a) * p;
const lerp3 = (a, b, p) => [lerp(a[0], b[0], p), lerp(a[1], b[1], p), lerp(a[2], b[2], p)];
const ease = p => (p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2);
const lin = (t, a, b) => clamp((t - a) / (b - a));
const ramp = (t, a, b) => ease(lin(t, a, b));
const back = p => 1 + 2.70158 * Math.pow(p - 1, 3) + 1.70158 * Math.pow(p - 1, 2);
const pop = (t, at, d = 0.4) => (t < at ? 0 : back(lin(t, at, at + d)));
const win = (t, from, to, d = 0.3) => Math.min(lin(t, from, from + d), 1 - lin(t, to - d, to));
const f = x => Math.round(x * 100) / 100;
// Everything that is put into markup goes through esc(); values from the address are either numbers, or keys that are
// looked up in CONFIG (run, tip), or go through esc() (scenedir).
const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");

const G = (inner, o = {}) => {
  const { x = 0, y = 0, s = 1, a = 1, r = 0 } = o;
  if (a <= 0.003 || s <= 0.003 || !inner) return "";
  return `<g transform="translate(${f(x)},${f(y)}) rotate(${f(r)}) scale(${f(s)})"${a < 0.997 ? ` opacity="${f(a)}"` : ""}>${inner}</g>`;
};
const st = (fill, ink = INK, w = W) => `fill="${fill}" stroke="${ink}" stroke-width="${w}" stroke-linejoin="round" stroke-linecap="round"`;
const path = (d, ink = INK, w = W, extra = "") =>
  `<path d="${d}" fill="none" stroke="${ink}" stroke-width="${w}" stroke-linecap="round" stroke-linejoin="round" ${extra}/>`;
const limb = (d, fill, width) => path(d, INK, width + 2 * W) + path(d, fill, width);
const text = (x, y, s, size, weight = 400, fill = INK, anchor = "start") =>
  `<text x="${f(x)}" y="${f(y)}" font-family="${FONT}" font-size="${size}" font-weight="${weight}" fill="${fill}" text-anchor="${anchor}">${esc(s)}</text>`;
const partLine = (a, b, p, ink, w) => (p <= 0 ? "" : path(`M${a[0]},${a[1]} L${f(lerp(a[0], b[0], p))},${f(lerp(a[1], b[1], p))}`, ink, w));

// ---------------------------------------------------------------------------------------------- figures (style A)
function hectorBody(happy, wave = 0) {        // origin: between the feet; wave = degrees the raised forearm swings
  let s = limb("M-22,-150 L-24,-16", INK, 30) + limb("M22,-150 L24,-16", INK, 30);
  s += `<ellipse cx="-34" cy="-8" rx="27" ry="12" ${st(INK)}/><ellipse cx="34" cy="-8" rx="27" ry="12" ${st(INK)}/>`;
  s += limb("M-52,-318 L-68,-236 L-60,-172", "#ffffff", 28) + `<circle cx="-60" cy="-160" r="13" ${st("#ffffff")}/>`;
  s += `<path d="M-58,-336 Q0,-352 58,-336 L74,-126 Q0,-112 -74,-126 Z" ${st("#ffffff")}/>`;
  s += path("M0,-300 L0,-122", INK, 3.5) + path("M-22,-342 L0,-300 L22,-342", INK, 3.5) + path("M26,-214 h28", INK, 3.5);
  s += `<circle cx="0" cy="-392" r="50" ${st("#ffffff")}/>`;
  s += `<path d="M-50,-398 Q-50,-454 0,-450 Q50,-454 50,-398 Q30,-430 0,-426 Q-30,-430 -50,-398 Z" ${st(INK)}/>`;
  s += `<circle cx="-18" cy="-390" r="5.5" fill="${INK}"/><circle cx="17" cy="-390" r="5.5" fill="${INK}"/>`;
  if (happy) {
    s += path("M-17,-370 q17,17 34,0", INK, 4.5);
    const c = Math.cos(wave * Math.PI / 180), n = Math.sin(wave * Math.PI / 180), turn = (x, y) => [f(92 + x * c - y * n), f(-268 + x * n + y * c)];
    const e = turn(20, -62), h = turn(23, -74);
    s += limb(`M52,-318 L92,-268 L${e[0]},${e[1]}`, "#ffffff", 28) + `<circle cx="${h[0]}" cy="${h[1]}" r="13" ${st("#ffffff")}/>`;
  } else {
    s += path("M-29,-408 l16,-6", INK, 4.5) + path("M8,-413 l18,6", INK, 4.5) + path("M-15,-366 q7,-8 15,0 q7,8 15,0", INK, 4.5);
    s += limb("M52,-318 L92,-268 L66,-398", "#ffffff", 28) + `<circle cx="62" cy="-410" r="13" ${st("#ffffff")}/>`;
  }
  return s;
}

function hectorName() {                       // below the ground line, centred under the feet
  return CONFIG.hectorName ? text(0, 42, CONFIG.hectorName, 30, 600, INK, "middle") : "";
}

function questionMarks(t, scales, fade) {     // above Hector's head; origin as hectorBody
  const place = [[-128, -520, -14, 84], [0, -585, 0, 100], [132, -520, 14, 84]];
  let s = "";
  CONFIG.hook.marks.forEach((m, i) => {
    const [qx, qy, rot, size] = place[i], bob = 4 * Math.sin(2 * Math.PI * (t * 0.45 + i / 3));
    s += G(text(0, 0, "?", size, 700, BLUE, "middle") + text(0, 34, m.word, 26, 600, INK, "middle"),
           { x: qx, y: qy + bob, r: rot, s: scales[i], a: fade });
  });
  return s;
}

const HEAD_Y = 179;                           // height of the centre of the agent's face above its feet

// The agent as ONE figure. m = 0: whole body as on a stage; m = 1: only the round head as on the rail (drawn at
// BODY_TO_HEAD it is the head of the layout sketch). extras = opacity of arms and feet. Origin: between the feet.
function agentFigure(m = 0, extras = 1, wave = 0) {     // wave = degrees by which the right arm is turned up
  const top = lerp(-292, -271, m), wide = lerp(-142, -179, m), low = lerp(-20, -87, m);
  const c1 = lerp(70, 56, m), up = lerp(70, 41, m), dn = lerp(80, 51, m), c2 = lerp(62, 56, m);
  const sw = lerp(W, 8.2, m), se = lerp(W, 7.4, m), sa = lerp(7, 8.2, m);      // lines grow as the figure gets small
  let s = "";
  if (extras > 0.003) {
    let x = `<ellipse cx="-40" cy="-9" rx="31" ry="14" ${st("#ffffff")}/><ellipse cx="40" cy="-9" rx="31" ry="14" ${st("#ffffff")}/>`;
    x += limb("M-82,-170 Q-138,-190 -130,-252", "#ffffff", 24) + `<circle cx="-130" cy="-258" r="15" ${st("#ffffff")}/>`;
    x += `<g transform="rotate(${f(wave)} 82 -170)">` + limb("M82,-170 Q132,-176 152,-206", "#ffffff", 24) + `<circle cx="154" cy="-211" r="15" ${st("#ffffff")}/></g>`;
    s += G(x, { a: extras });
  }
  const stalks = [[-45, lerp(-268, -251, m), lerp(-72, -76, m), lerp(-338, -317, m)], [0, lerp(-286, -268, m), 0, lerp(-366, -340, m)],
                  [45, lerp(-268, -251, m), lerp(72, 76, m), lerp(-338, -317, m)]];
  for (const [x0, y0, x1, y1] of stalks)
    s += path(`M${f(x0)},${f(y0)} L${f(x1)},${f(y1)}`, INK, f(sa)) + `<circle cx="${f(x1)}" cy="${f(y1)}" r="18" ${st(BLUE, INK, f(sw))}/>`;
  s += `<path d="M0,${f(top)} C${f(c1)},${f(top)} 102,${f(top + up)} 102,${f(wide)} C102,${f(wide + dn)} ${f(c2)},${f(low)} 0,${f(low)} `
    + `C${f(-c2)},${f(low)} -102,${f(wide + dn)} -102,${f(wide)} C-102,${f(top + up)} ${f(-c1)},${f(top)} 0,${f(top)} Z" ${st("#ffffff", INK, f(sw))}/>`;
  s += `<ellipse cx="-34" cy="-192" rx="24" ry="30" ${st("#ffffff", INK, f(se))}/><ellipse cx="34" cy="-192" rx="24" ry="30" ${st("#ffffff", INK, f(se))}/>`;
  s += `<circle cx="-27" cy="-187" r="${f(lerp(10, 10.7, m))}" fill="${INK}"/><circle cx="41" cy="-187" r="${f(lerp(10, 10.7, m))}" fill="${INK}"/>`;
  return s + path("M-30,-138 q30,26 60,0", INK, f(se));
}
const agentBody = () => agentFigure(0, 1);

function mcpLogo() {                          // origin: centre; 180 wide at scale 1
  return `<g transform="translate(-90,-90)" stroke="${INK}" stroke-width="13" stroke-linecap="round" fill="none">`
    + `<path d="M18 84.8528L85.8822 16.9706C95.2548 7.59798 110.451 7.59798 119.823 16.9706V16.9706C129.196 26.3431 129.196 41.5391 119.823 50.9117L68.5581 102.177"/>`
    + `<path d="M69.2652 101.47L119.823 50.9117C129.196 41.5391 144.392 41.5391 153.765 50.9117L154.118 51.2652C163.491 60.6378 163.491 75.8338 154.118 85.2063L92.7248 146.6C89.6006 149.724 89.6006 154.789 92.7248 157.913L105.331 170.52"/>`
    + `<path d="M102.853 33.9411L52.6482 84.1457C43.2756 93.5183 43.2756 108.714 52.6482 118.087V118.087C62.0208 127.459 77.2167 127.459 86.5893 118.087L136.794 67.8822"/></g>`;
}

// What is drawn inside a tool's tile (124 wide, origin at its centre): the tool's own symbol, bold enough for the rail,
// and a small wrench in the bottom right corner. Order as CONFIG.tools: quality check, tuning, tip alarm, tip shape, report.
function toolMarks(i, ink) {
  const p = (d, w = 7) => path(d, ink, w);
  let s = "";
  if (i === 0) s = p("M-46,-6 L-35,-28 L-24,8 L-13,-36 L-2,12 L9,-22 L19,2 L29,-28 L40,-8");                 // noisy profile
  else if (i === 1) s = `<circle cx="-10" cy="-4" r="28" ${st("#ffffff", ink, 7)}/>` + p("M-10,-32 V-45 M-20,-47 H0") + p("M-10,-4 L4,-19");   // stopwatch
  else if (i === 2) s = `<path d="M-8,-44 L27,17 L-43,17 Z" ${st("#ffffff", ink, 7)}/>` + p("M-8,-23 V-4") + `<circle cx="-8" cy="7" r="4.5" fill="${ink}"/>`;   // warning
  else if (i === 3) s = `<path d="M-32,-46 L16,-46 L-3,4 Q-8,13 -13,4 Z" ${st("#ffffff", ink, 7)}/>` + p("M-46,26 H18");   // tip over a surface
  else s = `<path d="M-42,-48 H0 L14,-34 V22 H-42 Z" ${st("#ffffff", ink, 7)}/>` + p("M0,-48 V-34 H14", 5) + p("M-30,-18 H2 M-30,-4 H2 M-30,10 H-12", 6);   // written page
  s += `<g transform="translate(39,39) rotate(-45)">` + path("M-17,0 H4", ink, 9) + `<circle cx="10" cy="0" r="9.5" ${st("#ffffff", ink, 6)}/>`
    + path("M11,0 H23", "#ffffff", 7) + `</g>`;                                                                // small wrench
  return s;
}

function toolTile(i, active) {                // origin: centre; 124 wide at scale 1
  const ink = active ? BLUE : INK;
  return `<rect x="-62" y="-62" width="124" height="124" rx="28" ${st("#ffffff", ink, active ? 7 : W)}/>` + toolMarks(i, ink);
}

function bubble(x, y, w, h, lines, size, tail) {          // tail = point the bubble speaks from; above, below or left of the box
  const r = Math.min(24, h / 2 - 2), [tx, ty] = tail;
  let s = `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" ${st("#ffffff", INK, 4)}/>`;
  if (ty > y + h) {
    const bx = clamp(tx + 20, x + r + 16, x + w - r - 16);
    s += `<path d="M${bx - 16},${y + h - 3} L${tx},${ty} L${bx + 16},${y + h - 3} Z" fill="#ffffff"/>` + path(`M${bx - 16},${y + h} L${tx},${ty} L${bx + 16},${y + h}`, INK, 4);
  } else if (ty < y) {
    const bx = clamp(tx, x + r + 16, x + w - r - 16);
    s += `<path d="M${bx - 14},${y + 3} L${tx},${ty} L${bx + 14},${y + 3} Z" fill="#ffffff"/>` + path(`M${bx - 14},${y} L${tx},${ty} L${bx + 14},${y}`, INK, 4);
  } else {
    const by = clamp(ty, y + r + 14, y + h - r - 14);
    s += `<path d="M${x + 3},${by - 14} L${tx},${ty} L${x + 3},${by + 14} Z" fill="#ffffff"/>` + path(`M${x},${by - 14} L${tx},${ty} L${x},${by + 14}`, INK, 4);
  }
  const lh = size * 1.25, y0 = y + h / 2 - (lines.length - 1) * lh / 2 + size * 0.35;
  lines.forEach((ln, i) => { s += text(x + w / 2, y0 + i * lh, ln, size, 600, INK, "middle"); });
  return s;
}
const bubbleAt = (a, x, y, w, h, lines, size, tail) =>     // grows a little while it fades in
  G(bubble(-w / 2, -h / 2, w, h, lines, size, [tail[0] - x - w / 2, tail[1] - y - h / 2]), { x: x + w / 2, y: y + h / 2, s: lerp(0.92, 1, a), a });

function railBubble(a, lines, size) {
  const h = lines.length * size * 1.25 + 30;
  return bubbleAt(a, 1706, 196, 198, h, lines, size, [1805, 180]);
}

function badge(right, y, label) {
  const w = label.length * 13.6 + 40;
  return `<rect x="${f(right - w)}" y="${y}" width="${f(w)}" height="46" rx="8" ${st("#ffffff", INK, 3)}/>` + text(right - w / 2, y + 31, label, 23, 600, INK, "middle");
}

function furniture() {                        // table, AFM and monitor of the first stage
  const g0 = STAGE_A.ground, tx = 70, tw = 620, th = 250;
  let s = `<rect x="${tx + 24}" y="${g0 - th}" width="20" height="${th}" ${st("#ffffff")}/><rect x="${tx + tw - 44}" y="${g0 - th}" width="20" height="${th}" ${st("#ffffff")}/>`;
  s += `<rect x="${tx}" y="${g0 - th - 18}" width="${tw}" height="20" rx="6" ${st("#ffffff")}/>`;
  let a = `<rect x="10" y="-232" width="46" height="196" rx="6" ${st("#ffffff")}/><rect x="10" y="-256" width="204" height="54" rx="12" ${st("#ffffff")}/>`;
  a += `<rect x="150" y="-204" width="56" height="34" rx="5" ${st("#ffffff")}/>` + path("M184,-170 L146,-116", INK, 6) + `<path d="M137,-118 L155,-118 L146,-96 Z" ${st(INK)}/>`;
  a += `<rect x="0" y="-40" width="262" height="40" rx="8" ${st("#ffffff")}/><rect x="88" y="-70" width="116" height="30" rx="4" ${st("#ffffff")}/>`;
  a += `<rect x="96" y="-84" width="100" height="14" rx="3" ${st("#f5a623")}/>`;
  let m = `<rect x="88" y="-62" width="24" height="52" ${st("#ffffff")}/><rect x="52" y="-14" width="96" height="14" rx="7" ${st("#ffffff")}/>`;
  m += `<rect x="-10" y="-222" width="220" height="164" rx="12" ${st("#ffffff")}/><use href="#img_screen" x="4" y="-208"/>`;
  return s + G(a, { x: 110, y: g0 - 268 }) + G(m, { x: 440, y: g0 - 268 });
}

// ---------------------------------------------------------------------------------------------- time
const P = CONFIG.part;
const run = () => CONFIG.scene.runs[CONFIG.scene.run];
const sceneEnd = () => P.scene + CONFIG.scene.length;
const toolTimes = () => [P.mcp + CONFIG.mcp.wrenchAt, P.tuning + CONFIG.tuning.wrenchAt, P.scene + run().alarm, P.scene + run().shape, P.scene + run().decision[0]];
const shrink = t => ramp(t, P.mcp + CONFIG.mcp.shrink[0], P.mcp + CONFIG.mcp.shrink[1]);     // stage A to rail
const grow = t => ramp(t, P.final + CONFIG.final.grow[0], P.final + CONFIG.final.grow[1]);   // rail to stage B
const fly = t => ramp(t, P.final + CONFIG.final.fly[0], P.final + CONFIG.final.fly[1]);      // wrenches to Hector
const stageBOut = t => 1 - ramp(t, P.final + CONFIG.final.listAt - 0.7, P.final + CONFIG.final.listAt + 0.1);
const railness = t => (t >= P.final ? 1 - grow(t) : shrink(t));                             // 1 = chain sits on the rail

// ---------------------------------------------------------------------------------------------- layers
function stageA(t) {
  const out0 = P.mcp + CONFIG.mcp.shrink[0], a = ramp(t, 0, 0.7) * (1 - ramp(t, out0, out0 + 1.0));
  if (a <= 0.003) return "";
  const scales = CONFIG.hook.marks.map(m => pop(t, P.hook + m.at));
  let s = path(`M50,${STAGE_A.ground} H1870`, INK, 3) + furniture();
  s += G(hectorBody(false) + hectorName() + questionMarks(t, scales, 1), { x: STAGE_A.hector, y: STAGE_A.ground });
  return G(s, { a });
}

function stageB(t) {
  if (t < P.final - SCENE_FADE.out) return "";
  const a = ramp(t, P.final - SCENE_FADE.out, P.final + 0.5) * stageBOut(t);   // already there under the fading scene
  if (a <= 0.003) return "";
  const h = ramp(t, P.final + CONFIG.final.happyAt, P.final + CONFIG.final.happyAt + 0.5);
  const marks = 1 - ramp(t, P.final + CONFIG.final.fly[0], P.final + CONFIG.final.fly[0] + 0.9);
  let body = (h < 1 ? hectorBody(false) : "") + G(hectorBody(true), { a: h }) + hectorName() + questionMarks(t, [1, 1, 1], marks);
  return G(path(`M50,${STAGE_B.ground} H1680`, INK, 3) + G(body, { x: STAGE_B.hector, y: STAGE_B.ground }), { a });
}

function tuningContent(t) {
  const C = CONFIG.tuning, T0 = P.tuning, x0 = 440, WB = 980, H = 54;
  const bar = (y, w, fill) => `<rect x="${x0}" y="${y}" width="${f(w)}" height="${H}" ${st(fill, INK, 3)}/>`;
  const head = (y, b) => `<text x="90" y="${y}" font-family="${FONT}" font-size="46" font-weight="700" fill="${INK}">${esc(b.title)}`
    + `<tspan font-size="30" font-weight="400" fill="${SOFT}" dx="20">${esc(b.sub)}</tspan></text>`;
  const axis = (y, label) => path(`M${x0},${y} H${x0 + WB} M${x0},${y - 8} v16 M${x0 + WB},${y - 8} v16`, INK, 3)
    + text(x0, y + 34, "0", 24, 400, SOFT, "middle") + text(x0 + WB, y + 34, "1", 24, 400, SOFT, "middle") + text(x0 + WB / 2, y + 34, label, 24, 400, SOFT, "middle");
  let s = `<rect width="${CONTENT.w}" height="${CONTENT.h}" fill="#ffffff"/>` + badge(CONTENT.w - 36, 30, C.badge);

  const pa = ramp(t, T0 + C.a.grow[0], T0 + C.a.grow[1]), da = lin(t, T0 + C.a.grow[1] - 0.2, T0 + C.a.grow[1] + 0.4);
  const w1 = lerp(WB, WB / C.a.range[0], pa), w2 = lerp(WB, WB / C.a.range[1], pa);
  s += head(130, C.a) + text(90, 178, C.a.tunes, 28, 400, SOFT);
  s += text(x0 - 22, 264, C.a.rows[0], 28, 400, INK, "end") + bar(226, WB, GREY);
  s += text(x0 - 22, 342, C.a.rows[1], 28, 600, INK, "end") + bar(304, w1, PALE) + bar(304, w2, BLUE);
  s += G(text(x0 + w1 + 26, 328, C.a.value[0], 30, 700, BLUE) + text(x0 + w1 + 26, 364, C.a.value[1], 30, 700, BLUE), { a: da });
  if (C.a.inner) s += G(text(x0 + w2 / 2, 341, C.a.inner[0], 24, 600, "#ffffff", "middle") + text(x0 + (w1 + w2) / 2, 341, C.a.inner[1], 24, 600, INK, "middle"), { a: da });   // the two ends of the range, inside the bar
  s += axis(388, C.a.axis);

  const pb = ramp(t, T0 + C.b.grow[0], T0 + C.b.grow[1]), db = lin(t, T0 + C.b.grow[1] - 0.2, T0 + C.b.grow[1] + 0.4);
  const wb = lerp(WB, WB / C.b.factor, pb), bIn = lin(t, T0 + C.b.grow[0] - 1.0, T0 + C.b.grow[0] - 0.4);
  let b = head(530, C.b) + text(90, 578, C.b.tunes, 28, 400, SOFT) + text(x0 - 22, 660, C.b.rows[0], 28, 400, INK, "end") + bar(622, WB, GREY);
  b += text(x0 - 22, 738, C.b.rows[1], 28, 600, INK, "end") + bar(700, wb, BLUE);
  b += G(text(x0 + wb + 28, 740, C.b.value, 36, 700, BLUE), { a: db }) + axis(784, C.b.axis);
  s += G(b, { a: bIn });
  s += G(text(90, 896, C.note, 28, 400, SOFT), { a: lin(t, T0 + C.noteAt, T0 + C.noteAt + 0.5) });
  return s;
}

function sceneFrame(t) { return Math.min(Math.round(CONFIG.scene.length * CONFIG.fps), Math.floor((t - P.scene) * CONFIG.fps + 1e-6) + 1); }
function sceneUrl(t) { return `${SCENEDIR.replace(/[\\/]$/, "")}/scene_${String(sceneFrame(t)).padStart(5, "0")}.jpg`; }

// Track Q's page for Clara_B_3. It builds up in steps: white covers over parts of the picture fade away. whole = all
// parts at once, without the blue frame (the overview before the scene).
function qualityContent(t, whole) {
  const Qc = CONFIG.quality, T0 = P.quality, sc = Qc.score;
  const cover = (x, y, w, h, a) => (a <= 0.003 ? "" : `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="#ffffff"${a < 0.997 ? ` opacity="${f(a)}"` : ""}/>`);
  const c2 = whole ? 0 : 1 - lin(t, T0 + Qc.steps[0], T0 + Qc.steps[0] + 0.5), c3 = whole ? 0 : 1 - lin(t, T0 + Qc.steps[1], T0 + Qc.steps[1] + 0.5);
  let q = `<rect width="${CONTENT.w}" height="${CONTENT.h}" fill="#ffffff"/><use href="#img_report"/>`;
  q += cover(40, 36, 440, 54, 1) + cover(40, 886, 900, 48, 1);            // the picture's own label and its footer sentence, for good
  q += cover(1050, 596, 630, 282, 1);                                      // the picture's 15 nm box and its tip sentence, for good
  q += cover(750, 180, 930, 393, c2);                                      // sketch with noise, typical height, feedback lag
  q += cover(750, 573, 930, 305, c3) + cover(40, 96, 1320, 80, c3);        // 15 nm box, inset, "No sign of a blunt tip"; headline
  const bw = Qc.challenge.length * 13.6 + 40;
  q += badge(61 + bw, 30, Qc.challenge) + text(61 + bw + 22, 63, Qc.label, 28, 400, SOFT) + badge(CONTENT.w - 36, 30, Qc.badge);
  let o = text(1066, 648, sc.title, 30, 700) + `<rect x="1064" y="672" width="470" height="112" rx="16" fill="#ffffff" stroke="${BLUE}" stroke-width="6"/>`;
  o += text(1090, 752, sc.value, 68, 700) + text(1318, 720, sc.words[0], 28, 400) + text(1318, 756, sc.words[1], 28, 400);
  o += text(1066, 824, sc.note, 24, 400, SOFT);
  q += G(o, { a: 1 - c3 });
  return q;
}

// Content area, zoomed by z around the point c; whatever leaves the area is cut off.
const zoomed = (inner, c, z) => `<g clip-path="url(#contentArea)"><g transform="translate(${c[0]},${c[1]}) scale(${f(z)}) translate(${-c[0]},${-c[1]})">${inner}</g></g>`;

function content(t) {
  const Qc = CONFIG.quality, Ov = CONFIG.overview;
  let s = "";
  // quality slide; at its end the view goes into the feedback-lag label while the tuning slide comes
  const zo = Qc.zoomOut, tuneIn = ramp(t, P.tuning, P.tuning + zo.time);
  const qa = ramp(t, P.quality - 0.5, P.quality + 0.5) * (t < P.tuning + zo.time ? 1 : 0);
  if (qa > 0.003) s += G(zoomed(qualityContent(t, false), zo.centre, lerp(1, zo.to, tuneIn)), { a: qa });
  // overview: the whole quality slide again, then into the tip of its sketch; the scene fades in over it (join.ps1)
  if (t >= P.overview && t < P.scene + SCENE_FADE.in) {
    const z = Math.pow(Ov.to, ease(lin(t, P.overview + Ov.zoomAt, P.scene + SCENE_FADE.in)));
    s += zoomed(qualityContent(t, true), Ov.centre, z);
  }
  const ta = tuneIn * (1 - ramp(t, P.overview, P.overview + 0.5));
  if (ta > 0.003 && t < P.overview + 0.5) s += G(tuningContent(t), { a: ta });
  // The scene fades out over the last stage (join.ps1 fades the scene video the same way); the grey placeholder
  // shows only between the fades.
  if (t >= P.scene && t < sceneEnd()) {
    const u = t - P.scene, len = CONFIG.scene.length;
    if (SCENEDIR) s += G(`<image href="${esc(sceneUrl(t))}" x="0" y="0" width="${CONTENT.w}" height="${CONTENT.h}" preserveAspectRatio="none"/>`,
      { a: Math.min(lin(u, 0, SCENE_FADE.in), 1 - lin(u, len - SCENE_FADE.out, len)) });
    else if (u >= SCENE_FADE.in && u < len - SCENE_FADE.out) s += `<rect width="${CONTENT.w}" height="${CONTENT.h}" fill="#eeeeee"/>`
      + text(CONTENT.w / 2, CONTENT.h / 2, `Scene ${CONFIG.scene.run}, ${CONFIG.scene.length} s: laid over by join.ps1`, 40, 600, SOFT, "middle");
  }
  return s;
}

// Which tool the scene is about at time t, and the sentence beside it; the same tool is lit on the rail.
function sceneLine(t) {
  const r = run(), u = t - P.scene, S = CONFIG.scene, src = S.tipSourceText[S.tipSource] || "";
  if (r.lines) {                                // a schedule set by the voice: the last entry that has begun
    let now = r.lines[0];
    for (const e of r.lines) if (u >= e[0]) now = e;
    return [now[1], now[2] === "src" ? src : S[now[2]]];
  }
  const shape = u >= r.shape, alarm = u >= r.alarm, decided = u >= r.decision[1] + S.bubble.after;
  if (u >= r.truth) return [3, S.lineTruth];
  if (u >= r.decision[0] && !decided) return [4, S.lineDecision];
  if (r.quality !== undefined && u >= r.hold && u < r.decision[0]) return [0, S.lineNewQuality];   // the quality after the tip change
  if (decided) return shape ? [3, src] : [2, S.lineAlarm];
  if (alarm && shape) return r.alarm >= r.shape ? [2, S.lineAlarm] : [3, src];      // the later of the two
  if (alarm) return [2, S.lineAlarm];
  if (shape) return [3, src];
  if (r.quality === undefined) return [null, S.lineBefore];
  return u >= r.quality ? [0, S.lineQuality] : [1, S.lineTuned];      // tuning tool first, then the first quality number
}

function freeLine(t) {                        // the line below the content: active tool and one short sentence
  const row = (tool, words) => (tool === null ? text(60, 1030, words, 30, 400, SOFT)
    : G(toolTile(tool, true), { x: 60, y: 1016, s: 64 / 124 }) + text(110, 1030, CONFIG.tools[tool], 38, 600, BLUE) + text(400, 1030, words, 26, 400, SOFT));
  if (t >= P.scene && t < sceneEnd()) { const [tool, words] = sceneLine(t); return row(tool, words); }
  const tuneIn = ramp(t, P.tuning, P.tuning + CONFIG.quality.zoomOut.time), over = ramp(t, P.overview, P.overview + 0.5);
  const qa = ramp(t, P.quality - 0.5, P.quality + 0.5) * (1 - tuneIn), ta = tuneIn * (1 - over);
  return G(row(0, CONFIG.quality.line), { a: Math.max(qa, t < P.scene ? over : 0) }) + G(row(1, CONFIG.tuning.line), { a: ta });
}

// From a to b along a slight curve: bend = how far (px) the middle bulges to the upper left of a line going right and up.
function arc(a, b, p, bend) {
  const dx = b[0] - a[0], dy = b[1] - a[1], d = Math.hypot(dx, dy) || 1, k = 4 * p * (1 - p) * bend;
  return [lerp(a[0], b[0], p) + (dy / d) * k, lerp(a[1], b[1], p) - (dx / d) * k];
}

// How far agent, logo and wrenches are on the rail (0 = on a stage, 1 = on the rail). They start one after the other,
// so that on the way nothing lies on anything else.
function moves(t) {
  if (t >= P.final) {
    const r = lin(t, P.final + CONFIG.final.grow[0], P.final + CONFIG.final.grow[1]);
    return { agent: 1 - ease(clamp(r / 0.85)), logo: 1 - ease(clamp((r - 0.05) / 0.85)), wrench: 1 - ease(clamp((r - 0.2) / 0.8)) };
  }
  const r = lin(t, P.mcp + CONFIG.mcp.shrink[0], P.mcp + CONFIG.mcp.shrink[1]);
  return { agent: ease(clamp(r / 0.9)), logo: ease(clamp((r - 0.15) / 0.85)), wrench: ease(clamp(r / 0.7)) };
}

function chain(t) {                           // the agent, the MCP logo, the wrenches and the lines between them
  const A = CONFIG.agent, M = CONFIG.mcp;
  if (t < P.agent + A.enter[0]) return "";
  const mv = moves(t), u = fly(t), out = t >= P.final ? stageBOut(t) : 1, late = t >= P.final;
  const onRail = Math.min(mv.agent, mv.logo, mv.wrench), onStage = 1 - Math.max(mv.agent, mv.logo, mv.wrench);
  const times = toolTimes(), order = [0, 1, 2, 3, 4].sort((a, b) => times[a] - times[b] || a - b), slot = i => order.indexOf(i);
  const shown = times.filter(x => t >= x).length, newest = shown ? order[shown - 1] : -1;
  let s = "";

  // lines first, so that everything else lies on them
  if (onRail > 0.85 && shown > 0) {
    const last = RAIL.wrench(shown - 1)[1], prev = shown > 1 ? RAIL.wrench(shown - 2)[1] : RAIL.logo[1];
    const yEnd = lerp(prev, last, lin(t, times[newest], times[newest] + 0.4));
    s += G(path(`M${RAIL.x},150 V${f(yEnd)}`, BLUE, 5), { a: lin(onRail, 0.85, 1) });      // only once all three have arrived
  }
  const L = P.mcp + M.logoAt, B = P.mcp + M.boxAt, Wt = P.mcp + M.wrenchAt;
  if (t < P.quality) {
    const la = 1 - lin(t, P.mcp + M.shrink[0], P.mcp + M.shrink[0] + 0.25);
    s += G(partLine([1364, 719], [1462, 645], lin(t, L - 0.5, L + 0.1), BLUE, 6) + partLine([1578, 540], [1688, 472], lin(t, B - 0.5, B + 0.1), BLUE, 6), { a: la });
  }
  if (late) {
    const xLast = STAGE_B.wrench(Math.max(shown - 1, 0))[0];
    const la = lin(onStage, 0.97, 1) * out;
    s += G(path("M1014,719 L1118,642", BLUE, 6), { a: la });
    s += G(path(`M1256,600 H${f(xLast)}`, BLUE, 6), { a: la * (1 - lin(u, 0, 0.3)) });
  }

  // agent: one figure; on the way to the rail its arms and feet go first, then the body draws up into the head
  const e = ramp(t, P.agent + A.enter[0], P.agent + A.enter[1]), walking = t < P.agent + A.enter[1];
  const stageX = late ? STAGE_B.agent : lerp(2150, STAGE_A.agent, e);
  const hop = walking ? -22 * Math.abs(Math.sin(Math.PI * 4 * lin(t, P.agent + A.enter[0], P.agent + A.enter[1]))) : 0;
  const hp = arc([stageX, 930 + hop - HEAD_Y], [RAIL.head[0], RAIL.head[1]], mv.agent, 90), sc = lerp(1, BODY_TO_HEAD, mv.agent);
  s += G(agentFigure(ramp(mv.agent, 0.15, 0.5), 1 - lin(mv.agent, 0, 0.15)), { x: hp[0], y: hp[1] + HEAD_Y * sc, s: sc, a: out });   // 0.15 of the way = first third of the time

  // MCP logo and the word below it
  if (t >= L) {
    const from = late ? STAGE_B.logo : STAGE_A.logo, lp = arc(from, RAIL.logo, mv.logo, late ? 40 : 60);
    const size = lerp(from[2], RAIL.logo[2], mv.logo), k = t < L + 0.5 ? pop(t, L) : 1;
    if (mv.logo > 0.5) s += `<rect x="${f(lp[0] - size * 0.62)}" y="${f(lp[1] - size * 0.62)}" width="${f(size * 1.24)}" height="${f(size * 1.24)}" rx="20" fill="#ffffff" opacity="${f(lin(mv.logo, 0.5, 1))}"/>`;
    s += G(mcpLogo(), { x: lp[0], y: lp[1], s: (size / 180) * k, a: out });
    if (t < P.quality) s += G(text(0, 0, M.word, 46, 700, INK, "middle"),
      { x: STAGE_A.logo[0], y: STAGE_A.logo[1] + 128, a: lin(t, L + 0.2, L + 0.6) * (1 - lin(t, P.mcp + M.shrink[0], P.mcp + M.shrink[0] + 0.25)) });
  }

  // the first tool as a text box; the box draws itself together into the wrench tile
  if (t >= B && t < Wt + 0.5) {
    const k = ease(lin(t, Wt, Wt + 0.5)), bw = lerp(260, 124, k), bh = lerp(88, 124, k);
    let box = `<rect x="${f(-bw / 2)}" y="${f(-bh / 2)}" width="${f(bw)}" height="${f(bh)}" rx="${f(lerp(14, 28, k))}" ${st("#ffffff")}/>`;
    box += G(text(0, 11, CONFIG.tools[0], 32, 600, INK, "middle"), { a: 1 - lin(k, 0, 0.35) });
    box += G(toolMarks(0, INK), { a: lin(k, 0.4, 1), s: lerp(0.7, 1, k) });
    s += G(box, { x: STAGE_A.wrench[0], y: STAGE_A.wrench[1], s: pop(t, B) });
  }

  // wrenches; between rail and second stage they keep their distance and swing from a column into a row
  for (let i = 0; i < 5; i++) {
    if (t < times[i] || (i === 0 && t < Wt + 0.5)) continue;
    let g, k = 1;
    if (late) {
      const w = mv.wrench, th = (Math.PI / 2) * w, x0 = lerp(STAGE_B.wrench(0)[0], RAIL.wrench(0)[0], w), y0 = lerp(STAGE_B.wrench(0)[1], RAIL.wrench(0)[1], w);
      g = lerp3([x0 + 92 * slot(i) * Math.cos(th), y0 + 92 * slot(i) * Math.sin(th), 76], STAGE_B.fly(slot(i)), u);
    } else if (i === 0) {
      const wp = arc(STAGE_A.wrench, RAIL.wrench(0), mv.wrench, 0);
      g = [wp[0], wp[1], lerp(STAGE_A.wrench[2], RAIL.wrench(0)[2], mv.wrench)];
    } else g = RAIL.wrench(slot(i));
    if (i > 0) k = t < times[i] + 0.5 ? pop(t, times[i]) : 1;
    const active = !late && mv.wrench > 0.5 && (t >= P.scene ? i === sceneLine(t)[0] : i === newest);   // in the scene: the tool named on the free line
    s += G(toolTile(i, active), { x: g[0], y: g[1], s: (g[2] / 124) * k, a: out });
  }
  return s;
}

function bubbles(t) {
  const A = CONFIG.agent, Fn = CONFIG.final, S = CONFIG.scene;
  let s = "";
  s += bubbleAt(win(t, P.agent + A.hector.from, P.agent + A.hector.to), 1000, 474, 190, 80, A.hector.lines, 32, [962, 524]);
  s += bubbleAt(win(t, P.agent + A.reply.from, P.agent + A.reply.to), 1050, 400, 330, 92, A.reply.lines, 36, [1212, 538]);
  for (const b of CONFIG.quality.bubbles) s += railBubble(win(t, P.quality + b.from, P.quality + b.to), b.lines, b.size || 24);
  for (const b of CONFIG.tuning.bubbles) s += railBubble(win(t, P.tuning + b.from, P.tuning + b.to), b.lines, b.size || 24);
  const d = run().decision;
  s += railBubble(win(t, P.scene + d[0] - S.bubble.before, P.scene + d[1] + S.bubble.after), S.bubble.lines, S.bubble.size || 24);
  s += bubbleAt(win(t, P.final + Fn.bubble.from, P.final + Fn.bubble.to), 628, 392, 470, 92, Fn.bubble.lines, 34, [862, 538]);
  return s;
}

function finalRow(i) {
  const Fn = CONFIG.final, e = run().error;
  return Fn.rows[i] !== null ? Fn.rows[i] : Fn.tipRow.replace("{without}", String(e[0])).replace("{with}", String(e[1]));
}

function finalList(t) {
  const Fn = CONFIG.final, T0 = P.final + Fn.listAt;
  if (t < T0) return "";
  let s = "";
  (Fn.order || [0, 1, 2, 3, 4]).forEach((tool, i) => {
    const a = ramp(t, T0 + i * Fn.rowStep, T0 + i * Fn.rowStep + 0.5), y = 118 + i * 124;
    const bx = 206 + CONFIG.tools[tool].length * 20.5 + 18, ch = (Fn.challenge || [])[tool];
    const box = ch ? `<rect x="${f(bx)}" y="${y - 37}" width="78" height="38" rx="8" ${st("#ffffff", INK, 3)}/>` + text(bx + 39, y - 10, ch, 23, 600, INK, "middle") : "";
    s += G(G(toolTile(tool, false), { x: 132, y, s: 84 / 124 }) + text(206, y - 6, CONFIG.tools[tool], 38, 700) + box + text(206, y + 34, finalRow(tool), 29, 400), { x: lerp(40, 0, a), a });
  });
  const b0 = T0 + (Fn.belowAt === undefined ? 5 * Fn.rowStep : Fn.belowAt), below = ramp(t, b0, b0 + 0.6);
  let b = text(90, 782, Fn.tour, 34, 700) + text(90, 832, Fn.repo, 30, 600, BLUE) + text(90, 880, Fn.names, 30, 400);
  b += text(90, 1012, Fn.credit, 22, 400, SOFT) + text(90, 1044, Fn.credit2 || "", 22, 400, SOFT);
  const w0 = CONFIG.duration - (Fn.wave || 0), up = lin(t, w0, w0 + 0.3), swing = t >= w0 ? 15 * Math.sin(2 * Math.PI * (t - w0)) : 0;   // one swing a second
  b += G(hectorBody(true, swing), { x: 1500, y: 760, s: 0.6 }) + G(hectorName(), { x: 1500, y: 760 }) + G(agentFigure(0, 1, -35 * up + swing), { x: 1700, y: 760, s: 0.6 });
  return s + G(b, { a: below });
}

function build(t) {
  let s = `<defs><clipPath id="contentArea"><rect width="${CONTENT.w}" height="${CONTENT.h}"/></clipPath></defs>`;
  s += stageA(t) + content(t) + freeLine(t) + stageB(t) + chain(t) + bubbles(t) + finalList(t);
  if (CONFIG.webcamBox) s += `<rect x="1702" y="956" width="212" height="119" rx="8" fill="#ffffff" stroke="${FAINT}" stroke-width="3"/>`;
  return s;
}

// ---------------------------------------------------------------------------------------------- page
const QUERY = new URLSearchParams(location.search);
const known = (table, key) => key !== null && Object.prototype.hasOwnProperty.call(table, key);     // only keys we wrote ourselves
if (known(CONFIG.scene.runs, QUERY.get("run"))) CONFIG.scene.run = QUERY.get("run");
if (CONFIG.scene.runs[CONFIG.scene.run].tip) CONFIG.scene.tipSource = CONFIG.scene.runs[CONFIG.scene.run].tip;   // a run can name its tip source
if (known(CONFIG.scene.tipSourceText, QUERY.get("tip"))) CONFIG.scene.tipSource = QUERY.get("tip");
const SCENEDIR = QUERY.get("scenedir") || "";
const frameEl = document.getElementById("frame");
const loaded = new Map();

function draw(t) { frameEl.innerHTML = build(clamp(t, 0, CONFIG.duration)); }
function preload(url) {
  if (!loaded.has(url)) loaded.set(url, new Promise(done => { const im = new Image(); im.onload = im.onerror = () => done(); im.src = url; }));
  if (loaded.size > 60) loaded.delete(loaded.keys().next().value);
  return loaded.get(url);
}
const decodeAll = list => Promise.all(list.map(im => (im.decode ? im.decode().catch(() => {}) : null)));

window.ANIM = { duration: CONFIG.duration, fps: CONFIG.fps, config: CONFIG };
window.animReady = decodeAll([...document.querySelectorAll("defs image")]);
window.renderAt = async function (t) {
  if (SCENEDIR && t >= P.scene && t < sceneEnd()) await preload(sceneUrl(t));
  draw(t);
  await decodeAll([...frameEl.querySelectorAll("image")]);
  return true;
};

const fps = Number(QUERY.get("fps")) || CONFIG.fps;
const t0 = QUERY.has("frame") ? Number(QUERY.get("frame")) / fps : Number(QUERY.get("t")) || 0;
draw(t0);
if (QUERY.get("play")) {
  const svg = document.getElementById("root");
  svg.setAttribute("width", "100%"); svg.removeAttribute("height"); svg.style.maxHeight = "100vh";
  const start = performance.now() - t0 * 1000;
  const tick = now => { const t = ((now - start) / 1000) % CONFIG.duration; window.renderAt(t); requestAnimationFrame(tick); };
  requestAnimationFrame(tick);
}
