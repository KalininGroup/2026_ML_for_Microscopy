import { ARMS, Lattice, Model, Simulator, key } from "./engine.js";

const PRESETS = [
  { name: "Example A", p: [-2, 3, 1] },
  { name: "Example B", p: [-4, -1, 1] },
  { name: "Example C", p: [-3, -2, 1] },
];
const COLORS = {
  history: "#6f7377", verified: "#3f4448", L: "#7ea9d6", "L+E": "#2f6db5", "L+E+F": "#c8501a", manual: "#1b7a5a",
};
const KIND = {
  reset: "First Frame", acquire: "Scan", return_requested: "Return Requested", verify_return: "Return to Best",
  reserve: "Reserve Check", reset_read: "Read First Score", saved_score: "Cached Score", stop: "Stop",
  truncated: "Cap Reached", left_area: "Left the Area",
};
const BANNER = { stop: "Stopped", truncated: "Out of scans", left_area: "Left the imaged area" };
const outcomeText = (r) => ({
  success: `Found it, ${r.charges} scans`,
  wrong_stop: `Stopped ${r.distance} ${r.distance === 1 ? "step" : "steps"} away, ${r.charges} scans`,
  truncated: `Ran out of scans (${r.charges})`,
  left_area: `Left the imaged area, ${r.charges} scans`,
})[r.outcome];
const TERMINAL = new Set(["stop", "truncated", "left_area"]);
const FRAME_KINDS = new Set(["reset", "acquire"]);
const PAID_NO_FRAME = "left_area";

const $ = (s, r = document) => r.querySelector(s);
const sign = (v) => (v > 0 ? `+${v}` : `${v}`);
const fmt = (p) => (p ? p.map(sign).join("  ") : "");
const frameUrl = (setting) => `data/frames/${setting.h.slice(0, 16)}.webp`;

const S = {
  lattice: null, model: null, starts: [], startIndex: 0, cap: 25, mode: "manual",
  armA: "L+E+F", armB: "L+E", tracks: [], t: 1, timer: null, inspect: null,
  manual: null, request: [0, 0, 0], manualRuns: new Map(),
};

// ------------------------------------------------------------------------------------------
// Tracks: one controller's episode on the current start. Automatic tracks are computed in full
// by the engine and revealed by paid scans; the manual track grows as you scan.
// ------------------------------------------------------------------------------------------

const start = () => S.starts[S.startIndex].p;
const absolute = (rel) => rel.map((v, a) => v + start()[a]);
const settingAt = (rel) => S.lattice.at(absolute(rel));

function autoTrack(arm) {
  if (arm === "you") {
    const run = S.manualRuns.get(`${S.startIndex}:${S.cap}`);
    return { arm, label: "You", color: COLORS.manual, run, events: run.events };
  }
  const run = ARMS[arm].run(S.lattice, S.model, start(), S.cap);
  return { arm, label: ARMS[arm].label, color: COLORS[arm], run, events: run.events };
}

function buildTracks() {
  pause();
  S.inspect = null;
  if (S.mode === "manual") {
    const sim = new Simulator(S.lattice);
    const first = sim.reset(start(), S.cap);
    S.manual = { sim, events: [{ kind: "reset", acquired: [0, 0, 0], charged: 1, frame: first.h }] };
    S.request = [0, 0, 0];
    S.tracks = [{ arm: "manual", label: "You", color: COLORS.manual, manual: true, events: S.manual.events }];
  } else if (S.mode === "auto") {
    S.tracks = [autoTrack(S.armA)];
  } else {
    S.tracks = [autoTrack(S.armA), autoTrack(S.armB)];
  }
  S.t = 1;
  layout();
  render();
}

const horizon = () => Math.max(...S.tracks.map((tr) => (tr.manual ? S.manual.sim.steps : tr.run.charges)));
const visible = (tr) => (tr.manual ? tr.events : tr.events.filter((e) => e.charged <= S.t));
const trackDone = (tr) => {
  const v = visible(tr);
  return TERMINAL.has(v[v.length - 1].kind);
};
const allDone = () => S.tracks.every(trackDone);

function trackInfo(tr) {
  const shown = visible(tr);
  const frames = shown.filter((e) => FRAME_KINDS.has(e.kind));
  const last = shown[shown.length - 1];
  const current = frames[frames.length - 1];
  const scanned = frames.map((e) => ({ e, s: settingAt(e.acquired) }));
  let best = null;
  for (const x of scanned) if (!best || x.s.f[0] > best.s.f[0]) best = x;
  const request = [...shown].reverse().find((e) => e.request && e.kind !== "stop");
  const paid = last.charged;
  const free = shown.filter((e) => !FRAME_KINDS.has(e.kind) && e.kind !== PAID_NO_FRAME).length;
  return { shown, frames, last, current, best, request, paid, free, done: TERMINAL.has(last.kind) };
}

function outcomeOf(tr) {
  if (!tr.manual) return tr.run;
  const sim = S.manual.sim;
  const lastFrame = [...tr.events].reverse().find((e) => FRAME_KINDS.has(e.kind));
  return { outcome: sim.outcome, charges: sim.steps, distance: sim.distance, last_acquired: lastFrame.acquired };
}

// ------------------------------------------------------------------------------------------
// Layout and rendering
// ------------------------------------------------------------------------------------------

function layout() {
  const views = $("#views");
  views.className = `views${S.tracks.length > 1 ? " two" : ""}`;
  views.replaceChildren(...S.tracks.map((tr, i) => {
    const v = document.createElement("div");
    v.className = "view";
    v.style.setProperty("--c", tr.color);
    v.innerHTML = `<div class="frame"><img alt=""><span class="state"></span><div class="banner" hidden></div></div>
      <div class="databar"><span class="who"></span><span class="at"></span><span class="scan"></span><span class="origin"></span></div>`;
    v.dataset.track = i;
    return v;
  }));
  const strips = $("#strips");
  strips.replaceChildren(...S.tracks.map((tr, i) => {
    const s = document.createElement("div");
    s.className = "strip";
    s.style.setProperty("--c", tr.color);
    s.innerHTML = `<span class="name"></span><div class="meter-row"><div class="meter"></div><span class="meter-note"></span></div><div class="film"></div>`;
    s.dataset.track = i;
    return s;
  }));
  document.querySelectorAll(".modes button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.mode === S.mode)));
  $("#manual-group").hidden = S.mode !== "manual";
  $("#auto-group").hidden = S.mode === "manual";
  $("#arm-b-row").hidden = S.mode !== "compare";
  $("#arm-a-label").textContent = S.mode === "compare" ? "Left:" : "Controller:";
  $("#arm-b-label").textContent = "Right:";
  fillArmSelects();
}

function fillArmSelects() {
  const youKey = `${S.startIndex}:${S.cap}`;
  for (const [id, value] of [["#arm-a", S.armA], ["#arm-b", S.armB]]) {
    const sel = $(id);
    sel.replaceChildren();
    for (const [k, arm] of Object.entries(ARMS)) sel.add(new Option(arm.label, k));
    if (S.mode === "compare" && S.manualRuns.has(youKey)) sel.add(new Option("You (Manual Run)", "you"));
    sel.value = [...sel.options].some((o) => o.value === value) ? value : "L+E+F";
  }
}

function render() {
  const reveal = allDone();
  S.tracks.forEach((tr, i) => renderTrack(tr, i, reveal));
  renderReadout();
  renderNavigator(reveal);
  renderResult(reveal);
  renderLog();
  renderManualControls();
  const h = horizon();
  $("#play").textContent = S.timer ? "Pause" : S.t >= h && S.mode !== "manual" ? "Replay" : "Run";
  const first = trackInfo(S.tracks[0]);
  renderTask(first);
  $("#scan-count").textContent = `${first.paid} / ${S.cap}`;
  $(".counter").hidden = S.mode === "compare";
}

function renderTask(first) {
  let text;
  if (S.mode === "manual") {
    if (first.done) text = "Stopped, see Result";
    else if (first.paid <= 1) text = "Set focus and stigmators, then press Scan";
    else text = "Scan again, or press Stop when the image is sharp";
  } else if (allDone()) text = "Finished, see Result";
  else if (S.timer) text = "Running";
  else text = "Press Run";
  $("#task").textContent = text;
}

function renderTrack(tr, i, reveal) {
  const info = trackInfo(tr);
  const view = document.querySelector(`.view[data-track="${i}"]`);
  let shownEvent = info.current;
  if (S.inspect && S.inspect.track === i) shownEvent = S.inspect.event;
  const setting = settingAt(shownEvent.acquired);
  const img = $("img", view);
  const src = frameUrl(setting);
  if (img.getAttribute("src") !== src) img.setAttribute("src", src);
  img.alt = `Micrograph at ${fmt(shownEvent.acquired)} steps from the start`;
  $(".who", view).textContent = S.mode === "manual" ? "" : tr.label;
  $(".scan", view).textContent = S.mode === "compare" ? `Scan ${shownEvent === info.current ? info.paid : shownEvent.charged} / ${S.cap}` : "";
  $(".at", view).textContent = `Focus ${sign(shownEvent.acquired[0])}   Stig X ${sign(shownEvent.acquired[1])}   Stig Y ${sign(shownEvent.acquired[2])}`;
  $(".state", view).textContent = shownEvent !== info.current ? "Earlier Scan" : "";
  const origin = $(".origin", view);
  origin.textContent = setting.r ? "" : "Rendered";
  origin.title = setting.r ? "" : "Rendered by the simulator beyond the recorded range, not a recorded image";
  origin.className = `origin${setting.r ? "" : " margin"}`;

  const banner = $(".banner", view);
  banner.hidden = !info.done;
  if (info.done) {
    banner.textContent = `${BANNER[info.last.kind]} at scan ${info.paid}`;
  }

  const strip = document.querySelector(`.strip[data-track="${i}"]`);
  $(".name", strip).textContent = S.mode === "manual" ? "Scans" : tr.label;
  const meter = $(".meter", strip);
  const cells = [];
  const paidKinds = new Map();
  for (const e of info.shown) if (FRAME_KINDS.has(e.kind) || e.kind === PAID_NO_FRAME) paidKinds.set(e.charged, e.kind);
  for (let n = 1; n <= S.cap; n++) {
    const cls = [];
    if (paidKinds.has(n)) cls.push(paidKinds.get(n) === PAID_NO_FRAME ? "noframe" : "paid");
    if (n === S.cap - 1) cls.push("reserve");
    cells.push(`<i class="${cls.join(" ")}" title="scan ${n}${n === S.cap - 1 ? " (cap minus one)" : ""}"></i>`);
  }
  meter.innerHTML = cells.join("");
  $(".meter-note", strip).textContent = S.mode === "compare" ? `${info.paid} / ${S.cap}` : "";
  const film = $(".film", strip);
  const items = info.shown.filter((e) => FRAME_KINDS.has(e.kind) || e.kind === PAID_NO_FRAME);
  if (film.childElementCount !== items.length || film.dataset.key !== `${S.startIndex}:${tr.arm}`) {
    film.dataset.key = `${S.startIndex}:${tr.arm}`;
    film.replaceChildren(...items.map((e) => {
      const b = document.createElement("button");
      if (e.kind === PAID_NO_FRAME) {
        b.className = "lost";
        b.textContent = "No Frame";
        b.disabled = true;
      } else {
        const s = settingAt(e.acquired);
        b.className = s.r ? "" : "rendered";
        b.innerHTML = `<img alt="" loading="lazy" src="${frameUrl(s)}"><span>${e.charged}</span>`;
        b.title = `Scan ${e.charged} at ${fmt(e.acquired)}${s.r ? "" : " (rendered margin)"}`;
        const show = () => { S.inspect = { track: i, event: e }; render(); };
        const hide = () => { S.inspect = null; render(); };
        b.addEventListener("mouseenter", show);
        b.addEventListener("focus", show);
        b.addEventListener("mouseleave", hide);
        b.addEventListener("blur", hide);
      }
      return b;
    }));
    film.scrollLeft = film.scrollWidth;
  }
  [...film.children].forEach((b, n) => b.classList.toggle("now", n === film.childElementCount - 1));
}

function renderReadout() {
  const rows = [
    ["Requested", (x) => (x.request ? fmt(x.request.request) : ""), "Setting asked for by the last move, in steps from the start"],
    ["Acquired", (x) => fmt(x.current.acquired), "Setting of the image on screen. After a return it can differ from the request"],
    ["Tenengrad", (x) => settingAt(x.current.acquired).t.toFixed(5), "Gradient-energy sharpness score of the image. Higher is sharper. The classical search maximizes it"],
    ["steer_lmin", (x) => settingAt(x.current.acquired).f[0].toFixed(3), "First feature channel of the learned controller: a log-scale focus-quality score of the image. It peaks at the expert setting in 39 of 40 recorded volumes. The reserve ranks frames by it"],
    ["Reserve Pick", (x) => fmt(x.best.e.acquired), "Best frame so far by steer_lmin. Near the cap the reserve returns to it, at the cost of one scan"],
    ["Paid / Free", (x) => `${x.paid} / ${x.free}`, "Scans charged against the cap, and free events: cached score reads and Stop"],
  ];
  const infos = S.tracks.map(trackInfo);
  const head = S.tracks.length > 1
    ? `<thead><tr><th></th>${S.tracks.map((tr) => `<th style="--c:${tr.color}"><span>${tr.label}</span></th>`).join("")}</tr></thead>`
    : "";
  if (S.mode === "manual") rows[0][1] = () => fmt(S.request);
  $("#readout").innerHTML = head + rows.map(([label, f, tip]) => `<tr><th data-tip="${tip}">${label}</th>${infos.map((x) => `<td>${f(x)}</td>`).join("")}</tr>`).join("");
}

function renderNavigator(reveal) {
  const svg = $("#nav");
  const paths = S.tracks.map((tr) => ({ tr, pts: trackInfo(tr).frames.map((e) => e.acquired) }));
  const target = start().map((v) => -v);
  const half = S.lattice.half;
  const boxLo = half.map((h, a) => -h - start()[a]);
  const boxHi = half.map((h, a) => h - start()[a]);
  let extent = 4;
  for (const { pts } of paths) for (const p of pts) extent = Math.max(extent, ...p.map((v) => Math.abs(v) + 1));
  if (reveal) extent = Math.max(extent, ...boxLo.map(Math.abs), ...boxHi.map(Math.abs));
  const planes = [[0, 1, "focus", "stig X"], [0, 2, "focus", "stig Y"], [1, 2, "stig X", "stig Y"]];
  let out = "";
  planes.forEach(([a, b, na, nb], k) => {
    const ox = 4 + k * 99;
    const sx = (v) => ox + 46 + (v / extent) * 42;
    const sy = (v) => 48 - (v / extent) * 40;
    out += `<rect x="${ox}" y="4" width="92" height="88" fill="#fff" stroke="#cfd2d5"/>`;
    out += `<line x1="${ox}" y1="48" x2="${ox + 92}" y2="48" stroke="#e6e8ea"/><line x1="${ox + 46}" y1="4" x2="${ox + 46}" y2="92" stroke="#e6e8ea"/>`;
    out += `<text x="${ox + 2}" y="101">${na} / ${nb}</text>`;
    if (reveal) {
      out += `<rect x="${sx(boxLo[a])}" y="${sy(boxHi[b])}" width="${sx(boxHi[a]) - sx(boxLo[a])}" height="${sy(boxLo[b]) - sy(boxHi[b])}" fill="none" stroke="#9aa0a6" stroke-dasharray="2 2"/>`;
    }
    for (const { tr, pts } of paths) {
      if (!pts.length) continue;
      out += `<polyline points="${pts.map((p) => `${sx(p[a])},${sy(p[b])}`).join(" ")}" fill="none" stroke="${tr.color}" stroke-width="1.2" stroke-linejoin="round"/>`;
      const p = pts[pts.length - 1];
      out += `<circle cx="${sx(p[a])}" cy="${sy(p[b])}" r="2.8" fill="${tr.color}"/>`;
    }
    out += `<rect x="${sx(0) - 2}" y="${sy(0) - 2}" width="4" height="4" fill="#1b1e21"/>`;
    if (reveal) {
      const tx = sx(target[a]);
      const ty = sy(target[b]);
      out += `<path d="M${tx - 4} ${ty - 4}L${tx + 4} ${ty + 4}M${tx - 4} ${ty + 4}L${tx + 4} ${ty - 4}" stroke="#1b1e21" stroke-width="1.6"/>`;
    }
  });
  svg.innerHTML = out;
}

function renderResult(reveal) {
  const box = $("#result");
  if (!reveal) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  const target = start().map((v) => -v);
  const row = (k, v) => `<tr><th>${k}</th><td>${v}</td></tr>`;
  let rows = row("Sharpest Setting", fmt(target));
  for (const tr of S.tracks) rows += row(tr.label, outcomeText(outcomeOf(tr)));
  if (S.mode === "manual") {
    const last = ARMS["L+E+F"].run(S.lattice, S.model, start(), S.cap);
    const classical = ARMS.history.run(S.lattice, S.model, start(), S.cap);
    rows += row("LAST", outcomeText(last));
    rows += row("Classical", outcomeText(classical));
  }
  let html = `<legend>Result</legend><table class="readout res">${rows}</table>`;
  if (S.mode === "manual") html += `<button id="compare-you">Compare With LAST</button>`;
  box.innerHTML = html;
  $("#compare-you")?.addEventListener("click", () => {
    S.armA = "you";
    S.armB = "L+E+F";
    setMode("compare");
  });
}

function renderLog() {
  if (!$("#log").open) return;
  $("#log-tables").replaceChildren(...S.tracks.map((tr) => {
    const table = document.createElement("table");
    let previous = 0;
    const rows = tr.events.map((e) => {
      const cost = e.charged - previous;
      previous = e.charged;
      const later = !tr.manual && e.charged > S.t;
      const s = FRAME_KINDS.has(e.kind) ? settingAt(e.acquired) : null;
      return `<tr class="${cost ? "" : "free"}${later ? " later" : ""}"><td>${KIND[e.kind] || e.kind}</td><td>${e.request ? fmt(e.request) : ""}</td><td>${fmt(e.acquired)}</td><td>${cost ? "+1" : "0"}</td><td>${e.charged}</td><td>${s ? (s.r ? "Recorded" : "Rendered") : ""}</td><td>${s ? s.t.toFixed(5) : ""}</td><td>${s ? s.f[0].toFixed(3) : ""}</td></tr>`;
    });
    table.innerHTML = `<caption>${tr.label}</caption><thead><tr><th>Event</th><th>Request</th><th>Acquired</th><th>Cost</th><th>Paid</th><th>Frame</th><th>Tenengrad</th><th>steer_lmin</th></tr></thead><tbody>${rows.join("")}</tbody>`;
    return table;
  }));
}

function renderManualControls() {
  if (S.mode !== "manual") return;
  const info = trackInfo(S.tracks[0]);
  document.querySelectorAll(".knob").forEach((k) => {
    const a = Number(k.dataset.axis);
    const out = $("output", k);
    out.textContent = sign(S.request[a]);
    out.className = S.request[a] !== info.current.acquired[a] ? "pending" : "";
    const lo = -S.lattice.half[a] - S.lattice.margin - start()[a];
    const hi = S.lattice.half[a] + S.lattice.margin - start()[a];
    const range = $("input", k);
    range.min = lo;
    range.max = hi;
    range.value = S.request[a];
    range.disabled = info.done;
    k.style.setProperty("--acq", String((info.current.acquired[a] - lo) / (hi - lo)));
    const ticks = $(".ticks", k);
    if (ticks.dataset.key !== `${lo}:${hi}`) {
      ticks.dataset.key = `${lo}:${hi}`;
      ticks.innerHTML = `<span>${sign(lo)}</span><span>${sign(hi)}</span>`;
    }
  });
  $("#scan").disabled = info.done;
  $("#stop").disabled = info.done;
}

// ------------------------------------------------------------------------------------------
// Actions
// ------------------------------------------------------------------------------------------

function manualScan() {
  const m = S.manual;
  if (m.sim.outcome) return;
  const request = [...S.request];
  const before = [...m.events].reverse().find((e) => FRAME_KINDS.has(e.kind)).acquired;
  const r = m.sim.moveTo(request);
  if (r.done) m.events.push({ kind: m.sim.outcome, request, acquired: before, charged: m.sim.steps });
  else m.events.push({ kind: "acquire", request, acquired: request, charged: m.sim.steps, frame: r.frame.h });
  finishManualIfDone();
  render();
}

function manualStop() {
  const m = S.manual;
  if (m.sim.outcome) return;
  const at = [...m.events].reverse().find((e) => FRAME_KINDS.has(e.kind)).acquired;
  m.sim.stop();
  m.events.push({ kind: "stop", request: at, acquired: at, charged: m.sim.steps });
  finishManualIfDone();
  render();
}

function finishManualIfDone() {
  const m = S.manual;
  if (!m.sim.outcome) return;
  const lastFrame = [...m.events].reverse().find((e) => FRAME_KINDS.has(e.kind));
  S.manualRuns.set(`${S.startIndex}:${S.cap}`, {
    events: m.events.map((e) => ({ ...e })), charges: m.sim.steps, outcome: m.sim.outcome,
    distance: m.sim.distance, last_acquired: lastFrame.acquired, success: m.sim.outcome === "success",
  });
}

function nudge(axis, d) {
  if (S.mode !== "manual" || S.manual.sim.outcome) return;
  S.request[axis] += d;
  render();
}

function setTime(t) {
  S.t = Math.min(Math.max(1, t), horizon());
  if (S.t >= horizon()) pause();
  render();
}

function pause() {
  clearInterval(S.timer);
  S.timer = null;
}

function play() {
  if (S.mode === "manual") return;
  if (S.timer) {
    pause();
    render();
    return;
  }
  if (S.t >= horizon()) S.t = 1;
  S.timer = setInterval(() => setTime(S.t + 1), Number($("#rate").value));
  render();
}

function setMode(mode) {
  S.mode = mode;
  buildTracks();
}

function setStart(index) {
  S.startIndex = index;
  $("#start").value = String(index + 1);
  buildTracks();
}

function setupTips() {
  const tip = $("#tip");
  const textOf = (el) => {
    if (el.title) {
      el.dataset.tip = el.title;
      el.removeAttribute("title");
    }
    return el.dataset.tip;
  };
  const show = (el) => {
    tip.textContent = textOf(el);
    tip.hidden = false;
    const r = el.getBoundingClientRect();
    const x = Math.min(Math.max(8, r.left), window.innerWidth - tip.offsetWidth - 8);
    const below = r.bottom + 6 + tip.offsetHeight < window.innerHeight - 8;
    tip.style.left = `${x}px`;
    tip.style.top = `${below ? r.bottom + 6 : r.top - tip.offsetHeight - 6}px`;
  };
  const on = (e) => {
    const el = e.target.closest ? e.target.closest("[data-tip],[title]") : null;
    if (el && textOf(el)) show(el);
    else tip.hidden = true;
  };
  document.addEventListener("mouseover", on);
  document.addEventListener("focusin", on);
  document.addEventListener("mouseleave", () => { tip.hidden = true; });
  document.addEventListener("focusout", () => { tip.hidden = true; });
  document.addEventListener("keydown", () => { tip.hidden = true; });
  document.addEventListener("mousedown", () => { tip.hidden = true; });
}

function setup() {
  setupTips();
  const recorded = S.lattice.recordedStarts();
  S.starts = recorded.map((p) => ({ p }));
  const input = $("#start");
  input.max = String(recorded.length);
  $("#start-of").textContent = `of ${recorded.length}`;
  const cases = PRESETS.map((x) => recorded.findIndex((p) => p.join() === x.p.join()) + 1);
  $("#start-label").dataset.tip = `Which recorded setting the run begins from, numbered 1 to ${recorded.length}. The write-up uses starts ${cases.join(", ")}`;
  input.addEventListener("change", () => {
    const n = Math.min(recorded.length, Math.max(1, Math.round(Number(input.value)) || 1));
    setStart(n - 1);
  });
  $("#random").addEventListener("click", () => setStart(Math.floor(Math.random() * recorded.length)));
  S.startIndex = cases[0] - 1;
  input.value = String(cases[0]);
  $("#cap").addEventListener("change", () => {
    S.cap = Number($("#cap").value);
    buildTracks();
  });
  $("#reset").addEventListener("click", buildTracks);
  document.querySelectorAll(".modes button").forEach((b) => b.addEventListener("click", () => {
    setMode(b.dataset.mode);
    b.blur(); // keep Enter and Space for the instrument, not the tab
  }));
  $("#arm-a").addEventListener("change", (e) => { S.armA = e.target.value; buildTracks(); });
  $("#arm-b").addEventListener("change", (e) => { S.armB = e.target.value; buildTracks(); });
  $("#play").addEventListener("click", play);
  $("#back").addEventListener("click", () => { pause(); setTime(S.t - 1); });
  $("#step").addEventListener("click", () => { pause(); setTime(S.t + 1); });
  $("#rate").addEventListener("change", () => { if (S.timer) { pause(); play(); } });
  document.querySelectorAll(".knob input").forEach((r) => r.addEventListener("input", () => {
    const a = Number(r.closest(".knob").dataset.axis);
    nudge(a, Number(r.value) - S.request[a]);
  }));
  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll(".tabs button").forEach((x) => x.setAttribute("aria-selected", String(x === b)));
    document.querySelectorAll(".tabpane").forEach((pane) => { pane.hidden = pane.id !== b.dataset.tab; });
  }));
  $("#scan").addEventListener("click", manualScan);
  $("#stop").addEventListener("click", manualStop);
  $("#log").addEventListener("toggle", renderLog);
  $("#about-open").addEventListener("click", () => $("#about").showModal());
  document.addEventListener("keydown", (ev) => {
    if (ev.target.closest("select, input[type=number], dialog") || ev.ctrlKey || ev.metaKey || ev.altKey) return;
    const k = ev.key.toLowerCase();
    const step = ev.shiftKey ? 2 : 1;
    if (S.mode === "manual") {
      const map = { a: [0, -1], d: [0, 1], s: [1, -1], w: [1, 1], q: [2, -1], e: [2, 1] };
      if (map[k]) { nudge(map[k][0], map[k][1] * step); ev.preventDefault(); }
      else if (k === "enter" && ev.target.tagName !== "BUTTON") { manualScan(); ev.preventDefault(); }
      else if (k === "x") manualStop();
      else if (k === "r") buildTracks();
      return;
    }
    if (k === " ") { ev.preventDefault(); play(); }
    else if (k === "arrowright") { pause(); setTime(S.t + 1); }
    else if (k === "arrowleft") { pause(); setTime(S.t - 1); }
    else if (k === "r") { pause(); setTime(1); }
  });
  buildTracks();
}

Promise.all([fetch("data/grid.json"), fetch("data/model.json")])
  .then((rs) => Promise.all(rs.map((r) => {
    if (!r.ok) throw new Error(`${r.url}: HTTP ${r.status}`);
    return r.json();
  })))
  .then(([grid, model]) => {
    S.lattice = new Lattice(grid);
    S.model = new Model(model);
    setup();
  })
  .catch((error) => {
    $("#views").innerHTML = `<p class="loading" role="alert">Could not load the replay data: ${error.message}</p>`;
  });
