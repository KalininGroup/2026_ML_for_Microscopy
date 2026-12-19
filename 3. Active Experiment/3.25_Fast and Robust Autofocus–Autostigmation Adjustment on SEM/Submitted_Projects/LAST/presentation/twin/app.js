"use strict";

const ARMS = {
  "L+E": { label: "Learned + Reserve", color: "var(--early)" },
  "L+E+F": { label: "LAST", color: "var(--last)" },
  history: { label: "Classical", color: "var(--classical)" },
};
const EVENT_LABELS = {
  reset: "Reset scan",
  acquire: "Acquire",
  return_requested: "Return requested",
  verify_return: "Verify return",
  reserve: "Reserve",
  reset_read: "Read reset score",
  saved_score: "Cached score",
  saved_center: "Cached center",
  stop: "STOP",
  truncated: "Cap reached",
  left_area: "Boundary exit",
};
const TERMINAL = new Set(["stop", "truncated", "left_area"]);
const OUTCOMES = {
  success: "exact stop at expert setting",
  wrong_stop: "stopped away from expert setting",
  truncated: "scan cap reached without STOP",
  left_area: "left the imaged area",
};

const state = { data: null, caseIndex: 0, arms: ["L+E", "L+E+F"], t: 1, timer: null };
const $ = (selector, root = document) => root.querySelector(selector);
const fmt = (v) => (v ? "(" + v.map((x) => (x > 0 ? "+" + x : String(x))).join(", ") + ")" : "–");
const svgNS = "http://www.w3.org/2000/svg";

function el(tag, attrs, parent) {
  const node = document.createElementNS(svgNS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}

function currentCase() {
  return state.data.cases[state.caseIndex];
}

function armEpisode(pane) {
  return currentCase().arms[state.arms[pane]];
}

function horizon() {
  return Math.max(armEpisode(0).charges, armEpisode(1).charges);
}

function revealed() {
  return state.t >= horizon();
}

function visibleEvents(episode) {
  return episode.events.filter((e) => e.charged <= state.t);
}

function summarize(episode) {
  const shown = visibleEvents(episode);
  const frames = shown.filter((e) => e.frame_file);
  let best = null;
  for (const f of frames) if (!best || f.steer_lmin_log > best.steer_lmin_log) best = f;
  const settings = new Set(frames.map((f) => f.acquired.join(",")));
  const lastFrame = frames[frames.length - 1];
  const lastRequest = [...shown].reverse().find((e) => e.request);
  const last = shown[shown.length - 1];
  return { shown, frames, best, settings, lastFrame, lastRequest, last, done: TERMINAL.has(last.kind) };
}

function buildPanes() {
  const template = $("#pane-template");
  document.querySelectorAll(".pane").forEach((pane) => {
    pane.replaceChildren(template.content.cloneNode(true));
  });
}

function drawScore(svg, episode, info) {
  svg.replaceChildren();
  const { cap } = currentCase();
  const [lo, hi] = state.scoreRange;
  const x = (s) => 24 + ((s - 1) / (cap - 1)) * 268;
  const y = (v) => 108 - ((v - lo) / (hi - lo)) * 98;
  el("line", { x1: 24, y1: 108, x2: 292, y2: 108, stroke: "#c4c6c8" }, svg);
  el("line", { x1: x(cap - 1), y1: 6, x2: x(cap - 1), y2: 108, stroke: "#e0e0e0", "stroke-dasharray": "2 2" }, svg);
  el("text", { x: x(cap - 1) - 2, y: 14, "text-anchor": "end" }, svg).textContent = "cap−1";
  for (const s of [1, 5, 10, 15, 20, 25].filter((s) => s <= cap)) {
    el("text", { x: x(s), y: 118, "text-anchor": "middle" }, svg).textContent = s;
  }
  const points = info.frames.map((f) => `${x(f.charged)},${y(f.steer_lmin_log)}`).join(" ");
  const color = getComputedStyle(svg).getPropertyValue("--arm").trim() || "#333";
  if (points) el("polyline", { points, fill: "none", stroke: color, "stroke-width": 1.2 }, svg);
  for (const f of info.frames) {
    el("circle", { cx: x(f.charged), cy: y(f.steer_lmin_log), r: 2.2, fill: f.recorded ? color : "#fff", stroke: color }, svg);
  }
  if (info.best) {
    el("circle", { cx: x(info.best.charged), cy: y(info.best.steer_lmin_log), r: 5, fill: "none", stroke: "#1d1f21" }, svg);
  }
}

function drawPath(svg, episode, info, target) {
  svg.replaceChildren();
  const pts = info.frames.map((f) => f.acquired);
  const extent = Math.max(4, ...pts.flat().map(Math.abs), ...(target ? target.map(Math.abs) : [0]));
  const color = getComputedStyle(svg).getPropertyValue("--arm").trim() || "#333";
  [[1, "stig X"], [2, "stig Y"]].forEach(([axis, name], panel) => {
    const ox = panel * 150;
    const sx = (v) => ox + 75 + (v / extent) * 62;
    const sy = (v) => 56 - (v / extent) * 46;
    el("line", { x1: ox + 13, y1: 56, x2: ox + 137, y2: 56, stroke: "#eee" }, svg);
    el("line", { x1: ox + 75, y1: 10, x2: ox + 75, y2: 102, stroke: "#eee" }, svg);
    el("text", { x: ox + 137, y: 116, "text-anchor": "end" }, svg).textContent = "focus →";
    el("text", { x: ox + 4, y: 9 }, svg).textContent = name + " ↑";
    const line = pts.map((p) => `${sx(p[0])},${sy(p[axis])}`).join(" ");
    if (line) el("polyline", { points: line, fill: "none", stroke: color, "stroke-width": 1.2, "stroke-linejoin": "round" }, svg);
    el("rect", { x: sx(0) - 2.5, y: sy(0) - 2.5, width: 5, height: 5, fill: "#1d1f21" }, svg);
    if (pts.length) {
      const p = pts[pts.length - 1];
      el("circle", { cx: sx(p[0]), cy: sy(p[axis]), r: 3, fill: color }, svg);
    }
    if (target) {
      const tx = sx(target[0]);
      const ty = sy(target[axis]);
      el("path", { d: `M${tx - 4},${ty - 4}L${tx + 4},${ty + 4}M${tx - 4},${ty + 4}L${tx + 4},${ty - 4}`, stroke: "#1d1f21", "stroke-width": 1.5 }, svg);
    }
  });
}

function renderPane(pane) {
  const root = document.querySelector(`.pane[data-pane="${pane}"]`);
  const arm = state.arms[pane];
  const episode = armEpisode(pane);
  const info = summarize(episode);
  const show = revealed();
  root.style.setProperty("--arm", ARMS[arm].color);
  $(".arm-name", root).textContent = ARMS[arm].label;
  const paid = info.last.charged;
  $(".status", root).textContent = info.done ? `ended at scan ${paid}` : `scan ${paid} / ${currentCase().cap}`;
  const img = $("img", root);
  const src = info.lastFrame.frame_file.replace(/^frames\//, "data/frames/");
  if (img.getAttribute("src") !== src) img.setAttribute("src", src);
  img.alt = `Micrograph acquired at ${fmt(info.lastFrame.acquired)} relative to start`;
  $(".hud-scan", root).textContent = `acquired ${fmt(info.lastFrame.acquired)} · frame ${info.lastFrame.frame.slice(0, 8)}`;
  $(".hud-origin", root).textContent = info.lastFrame.recorded ? "recorded" : "rendered margin";
  const banner = $(".banner", root);
  if (info.done) {
    banner.hidden = false;
    const what = EVENT_LABELS[info.last.kind];
    banner.textContent = show
      ? `${what} at scan ${paid}: ${OUTCOMES[episode.outcome]}`
      : `${what} at scan ${paid} · verdict when both controllers finish`;
  } else {
    banner.hidden = true;
  }
  $(".r-acquired", root).textContent = fmt(info.lastFrame.acquired);
  $(".r-requested", root).textContent = info.lastRequest ? fmt(info.lastRequest.request) : "–";
  $(".r-event", root).textContent = EVENT_LABELS[info.last.kind];
  $(".r-score", root).textContent = info.lastFrame.steer_lmin_log.toFixed(4);
  $(".r-best", root).textContent = info.best ? `${fmt(info.best.acquired)} @ scan ${info.best.charged}` : "–";
  $(".r-visits", root).textContent = info.settings.size;
  drawScore($(".score", root), episode, info);
  drawPath($(".path", root), episode, info, show ? currentCase().target_relative : null);
  const body = $("tbody", root);
  if (body.dataset.key !== `${state.caseIndex}:${arm}`) {
    body.dataset.key = `${state.caseIndex}:${arm}`;
    body.replaceChildren();
    let previous = 0;
    for (const e of episode.events) {
      const row = document.createElement("tr");
      const cost = e.charged - previous;
      previous = e.charged;
      row.dataset.charged = e.charged;
      if (!cost) row.classList.add("free");
      const frame = e.frame ? `${e.frame.slice(0, 8)} ${e.recorded ? "rec" : "margin"}` : "";
      const score = e.steer_lmin_log !== undefined ? e.steer_lmin_log.toFixed(3) : "";
      for (const text of [e.index, EVENT_LABELS[e.kind] || e.kind, fmt(e.request), fmt(e.acquired), cost ? "+1" : "0", e.charged, frame, score]) {
        const cell = document.createElement("td");
        cell.textContent = text;
        row.appendChild(cell);
      }
      body.appendChild(row);
    }
  }
  const rows = [...body.rows];
  let current = null;
  for (const row of rows) {
    const future = Number(row.dataset.charged) > state.t;
    row.classList.toggle("future", future);
    row.classList.remove("current");
    if (!future) current = row;
  }
  if (current) {
    current.classList.add("current");
    const wrap = body.closest(".ledger-wrap");
    wrap.scrollTop = Math.max(0, current.offsetTop - wrap.clientHeight + 2 * current.offsetHeight);
  }
}

function renderVerdict() {
  const box = $("#verdict");
  if (!revealed()) {
    box.hidden = true;
    return;
  }
  const c = currentCase();
  const lines = [0, 1].map((pane) => {
    const e = armEpisode(pane);
    return `${ARMS[state.arms[pane]].label}: ${OUTCOMES[e.outcome]}; final setting ${fmt(e.last_acquired)}, ` +
      `distance ${e.distance} ${e.distance === 1 ? "step" : "steps"}, ${e.charges} paid scans.`;
  });
  box.hidden = false;
  box.innerHTML = "";
  const h = document.createElement("h2");
  h.textContent = `Expert setting ${fmt(c.target_relative)} relative to the start (${c.volume}, cap ${c.cap})`;
  box.appendChild(h);
  for (const line of lines) {
    const p = document.createElement("div");
    p.textContent = line;
    box.appendChild(p);
  }
}

function render() {
  $("#clock").textContent = state.t;
  $("#cap").textContent = `/ ${currentCase().cap}`;
  renderPane(0);
  renderPane(1);
  renderVerdict();
  $("#play").textContent = state.timer ? "Pause" : "Play";
}

function setTime(t) {
  state.t = Math.min(Math.max(1, t), horizon());
  if (state.t >= horizon()) pause();
  render();
}

function pause() {
  clearInterval(state.timer);
  state.timer = null;
}

function play() {
  if (state.timer) {
    pause();
    render();
    return;
  }
  if (state.t >= horizon()) state.t = 1;
  state.timer = setInterval(() => setTime(state.t + 1), Number($("#rate").value));
  render();
}

function selectCase(index) {
  pause();
  state.caseIndex = index;
  $("#case").value = String(index);
  state.t = 1;
  preload();
  render();
}

function preload() {
  for (const arm of Object.values(currentCase().arms)) {
    for (const e of arm.events) if (e.frame_file) new Image().src = e.frame_file.replace(/^frames\//, "data/frames/");
  }
}

function setup(data) {
  state.data = data;
  const scores = data.frames.map((f) => f.steer_lmin_log);
  const pad = (Math.max(...scores) - Math.min(...scores)) * 0.06;
  state.scoreRange = [Math.min(...scores) - pad, Math.max(...scores) + pad];
  buildPanes();
  const caseSelect = $("#case");
  data.cases.forEach((c, i) => caseSelect.add(new Option(`Episode ${i + 1} · ${c.volume} · cap ${c.cap}`, String(i))));
  caseSelect.addEventListener("change", () => selectCase(Number(caseSelect.value)));
  ["#arm-left", "#arm-right"].forEach((id, pane) => {
    const select = $(id);
    for (const [key, arm] of Object.entries(ARMS)) select.add(new Option(arm.label, key));
    select.value = state.arms[pane];
    select.addEventListener("change", () => {
      pause();
      state.arms[pane] = select.value;
      state.t = 1;
      render();
    });
  });
  $("#reset").addEventListener("click", () => { pause(); setTime(1); });
  $("#back").addEventListener("click", () => { pause(); setTime(state.t - 1); });
  $("#step").addEventListener("click", () => { pause(); setTime(state.t + 1); });
  $("#play").addEventListener("click", play);
  $("#rate").addEventListener("change", () => { if (state.timer) { pause(); play(); } });
  document.addEventListener("keydown", (event) => {
    if (event.target.tagName === "SELECT") return;
    if (event.key === " ") { event.preventDefault(); play(); }
    else if (event.key === "ArrowRight") { pause(); setTime(state.t + 1); }
    else if (event.key === "ArrowLeft") { pause(); setTime(state.t - 1); }
    else if (event.key === "r" || event.key === "R") { pause(); setTime(1); }
    else if (["1", "2", "3"].includes(event.key) && Number(event.key) <= data.cases.length) selectCase(Number(event.key) - 1);
  });
  selectCase(0);
}

fetch("data/cases.json")
  .then((response) => {
    if (!response.ok) throw new Error(`cases.json: HTTP ${response.status}`);
    return response.json();
  })
  .then(setup)
  .catch((error) => {
    document.body.insertAdjacentHTML("afterbegin", `<p role="alert" style="padding:8px;background:#fff">Could not load replay data: ${error.message}</p>`);
  });
