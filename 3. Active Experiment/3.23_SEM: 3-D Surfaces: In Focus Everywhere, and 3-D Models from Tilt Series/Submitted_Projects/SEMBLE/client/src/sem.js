// Connect to GeminiSEM: pick a sample on the microscope and a challenge preset, see the parameters, and start an
// acquisition. The browser only talks to our server (/api/sem/...), never to the microscope. The run itself is a
// bench run, so progress, cancel and the result are on the run screen (#/run/<id>).
import { semStatus, semSamples, semPresets, semAlgorithms, semAcquire } from "./bench-api.js";
import { icons } from "./icons.js";
import { labelOf } from "./units.js";

const esc = (v) => String(v ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const SAMPLE_NAMES = { tin_balls: "Tin balls", paper: "Silk paper", spheres: "SiO2 spheres", cubes: "MgO cubes",
  fracture: "Al2O3 fracture surface", pollen: "Pollen-like particles" };

function paramRow(key, value) {
  const id = "sp-" + key;
  if (typeof value === "boolean")
    return `<tr><td><label for="${id}">${esc(labelOf(key))}</label></td><td><input type="checkbox" id="${id}" ${value ? "checked" : ""}></td></tr>`;
  const num = typeof value === "number";
  return `<tr><td><label for="${id}">${esc(labelOf(key))}</label></td><td><input type="${num ? "number" : "text"}" id="${id}" value="${esc(value)}"${num ? ' step="any"' : ""}></td></tr>`;
}

export function showSem(app, stage) {
  const s2 = stage === "s2";
  app.innerHTML = `
    <div>
      <h2 class="page-title">${icons.play} ${s2 ? "S2 · Focus stack" : "S3 · Tilt series"} from the GeminiSEM</h2>
      <p class="page-sub">Pick a sample and a challenge preset. The server records the frames on the microscope and
        sends them to the same analysis as an upload.</p>
    </div>
    <div class="box">
      <div class="row"><h2 class="grow">${icons.sliders} Microscope</h2>
        <span class="status" id="sem-state">connecting...</span>
        <button id="sem-retry" class="btn">${icons.reset} Check again</button></div>
      <p id="sem-detail" class="hint"></p>
      <p id="sem-error" class="error" role="alert"></p>
    </div>
    <div class="grid-2" id="sem-setup" hidden>
      <div class="box">
        <h2>${icons.stack} 1. Sample</h2>
        <div id="sem-samples" class="hint">loading...</div>
        <h2 style="margin-top:1rem">${icons.file} 2. Preset</h2>
        <div id="sem-presets" class="hint">pick a sample</div>
      </div>
      <div class="box">
        <h2>${icons.flask} 3. Algorithm</h2>
        <p class="field"><span class="name">Records and reconstructs (fixed for this task)</span>
          <b id="sem-algo"></b></p>
        <p id="sem-algo-about" class="hint"></p>
        <h2 style="margin-top:1rem">${icons.sliders} 4. Parameters</h2>
        <div id="sem-fixed"></div>
        <div id="sem-params" class="hint">pick a preset</div>
        <div class="row" style="margin-top:0.8rem">
          <label class="field"><span class="name">Seed (which specimen instance, 0 to 899; 900 to 999 are reserved)</span>
            <input type="number" id="sem-seed" value="3" min="0" max="899" step="1" style="width:6rem"></label>
        </div>
        <div class="row">
          <button id="sem-run" class="btn primary" disabled>${icons.play} Acquire and reconstruct</button>
          <span id="sem-run-state" class="grow" role="status"></span>
        </div>
        <p id="sem-run-error" class="error" role="alert"></p>
      </div>
    </div>
    <div class="row"><button id="sem-back" class="btn">${icons.back} Back to upload</button></div>`;

  const $ = (id) => document.getElementById(id);
  let stopped = false, timer = null, online = false, busy = null;
  let shownParams = {};
  let samples = [], presets = [], algorithms = [], sample = null, preset = null, algo = null;

  $("sem-back").onclick = () => { location.hash = "#/"; };
  $("sem-retry").onclick = () => check();

  function refreshRun() {
    $("sem-run").disabled = !(online && !busy && preset && algo);
  }

  async function check() {
    clearTimeout(timer);
    if (stopped) return;
    const state = $("sem-state");
    try {
      const st = await semStatus();
      if (stopped) return;
      online = !!st.ok;
      busy = st.busy;
      $("sem-error").textContent = st.ok ? "" : (st.error || "The microscope did not answer.");
      // One line per microscope: free, working (with a link to its run) or not answering.
      const ms = st.microscopes || [st];
      const many = ms.length > 1;
      const running = ms.filter((m) => m.busy);
      const lines = ms.map((m, i) => {
        const name = (many ? "Microscope " + (i + 1) : esc(m.label)) + (m.port ? ` (port ${m.port})` : "");
        if (m.busy) return `${name}: ${esc(m.busy.status)} ${esc(m.busy.task)}, seed ${esc(m.busy.seed)}. <a href="#/run/${encodeURIComponent(m.busy.run_id)}">Open it</a> to watch or cancel.`;
        if (!m.ok) return `${name}: not answering. ${esc(m.error || "")}`;
        const x = m.state || {};
        return `${name}: free${[x.name, x.vacuum, x.runup].filter(Boolean).length ? ". " + esc([x.name, x.vacuum, x.runup].filter(Boolean).join(", ")) : ""}.`;
      });
      $("sem-detail").innerHTML = (many ? `${esc(st.label)}: ${st.free} of ${st.total} free.<br>` : "") + lines.join("<br>");
      if (!st.ok) { state.textContent = "offline"; state.className = "status failed"; }
      else if (busy) { state.textContent = many ? "all busy" : "busy"; state.className = "status running"; }
      else {
        state.textContent = running.length ? `connected, ${st.free} free` : "connected";
        state.className = "status done";
      }
    } catch (e) {
      online = false;
      state.textContent = "error"; state.className = "status failed";
      $("sem-error").textContent = e.message;
    }
    if (online && $("sem-setup").hidden) loadLists();
    refreshRun();
    timer = setTimeout(check, 5000);
  }

  async function loadLists() {
    $("sem-setup").hidden = false;
    try {
      [samples, presets, algorithms] = await Promise.all([semSamples(stage), semPresets(stage), semAlgorithms(stage)]);
    } catch (e) {
      $("sem-samples").textContent = "";
      $("sem-run-error").textContent = e.message;
      return;
    }
    if (stopped) return;
    if (!samples.length) {
      $("sem-samples").textContent = "The microscope has no sample for this stage.";
      return;
    }
    $("sem-samples").className = "";
    $("sem-samples").innerHTML = samples.map((s, i) => `<label class="example"><input type="radio" name="sem-sample" value="${esc(s.name)}" ${i ? "" : "checked"}>
      <span class="grow"><b>${esc(SAMPLE_NAMES[s.name] || s.name)}</b> <span class="hint">stub at x ${s.stub_mm[0]} mm, y ${s.stub_mm[1]} mm · ${esc(s.tasks.join(", "))}</span></span></label>`).join("");
    $("sem-samples").onchange = (e) => pickSample(e.target.value);
    pickSample(samples[0].name);
  }

  function pickSample(name) {
    sample = name;
    const mine = presets.filter((p) => p.sample === name);
    $("sem-presets").className = "";
    $("sem-presets").innerHTML = mine.map((p, i) => `<label class="example"><input type="radio" name="sem-preset" value="${esc(p.task)}" ${i ? "" : "checked"}>
      <span class="grow"><b>${esc(p.task)}</b> ${esc(p.label)}</span></label>`).join("") || "No preset for this sample.";
    $("sem-presets").onchange = (e) => pickPreset(e.target.value);
    pickPreset(mine.length ? mine[0].task : null);
  }

  function pickPreset(task) {
    preset = presets.find((p) => p.task === task) || null;
    if (!preset) { $("sem-fixed").innerHTML = ""; $("sem-params").textContent = "pick a preset"; refreshRun(); return; }
    // Each task runs only its preset's algorithm: no choice here, and the server refuses any other.
    const broken = algorithms.filter((a) => a.error);
    if (broken.length) $("sem-run-error").textContent = "Not loadable: " + broken.map((a) => a.name + " (" + a.error + ")").join("; ");
    showParams();
  }

  function showParams() {
    // the task's fixed values first, so they always match the picked preset, even when its algorithm cannot load
    const fixed = s2
      ? [["High tension", preset.kv + " kV"], ["Magnification", Number(preset.mag).toLocaleString("en-US") + "×"],
         ["Target resolution", preset.target_nm + " nm"], ["Relief", preset.relief_um + " µm"],
         ["Aperture", preset.aperture_um + " µm (20 µm or larger is required)"]]
      : [["Region", preset.region_um + " µm"], ["Scoring tolerance", preset.tau_nm + " nm"],
         ["Scored views", "tilt 0 to 60°, all rotations"]];
    $("sem-fixed").innerHTML = `<table class="runs-table compact"><caption>${s2 ? "Fixed by the task" : "Task"}</caption>
      ${fixed.map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(v)}</td></tr>`).join("")}</table>`;
    algo = algorithms.find((a) => !a.error && a.name === preset.default_solver) || null;
    $("sem-algo").textContent = algo ? algo.label || algo.name : preset.default_solver;
    if (!algo) { $("sem-algo-about").textContent = ""; $("sem-params").textContent = "No algorithm for this task yet."; preset && refreshRun(); $("sem-run").disabled = true; return; }
    $("sem-algo-about").textContent = algo.summary || "No description (add a README.md to solvers/" + algo.name + "/).";
    // this algorithm's defaults, then the preset's values for the parameters it knows
    const known = Object.keys(algo.params);
    const params = { ...algo.params, ...Object.fromEntries(Object.entries(preset.overrides || {}).filter(([k]) => known.includes(k))) };
    shownParams = params;
    const note = preset.proposed ? `<p class="hint">The brief gives no kV, magnification or tilt angles for S3. These are our defaults: change them as needed. Views are tilt:rotation in degrees (tilt −4 to 70).</p>` : "";
    $("sem-params").className = "";
    $("sem-params").innerHTML = `${note}<table class="runs-table compact"><caption>Editable (${esc(algo.label || algo.name)})</caption>
      ${Object.entries(params).map(([k, v]) => paramRow(k, v)).join("") || '<tr><td colspan="2" class="hint">This algorithm has no parameters.</td></tr>'}</table>`;
    refreshRun();
  }

  function readParams() {
    const out = {};
    for (const [key, def] of Object.entries(shownParams)) {
      const el = $("sp-" + key);
      if (!el) continue;
      if (typeof def === "boolean") out[key] = el.checked;
      else if (typeof def === "number") out[key] = el.value.trim() === "" ? def : Number(el.value);
      else out[key] = el.value;
    }
    return out;
  }

  $("sem-run").onclick = async () => {
    if (!preset) return;
    $("sem-run").disabled = true;
    $("sem-run-error").textContent = "";
    $("sem-run-state").textContent = "Starting...";
    try {
      const { run_id } = await semAcquire(preset.task, Number($("sem-seed").value), readParams(), algo.name);
      if (!stopped) location.hash = "#/run/" + run_id;
    } catch (e) {
      $("sem-run-error").textContent = e.message;
      $("sem-run-state").textContent = "";
      check();
    }
  };

  check();
  return () => { stopped = true; clearTimeout(timer); };
}
