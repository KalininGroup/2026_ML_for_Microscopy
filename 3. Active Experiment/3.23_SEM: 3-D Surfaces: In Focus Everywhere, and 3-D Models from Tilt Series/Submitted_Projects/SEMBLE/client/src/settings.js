import { getParams, createJob } from "./api.js";
import { pending } from "./state.js";
import { icons } from "./icons.js";
import { inspectStack } from "./inspect-stack.js";
import "./settings.css";

const help = {
  window_px: "Larger windows stabilize focus estimates but can blur boundaries between features.",
  dog_sigma_px: "Smaller values emphasize finer textures. Increase to suppress high-frequency noise.",
  smooth: "Reduce noise in the height map while preserving edges in the image.",
  lam: "Higher values give more weight to neighboring height estimates.",
  sigma_i: "Lower values stop smoothing at weaker intensity changes.",
  ds: "Higher values use a coarser grid for faster smoothing with less spatial detail.",
  median: "Filter isolated height spikes before smoothing. Use 1 to turn off.",
  subframe: "Fit the focus peak between recorded planes when at least three frames are available.",
  lod_faces: "Limit the number of faces displayed in the interactive model.",
};

function controls(form, spec) {
  const fields = {};
  for (const [name, s] of Object.entries(spec)) {
    const row = document.createElement("div");
    row.className = "setting-line";
    const label = document.createElement("label");
    label.htmlFor = "opt-" + name;
    label.textContent = s.label;
    const hint = document.createElement("button");
    hint.type = "button";
    hint.className = "option-help";
    hint.textContent = "i";
    hint.setAttribute("aria-label", s.label + " help");
    hint.dataset.tip = help[name === "focus_window" ? "window_px" : name] || s.label;
    const el = fields[name] = document.createElement("input");
    el.name = name;
    el.id = label.htmlFor;
    if (s.type === "bool") {
      el.type = "checkbox";
      el.defaultChecked = s.default;
    } else {
      Object.assign(el, { type: "number", min: s.min, max: s.max, required: true,
        step: s.type === "float" ? "any" : 1, defaultValue: s.default });
      hint.dataset.tip += " Range " + s.min + "–" + s.max + ".";
    }
    row.append(label, hint, el);
    const advanced = ["lam","sigma_i","ds","median","subframe"].includes(name);
    form.querySelector(advanced ? "#advanced-fields" : "#primary-fields").append(row);
  }
  form.querySelector("details").hidden = !fields.smooth;
  function update() {
    for (const n of ["lam","sigma_i","ds"]) if (fields[n]) fields[n].disabled = !fields.smooth.checked;
    form.querySelector("#run").disabled = !form.checkValidity();
    const bad = form.querySelector("input:invalid");
    form.querySelector("#parameter-error").textContent = bad ? spec[bad.name].label + " — " + bad.validationMessage : "";
  }
  form.oninput = update;
  form.onreset = event => {
    event.preventDefault();
    for (const [name, el] of Object.entries(fields)) {
      if (el.type === "checkbox") el.checked = spec[name].default;
      else el.value = spec[name].default;
    }
    update();
  };
  update();
  return () => Object.fromEntries(Object.entries(fields).filter(([,el]) => !el.disabled)
    .map(([k, el]) => [k, el.type === "checkbox" ? el.checked : el.valueAsNumber]));
}

function preview(root, data, s2, signal) {
  const { urls, wds, meta, size } = data;
  const $ = id => root.querySelector("#" + id);
  const n = urls.length;
  const wd = v => v.toFixed(5) + " mm";
  const sorted = [...new Set(wds)].sort((a,b) => a-b);
  const low = sorted[0], high = sorted.at(-1);
  const steps = sorted.slice(1).map((v,i) => (v - sorted[i]) * 1000);
  const step = s2 && (!steps.length ? "Single frame" : Math.max(...steps)-Math.min(...steps) < .001 ? steps[0].toFixed(3) + " µm" : "Variable");
  const sample = meta.specimen || meta.sample || ({"S2-a":"Tin balls","S2-b":"Tin balls","S2-c":"Silk paper","S2-d":"Silk paper"})[meta.task];
  const unit = (v,u) => v == null ? null : v + " " + u;
  const details = [
    ["Task", meta.task || (s2 ? "S2" : "S3")], ["Sample", sample], ["Detector", meta.detector],
    ["Voltage", unit(meta.kv,"kV")], ["Magnification", meta.mag && Number(meta.mag).toLocaleString("en-US")+"×"],
    ["Resolution", size.join(" × ")+" px"], ["Pixel size", meta.pixel_nm == null ? null : Number(Number(meta.pixel_nm).toPrecision(4)) + " nm"],
    ["Aperture", unit(meta.aperture_um,"µm")], ["Frames", n], ...(s2 ? [["WD step",step]] : []),
    ...(s2 ? [] : [["Views", new Set(meta.frames.map(f => f.tilt_deg + "/" + f.rot_deg)).size]]),
    ["Acquisition", meta.instrument_time_s == null ? null : Number(meta.instrument_time_s).toFixed(1) + " s"],
    ["Metadata file", meta.meta_file],
  ];
  for (const [key,value] of details) {
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = key;
    dd.textContent = value ?? "Unknown";
    $("details-list").append(dt, dd);
  }
  const img = $("preview-img"), slider = $("frame-slider");
  slider.max = n;
  let current = 0, timer;
  const dots = [];
  if (s2) {
    $("wd-stats").textContent = "Min " + wd(low) + "   ·   Max " + wd(high) + "   ·   Step " + step;
    wds.forEach((value,i) => {
      const dot = document.createElement("button");
      dot.type = "button";
      dot.style.left = (high > low ? (value-low)/(high-low)*100 : 50) + "%";
      dot.title = "Frame " + (i+1) + " · " + wd(value);
      dot.setAttribute("aria-label", dot.title);
      dot.onclick = () => { stop(); show(i); };
      dots.push(dot);
      $("wd-line").append(dot);
    });
  }
  function show(i) {
    current = (i+n)%n;
    slider.value = current+1;
    img.src = urls[current];
    img.alt = "SEM frame " + (current+1);
    $("frame-count").textContent = (current+1)+" / "+n;
    $("frame-wd").textContent = s2 ? wd(wds[current]) : "Tilt " + (meta.frames[current].tilt_deg ?? "—") + "° · Rotation " + (meta.frames[current].rot_deg ?? "—") + "°";
    dots.forEach((d,j) => d.setAttribute("aria-pressed", j === current));
  }
  function stop() {
    clearInterval(timer);
    timer = null;
    $("play").textContent = "▶";
    $("play").setAttribute("aria-label","Play frames");
  }
  $("play").onclick = () => {
    if (timer) return stop();
    $("play").textContent = "Ⅱ";
    $("play").setAttribute("aria-label","Pause frames");
    timer = setInterval(() => show(current+1), 750);
  };
  $("prev").onclick = () => { stop(); show(current-1); };
  $("next-frame").onclick = () => { stop(); show(current+1); };
  slider.oninput = () => { stop(); show(Number(slider.value)-1); };
  const viewport = $("frame-view");
  viewport.style.aspectRatio = size.join(" / ");
  viewport.onmousemove = e => {
    const b = viewport.getBoundingClientRect();
    img.style.transformOrigin = (e.clientX-b.left)+"px "+(e.clientY-b.top)+"px";
    img.style.transform = "scale(3)";
  };
  viewport.onmouseleave = () => { img.style.transform = ""; };
  signal.addEventListener("abort",stop,{once:true});
  show(Math.floor(n/2));
}

export function showSettings(app) {
  const {kind,file} = pending;
  if (!file) { location.hash = "#/"; return; }
  const s2 = kind === "s2";
  const controller = new AbortController();
  const {signal} = controller;
  app.innerHTML = `<form class="stack-settings">
    <div class="setup-heading"><div><h2 class="page-title">${s2 ? "S2 · Focus stack" : "S3 · Tilt series"}</h2>
    <div class="hint" id="set-name"></div></div><span id="check-state" role="status">Checking ZIP…</span></div>
    <div id="setup-content" hidden>
      <div class="setup-columns">
        <section class="box"><h2>${icons.file} Image details</h2><dl id="details-list"></dl></section>
        <section class="box frame-card"><h2>${icons.image} Frame preview <span id="frame-count"></span></h2>
          <div id="frame-view" title="Hover for 3× zoom"><img id="preview-img" alt=""></div>
          <div class="frame-controls">
            <button type="button" id="play" aria-label="Play frames">▶</button>
            <button type="button" id="prev" aria-label="Previous frame">${icons.back}</button>
            <input id="frame-slider" type="range" min="1" aria-label="Frame">
            <button type="button" id="next-frame" aria-label="Next frame">${icons.next}</button>
          </div>
          <div class="preview-note">Hover for 3× zoom <b id="frame-wd"></b></div>
        </section>
        <section class="box settings-options"><h2>${icons.sliders} Reconstruction</h2>
          <div id="primary-fields"></div>
          <details><summary>Advanced settings</summary><div id="advanced-fields"></div></details>
          <p class="error" id="parameter-error" role="alert"></p>
          <button class="btn" type="reset" id="reset">${icons.reset} Reset to defaults</button>
        </section>
      </div>
      <section class="box wd-chart" ${s2 ? "" : "hidden"}>
        <div><h2>${icons.height} Working distance</h2><span id="wd-stats"></span></div>
        <div id="wd-line" aria-label="Working distances in millimetres"></div>
      </section>
      <div class="checks">✓ Metadata &nbsp; ✓ All frames &nbsp; ✓ Dimensions &nbsp; ${s2 ? "✓ Working distances" : "✓ Tilt series"} &nbsp; ✓ Task match</div>
      <div class="outputs"><b>Outputs</b> ${s2 ? "Merged image (PNG) · Height (µm) and working distance (mm) maps · Numerical downloads (NPY)" : "3D model and preview (PLY), built from the focus stack of the view nearest to zero tilt"}</div>
    </div>
    <p id="run-error" class="error" role="alert"></p>
    <div class="setup-actions"><button type="button" id="back" class="btn">${icons.back} Back</button>
    <span id="run-state" role="status"></span>
    <button type="submit" id="run" class="btn primary" disabled>${icons.play} Run reconstruction</button></div>
  </form>`;
  const form = app.querySelector("form");
  const $ = id => form.querySelector("#"+id);
  $("set-name").textContent = file.name + " · " + (file.size/1048576).toFixed(1) + " MB";
  $("back").onclick = () => { location.hash = "#/"; };
  const check = $("check-state");
  Promise.all([getParams(kind), inspectStack(file, kind, signal, (i,n) => {
    check.textContent = "Checking frame "+i+" / "+n;
  })]).then(([schema, data]) => {
    if (signal.aborted) return;
    if (s2 && !schema.params.dog_sigma_px) throw Error("This server needs the updated S2 settings API.");
    preview(form, data, s2, signal);
    const read = controls(form, schema.params);
    const detector = String(data.meta.detector || "").toLowerCase();
    const code = ({inlens:"il",il:"il",se2:"se",se:"se",both:"both"})[detector];
    check.textContent = "✓ Valid frame set";
    check.className = "valid";
    $("setup-content").hidden = false;
    form.onsubmit = async e => {
      e.preventDefault();
      if ($("run").disabled) return;
      const values = read();
      $("run").disabled = $("back").disabled = true;
      $("setup-content").inert = true;
      $("run-state").textContent = "Uploading…";
      $("run-error").textContent = "";
      try {
        const {job_id} = await createJob(kind, file, values, code || "il");
        if (!signal.aborted) location.hash = "#/job/" + job_id;
      } catch (error) {
        $("run-error").textContent = error.message;
        $("run-state").textContent = "";
        $("run").disabled = $("back").disabled = false;
        $("setup-content").inert = false;
      }
    };
  }).catch(error => {
    if (signal.aborted) return;
    $("run").disabled = true;
    check.textContent = "This frame set cannot be used yet";
    $("run-error").textContent = error.message;
  });
  return () => controller.abort();
}
