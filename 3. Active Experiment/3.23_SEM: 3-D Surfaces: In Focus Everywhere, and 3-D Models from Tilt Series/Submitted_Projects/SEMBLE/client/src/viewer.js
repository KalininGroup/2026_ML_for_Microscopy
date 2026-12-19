// S3 3D viewer (three.js). Loads model_lod.ply first (small, fast), then swaps in model.ply when it has downloaded.
// Mouse: left drag rotates, wheel zooms, right drag pans. Units are um, z is up.
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { PLYLoader } from "three/examples/jsm/loaders/PLYLoader.js";
import { icons } from "./icons.js";

// Colours a user can give the model. The default (no override) keeps the model's own colours, else the grey-blue.
const PALETTE = [
  ["Steel blue", "#3d6fb0"], ["Teal", "#1f9e9a"], ["Green", "#4caf50"], ["Amber", "#f2b134"],
  ["Orange", "#ee7b30"], ["Red", "#d64545"], ["Pink", "#e87ab0"], ["Purple", "#8a5cc8"],
  ["Grey", "#8c8c8c"], ["White", "#f5f5f5"], ["Black", "#1a1a1a"],
];

// urlFor(name): file name (as listed in `files`) -> URL. Lets both the job flow (/api/jobs) and the bench run
// flow (/api/runs) share this viewer.
export function showViewer(box, urlFor, files) {
  box.innerHTML = `
    <div class="box">
      <div class="row">
        <span class="grow" id="model-state">loading preview model...</span>
        <button id="reset" class="btn">${icons.reset} Reset view</button>
      </div>
      <div class="row palette" role="group" aria-label="Model colour">
        <span class="palette-label">Colour</span>
        <button type="button" class="swatch swatch-default active" data-color="" title="Default colour" aria-label="Default colour" aria-pressed="true">Default</button>
        ${PALETTE.map(([name, hex]) => `<button type="button" class="swatch" data-color="${hex}" title="${name}" aria-label="${name}" aria-pressed="false" style="background:${hex}"></button>`).join("")}
        <button type="button" class="swatch swatch-custom" id="custom-toggle" title="Pick any colour" aria-expanded="false" aria-controls="custom-panel"><span class="custom-dot" id="custom-dot"></span>Custom</button>
      </div>
      <div class="custom-panel" id="custom-panel" hidden>
        <label>Hue <input type="range" id="c-h" min="0" max="360" value="215" class="c-range c-hue"></label>
        <label>Saturation <input type="range" id="c-s" min="0" max="100" value="100" class="c-range"></label>
        <label>Lightness <input type="range" id="c-l" min="0" max="100" value="65" class="c-range"></label>
        <label>Hex <input type="text" id="c-hex" value="#4f8cff" maxlength="7" spellcheck="false" autocomplete="off" class="c-hex"></label>
      </div>
      <div id="stage" class="stage"></div>
      <p id="model-error" class="error"></p>
      <p class="hint">Left drag: rotate. Wheel: zoom. Right drag: pan. Units: um, z up.</p>
    </div>`;
  const stage = box.querySelector("#stage");
  const stateEl = box.querySelector("#model-state");
  const errEl = box.querySelector("#model-error");

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  stage.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  const BG = { light: new THREE.Color(0xefede4), dark: new THREE.Color(0x141413) };  // follows the theme switch
  scene.background = BG.light;
  const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 1e6);
  camera.up.set(0, 0, 1);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  scene.add(new THREE.AmbientLight(0xffffff, 0.6));
  const light = new THREE.DirectionalLight(0xffffff, 1.2);
  scene.add(light);

  let object = null;
  let home = null; // {position, target} of the first fit, for Reset view

  function resize() {
    const w = stage.clientWidth || 600;
    const h = stage.clientHeight || 450;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(stage);
  resize();

  function fit(geometry) {
    geometry.computeBoundingSphere();
    const { center, radius } = geometry.boundingSphere;
    const dist = radius / Math.sin((camera.fov * Math.PI) / 360);
    camera.position.set(center.x + dist * 0.6, center.y - dist * 0.8, center.z + dist * 0.6);
    camera.near = radius / 100;
    camera.far = radius * 100;
    camera.updateProjectionMatrix();
    controls.target.copy(center);
    controls.update();
    home = { position: camera.position.clone(), target: center.clone() };
  }

  // The chosen colour (a hex string) or null for the default. It outlives the swap from preview to full model.
  let chosen = null;
  function applyColour() {
    if (!object) return;
    const m = object.material;
    const hasColor = !!object.geometry.attributes.color;
    if (chosen) {
      m.vertexColors = false;
      m.color.set(chosen);
    } else {
      m.vertexColors = hasColor;
      m.color.set(hasColor ? 0xffffff : object.isPoints ? 0x335577 : 0x8899aa);
    }
    m.needsUpdate = true;
  }
  const swatches = [...box.querySelectorAll("button.swatch")];
  const customBtn = box.querySelector("#custom-toggle");
  const panel = box.querySelector("#custom-panel");
  const dot = box.querySelector("#custom-dot");
  const [rh, rs, rl] = ["#c-h", "#c-s", "#c-l"].map((s) => box.querySelector(s));
  const hexIn = box.querySelector("#c-hex");
  function choose(hex, from) {
    chosen = hex || null;
    swatches.forEach((b) => { const on = b === from; b.classList.toggle("active", on); b.setAttribute("aria-pressed", String(on)); });
    customBtn.classList.toggle("active", from === customBtn);
    applyColour();
  }
  swatches.forEach((b) => {
    if (b === customBtn) return;
    b.onclick = () => choose(b.dataset.color, b);
  });

  // The custom picker is a panel in the page, between the colour row and the model, so it never covers the model
  // (the browser's own colour window would). It opens and closes with the Custom button.
  const hslToHex = (h, s, l) => {
    s /= 100; l /= 100;
    const a = s * Math.min(l, 1 - l);
    const f = (n) => { const k = (n + h / 30) % 12; return Math.round(255 * (l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1)))).toString(16).padStart(2, "0"); };
    return `#${f(0)}${f(8)}${f(4)}`;
  };
  const hexToHsl = (hex) => {
    const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn, l = (mx + mn) / 2;
    const s = d === 0 ? 0 : d / (1 - Math.abs(2 * l - 1));
    let h = 0;
    if (d) h = mx === r ? ((g - b) / d) % 6 : mx === g ? (b - r) / d + 2 : (r - g) / d + 4;
    return [Math.round(((h * 60) + 360) % 360), Math.round(s * 100), Math.round(l * 100)];
  };
  function paintSliders() {
    const h = +rh.value, s = +rs.value, l = +rl.value;
    rs.style.background = `linear-gradient(to right, ${hslToHex(h, 0, l)}, ${hslToHex(h, 100, l)})`;
    rl.style.background = `linear-gradient(to right, #000, ${hslToHex(h, s, 50)}, #fff)`;
  }
  function fromSliders() {
    const hex = hslToHex(+rh.value, +rs.value, +rl.value);
    hexIn.value = hex;
    dot.style.background = hex;
    paintSliders();
    choose(hex, customBtn);
  }
  [rh, rs, rl].forEach((r) => { r.oninput = fromSliders; });
  hexIn.oninput = () => {
    let v = hexIn.value.trim();
    if (!v.startsWith("#")) v = "#" + v;
    if (!/^#[0-9a-fA-F]{6}$/.test(v)) return;       // wait until it is a full colour
    [rh.value, rs.value, rl.value] = hexToHsl(v);
    dot.style.background = v;
    paintSliders();
    choose(v.toLowerCase(), customBtn);
  };
  customBtn.onclick = () => {
    const open = panel.hidden;
    panel.hidden = !open;
    customBtn.setAttribute("aria-expanded", String(open));
    if (open) fromSliders();                         // opening picks the colour shown in the panel
  };
  dot.style.background = hexIn.value;
  paintSliders();

  function show(geometry, first) {
    if (!geometry.attributes.normal && geometry.index) geometry.computeVertexNormals();
    const hasColor = !!geometry.attributes.color;
    let next;
    if (geometry.index) {
      next = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
        color: hasColor ? 0xffffff : 0x8899aa, vertexColors: hasColor, side: THREE.DoubleSide, flatShading: !geometry.attributes.normal,
      }));
    } else {
      next = new THREE.Points(geometry, new THREE.PointsMaterial({ size: 1, sizeAttenuation: false, vertexColors: hasColor, color: hasColor ? 0xffffff : 0x335577 }));
    }
    if (object) {
      scene.remove(object);
      object.geometry.dispose();
      object.material.dispose();
    }
    object = next;
    applyColour();
    scene.add(object);
    if (first) fit(geometry); // keep the user's camera when the full model replaces the preview
  }

  let disposed = false;
  const loader = new PLYLoader();
  const load = (name) => new Promise((res, rej) => loader.load(urlFor(name), res, undefined, rej));

  (async () => {
    const lod = files.find((f) => f.endsWith("model_lod.ply"));
    const full = files.find((f) => f.endsWith("model.ply") && f !== lod);
    try {
      if (lod) {
        const g = await load(lod);
        if (disposed) return;
        show(g, true);
        stateEl.textContent = full ? "showing preview model (model_lod.ply), loading full model..." : "showing model_lod.ply";
      }
      if (full) {
        const g = await load(full);
        if (disposed) return;
        show(g, !lod);
        stateEl.textContent = "showing full model (model.ply)";
      }
      if (!lod && !full) stateEl.textContent = "this job has no model file";
    } catch (e) {
      if (!disposed) {
        stateEl.textContent = "could not load the model";
        errEl.textContent = String(e && e.message ? e.message : e);
      }
    }
  })();

  box.querySelector("#reset").onclick = () => {
    if (!home) return;
    camera.position.copy(home.position);
    controls.target.copy(home.target);
    controls.update();
  };

  function animate() {
    if (disposed) return;
    requestAnimationFrame(animate);
    const want = document.documentElement.dataset.theme === "dark" ? BG.dark : BG.light;
    if (scene.background !== want) scene.background = want;
    light.position.copy(camera.position);
    controls.update();
    renderer.render(scene, camera);
  }
  animate();

  return () => {
    disposed = true;
    observer.disconnect();
    controls.dispose();
    if (object) {
      object.geometry.dispose();
      object.material.dispose();
    }
    renderer.dispose();
  };
}
