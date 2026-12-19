// "Focus stack" viewer at the end of a run report: a slider over the frames the merged image was built from.
// Each frame is focused at its own working distance, so dragging the slider moves the sharp region.
import { icons } from "./icons.js";

const UM = " µm";

/** The frames of the stack, shortest working distance first. meta.frames lists every recorded frame; when the run
 *  records one more frame than the WD legend has levels, that last one is the extra grab taken for scoring, not part
 *  of the stack (the server's legend skips it the same way). */
export function stackFrames(meta, levels) {
  const frames = (meta && meta.frames) || [];
  const stack = levels && levels.length === frames.length - 1 ? frames.slice(0, -1) : frames;
  return stack.map((f, i) => ({ file: f.file, wdUm: f.wd_mm * 1000, share: levels && levels[i] ? levels[i].share : null }));
}

const pct = (s) => (s > 0 && s < 0.001 ? "<0.1%" : (s * 100).toFixed(1) + "%");

/**
 * Add the viewer as a box at the end of `container`.
 *  frames: from stackFrames();  urlOf(file) gives the URL of a frame file;  thumbOf(file) a small preview or null.
 * Returns a function that stops the background loading (call it when the screen is left).
 */
export function showFrames(container, frames, urlOf, thumbOf) {
  if (frames.length < 2) return () => {};
  const box = document.createElement("div");
  box.className = "box frames";
  box.innerHTML = `
    <h2>${icons.image} Focus stack: the ${frames.length} recorded frames</h2>
    <p class="hint">These are the frames the merged image is built from. Each was recorded at a different working
      distance, so the sharp area moves as you step through them. Drag the slider, use the buttons, or press the
      left and right arrow keys while the slider is selected.</p>
    <div class="frame-controls">
      <button class="btn" id="frame-prev" title="Previous frame" aria-label="Previous frame">&#9664;</button>
      <input type="range" id="frame-slider" min="1" max="${frames.length}" value="1" step="1" aria-label="Frame">
      <button class="btn" id="frame-next" title="Next frame" aria-label="Next frame">&#9654;</button>
      <span class="frame-label" id="frame-label"></span>
    </div>
    <div class="frame-stage"><img id="frame-img" alt="recorded frame"></div>`;
  container.append(box);

  const $ = (id) => box.querySelector("#" + id);
  const slider = $("frame-slider");
  const img = $("frame-img");
  let stopped = false;
  const loaded = new Set();            // frames already in the browser's cache

  function load(i) {                   // fetch frame i into the cache, resolve when it is ready
    return new Promise((resolve) => {
      if (loaded.has(i)) return resolve();
      const im = new Image();
      im.onload = im.onerror = () => { loaded.add(i); resolve(); };
      im.src = urlOf(frames[i].file);
    });
  }

  let current = -1;
  function show(i) {
    i = Math.max(0, Math.min(frames.length - 1, i));
    current = i;
    slider.value = String(i + 1);
    const f = frames[i];
    $("frame-label").innerHTML = `<b>Frame ${i + 1} of ${frames.length}</b> &nbsp; working distance <b>${f.wdUm.toFixed(1)}${UM}</b>`
      + (f.share == null ? "" : ` &nbsp; <span class="muted">${f.share === 0 ? "no pixel is taken from it" : pct(f.share) + " of the merged image comes from it"}</span>`);
    const full = urlOf(f.file);
    if (loaded.has(i)) {
      img.src = full;
    } else {
      const thumb = thumbOf && thumbOf(f.file);
      if (thumb) img.src = thumb;      // a small preview while the full frame loads
      load(i).then(() => { if (current === i && !stopped) img.src = full; });
    }
    load(Math.min(frames.length - 1, i + 1));   // the next one, so stepping forward is instant
  }

  slider.addEventListener("input", () => show(Number(slider.value) - 1));
  $("frame-prev").onclick = () => show(current - 1);
  $("frame-next").onclick = () => show(current + 1);

  show(0);
  (async () => {                       // then fetch the rest one by one in the background
    for (let i = 0; i < frames.length && !stopped; i++) await load(i);
  })();
  return () => { stopped = true; box.remove(); };
}
