// The three per-pixel outputs of S2: merged (all in focus) image, height map, working distance (WD) map.
// Both maps get a colour legend with real values, and hovering any map shows the values at that pixel.
import { icons } from "./icons.js";

// Colour stops as the server draws them: viridis (height, shaded by slope), RdBu_r (height error).
// The working distance map uses one turbo colour per frame; the server sends those colours with the legend.
const VIRIDIS = ["#440154", "#472d7b", "#3b528b", "#2c728e", "#21918c", "#28ae80", "#5ec962", "#addc30", "#fde725"];
const RDBU_R = ["#053061", "#2166ac", "#4393c3", "#92c5de", "#f7f7f7", "#f4a582", "#d6604d", "#b2182b", "#67001f"];

const UM = " µm";
const ticks = (lo, hi, n = 5) => Array.from({ length: n }, (_, i) => lo + ((hi - lo) * i) / (n - 1));

function legend(stops, labels, caption) {
  return `<div class="legend">
    <div class="legend-bar" style="background: linear-gradient(to right, ${stops.join(", ")})"></div>
    <div class="legend-labels">${labels.map((l) => `<span>${l}</span>`).join("")}</div>
    <p class="hint">${caption}</p></div>`;
}

export function heightLegend(ranges) {
  const r = ranges && ranges.height_um;
  if (!r) return legend(VIRIDIS, ["low", "", "", "", "high"], "Colour is height: dark purple is the lowest, yellow the highest.");
  return legend(VIRIDIS, ticks(0, r[1] - r[0]).map((v) => v.toFixed(2) + UM),
    "Height above the lowest part of the field (1st to 99th percentile, so a few extreme pixels are clipped). Dark purple is low, yellow is high. Slopes facing away from the upper left are shaded darker so the shape shows.");
}

export function wdLegend(ranges) {
  const lv = ranges && ranges.wd_levels;
  if (!lv || !lv.length) return `<div class="legend"><p class="hint">No working distance legend for this run.</p></div>`;
  // One colour per recorded frame, shortest working distance (highest points) first. A frame that no pixel picked is marked unused.
  const pct = (s) => (s > 0 && s < 0.001 ? "<0.1%" : (s * 100).toFixed(1) + "%");
  const items = lv.map((l, i) => `<li class="${l.share === 0 ? "unused" : ""}"><span class="swatch" style="background:${l.color}"></span>
    <span class="sw-text"><b>${i + 1}</b> ${(l.mm * 1000).toFixed(1)}${UM}<br><small>${l.share == null ? "" : l.share === 0 ? "unused" : pct(l.share) + " of pixels"}</small></span></li>`).join("");
  const used = lv.filter((l) => l.share > 0).length;
  // Closed to start so the first look at the results is not cluttered; the summary line still says how many frames.
  return `<div class="legend"><details class="wd-legend"><summary><b>${lv.length}</b> frames recorded, <b>${used}</b> used by at least one pixel. Show the working distance of each frame</summary><ul class="swatches">${items}</ul>
    <p class="hint">Each colour is one frame: the working distance it was recorded at, as the instrument reports it. Listed from the shortest distance (highest points, red) to the longest (lowest points, blue). A frame no pixel picked has nothing in focus at its height: the stack reached above or below the surface there.</p></details></div>`;
}

export function errorLegend(lim) {
  if (lim == null) return legend(RDBU_R, ["too low", "", "right", "", "too high"], "Blue: the height map is lower than the truth. Red: higher. White: correct.");
  return legend(RDBU_R, ticks(-lim, lim).map((v) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(2) + (v === 0 ? "" : UM)),
    "Estimated height minus true height, an overall offset removed. Blue: our map is too low. Red: too high. White: correct. The ends are the 99th percentile of the error.");
}

/** Panels for the image, the height map and the WD map. Pass extra boxes (error map, score) as `extra` html. */
export function mapPanels({ imageUrl, heightUrl, wdUrl, ranges, extra = "" }) {
  return `
    <p class="pixel-readout" id="pixel-readout">Hover over an image to read a pixel. Click an image to zoom in, click again to zoom out.</p>
    <div class="panels">
      <div class="col">
        <div class="box"><h2>${icons.image} Merged image</h2><img class="pixmap" src="${imageUrl}" alt="all-in-focus image"></div>
        <div class="box"><h2>${icons.height} Height map</h2><img class="pixmap" src="${heightUrl}" alt="height map">${heightLegend(ranges)}</div>
      </div>
      <div class="col">
        <div class="box"><h2>${icons.height} Working distance map</h2><img class="pixmap" src="${wdUrl}" alt="working distance map">${wdLegend(ranges)}</div>
        ${extra}
      </div>
    </div>`;
}

const ZOOM = 3;                               // magnification after a click

// A "nice" scale bar length (1, 2 or 5 times a power of ten) near `nm`, and its label.
function niceLength(nm) {
  const p = 10 ** Math.floor(Math.log10(nm));
  const f = nm / p;
  return (f >= 5 ? 5 : f >= 2 ? 2 : 1) * p;
}
const lengthLabel = (nm) => (nm >= 1000 ? nm / 1000 + UM : nm + " nm");

/** Pixel size (nm) of a run's images from its meta.json, or null when the file is missing or has no pixel size.
 *  The size is per pixel of the recorded frames; imageWidth is their width, so a resized result still scales right. */
export async function loadJson(url) {
  try {
    const r = await fetch(url);
    return r.ok ? await r.json() : null;
  } catch {
    return null;
  }
}

/** { pixelNm, imageWidth } from a parsed meta.json, or null when it has no pixel size. */
export function pixelSizeOf(meta) {
  return meta && meta.pixel_nm > 0 ? { pixelNm: meta.pixel_nm, imageWidth: meta.image_size && meta.image_size[0] } : null;
}

export async function loadPixelSize(metaUrl) {
  return pixelSizeOf(await loadJson(metaUrl));
}

/** Show the height and working distance under the mouse. pixelUrl(x, y) gives the JSON endpoint of the run or job.
 *  opts.scale = { pixelNm, imageWidth } adds a scale bar to the merged image (it follows the zoom). */
export function attachPixelReadout(root, pixelUrl, opts = {}) {
  const out = root.querySelector("#pixel-readout");
  if (!out) return;
  const hint = out.textContent;
  let pending, timer, request;
  function updateReadout() {
    timer = null;
    const { x, y } = pending;
    pending = null;
    request?.abort();
    request = new AbortController();
    const { signal } = request;
    fetch(pixelUrl(x, y), { signal }).then((r) => (r.ok ? r.json() : null)).then((v) => {
      if (!v || signal.aborted) return;
      const h = v.height_um == null ? "no value" : v.height_um.toFixed(3) + UM;
      const w = v.focus_wd_mm == null ? "no value" : (v.focus_wd_mm * 1000).toFixed(2) + UM;
      out.textContent = `pixel x ${v.x}, y ${v.y}:  height ${h}   |   working distance ${w}`;
      tip.innerHTML = `<b>x ${v.x}, y ${v.y}</b><br>working distance ${w}<br>height ${h}`;
      tip.hidden = false;
      placeTip();
    }).catch(() => {});
  }

  // A small label next to the cursor with the pixel's values, so nobody has to look up at the line above.
  let tip = document.querySelector(".pixel-tip");   // one label for the whole page, reused by every result screen
  if (!tip) {
    tip = document.createElement("div");
    tip.className = "pixel-tip";
    document.body.append(tip);
  }
  tip.hidden = true;
  let cursor = { x: 0, y: 0 };
  function placeTip() {
    const r = tip.getBoundingClientRect();
    const left = cursor.x + 16 + r.width > innerWidth ? cursor.x - 16 - r.width : cursor.x + 16;
    const top = cursor.y + 16 + r.height > innerHeight ? cursor.y - 16 - r.height : cursor.y + 16;
    tip.style.left = Math.max(0, left) + "px";
    tip.style.top = Math.max(0, top) + "px";
  }

  root.querySelectorAll("img.pixmap").forEach((img) => {
    const frame = document.createElement("div");
    frame.className = "map-zoom";
    img.replaceWith(frame);
    frame.append(img);
    let zoomed = false;                       // click toggles the zoom; moving the mouse then pans the zoomed view

    let bar = null;                           // a scale bar on every image, inside the picture itself
    if (opts.scale) {
      bar = document.createElement("div");
      bar.className = "scalebar";
      bar.innerHTML = '<span class="sb-label"></span><span class="sb-line"></span>';
      frame.append(bar);
    }
    function updateBar() {
      if (!bar || !img.naturalWidth) return;
      const b = frame.getBoundingClientRect();
      const fit = Math.min(b.width / img.naturalWidth, b.height / img.naturalHeight);   // object-fit: contain
      const cssPerPixel = fit * (zoomed ? ZOOM : 1);
      // keep the bar inside the picture, not in the empty margin when the picture does not fill the frame
      bar.style.left = (b.width - img.naturalWidth * fit) / 2 + 8 + "px";
      bar.style.bottom = (b.height - img.naturalHeight * fit) / 2 + 8 + "px";
      const { pixelNm, imageWidth } = opts.scale;
      const nmPerCss = (pixelNm * (imageWidth ? imageWidth / img.naturalWidth : 1)) / cssPerPixel;
      const nm = niceLength(nmPerCss * 90);   // aim for a bar about 90 screen pixels long
      bar.querySelector(".sb-line").style.width = nm / nmPerCss + "px";
      bar.querySelector(".sb-label").textContent = lengthLabel(nm);
    }
    if (bar) {
      img.addEventListener("load", updateBar);
      new ResizeObserver(updateBar).observe(frame);
      updateBar();
    }

    function reset() {
      zoomed = false;
      frame.classList.remove("zoomed");
      img.style.transform = "";
      updateBar();
      clearTimeout(timer);
      timer = pending = null;
      request?.abort();
      out.textContent = hint;
      tip.hidden = true;
    }
    function inspect(ev) {
      if (!img.naturalWidth) return;
      cursor = { x: ev.clientX, y: ev.clientY };
      if (!tip.hidden) placeTip();
      // Measure the unscaled viewport and account for object-fit: contain.
      const b = frame.getBoundingClientRect();
      const scale = Math.min(b.width / img.naturalWidth, b.height / img.naturalHeight);
      const px = ev.clientX - b.left, py = ev.clientY - b.top;
      const x = Math.floor((px - b.width / 2) / scale + img.naturalWidth / 2);
      const y = Math.floor((py - b.height / 2) / scale + img.naturalHeight / 2);
      if (x < 0 || y < 0 || x >= img.naturalWidth || y >= img.naturalHeight) {
        reset();
        return;
      }
      if (zoomed) {
        img.style.transformOrigin = `${px}px ${py}px`;
        img.style.transform = `scale(${ZOOM})`;
      }
      pending = { x, y };
      if (!timer) timer = setTimeout(updateReadout, 60);
    }
    frame.addEventListener("mouseleave", reset);
    frame.addEventListener("mousemove", inspect);
    frame.addEventListener("click", (ev) => {
      zoomed = !zoomed;
      frame.classList.toggle("zoomed", zoomed);
      if (zoomed) inspect(ev);
      else img.style.transform = "";
      updateBar();
    });
  });
}
