// Preview of the images inside a zip the user chose, before anything is uploaded.
// The zip is read in the browser: only its table of contents and the thumbnails that scroll into view are read,
// so a zip of many large frames does not have to be loaded whole. No dependency: plain zip parsing plus the
// browser's own DecompressionStream for deflate.
const MIME = { png: "image/png", jpg: "image/jpeg", jpeg: "image/jpeg", webp: "image/webp", gif: "image/gif", bmp: "image/bmp" };
const extOf = (name) => (name.match(/\.([A-Za-z0-9]+)$/) || [])[1]?.toLowerCase() || "";

/** Reads the zip's table of contents. Returns {images, other, hasMeta}; images are {name, method, size, offset, csize}. */
export async function listZip(file) {
  const tailLen = Math.min(file.size, 65557);
  const tail = new DataView(await file.slice(file.size - tailLen).arrayBuffer());
  let eocd = -1;
  for (let i = tailLen - 22; i >= 0; i--) {
    if (tail.getUint32(i, true) === 0x06054b50) { eocd = i; break; }
  }
  if (eocd < 0) throw new Error("This does not look like a zip file.");
  const total = tail.getUint16(eocd + 10, true);
  const cdSize = tail.getUint32(eocd + 12, true);
  const cdOffset = tail.getUint32(eocd + 16, true);
  if (total === 0xffff || cdSize === 0xffffffff || cdOffset === 0xffffffff) {
    throw new Error("This zip is too large to preview here (zip64). You can still upload it.");
  }
  const cd = new DataView(await file.slice(cdOffset, cdOffset + cdSize).arrayBuffer());
  const dec = new TextDecoder("utf-8");
  const images = [];
  let other = 0;
  let hasMeta = false;
  let p = 0;
  while (p + 46 <= cd.byteLength && cd.getUint32(p, true) === 0x02014b50) {
    const method = cd.getUint16(p + 10, true);
    const csize = cd.getUint32(p + 20, true);
    const size = cd.getUint32(p + 24, true);
    const nameLen = cd.getUint16(p + 28, true);
    const extraLen = cd.getUint16(p + 30, true);
    const commentLen = cd.getUint16(p + 32, true);
    const offset = cd.getUint32(p + 42, true);
    const name = dec.decode(new Uint8Array(cd.buffer, cd.byteOffset + p + 46, nameLen));
    p += 46 + nameLen + extraLen + commentLen;
    if (name.endsWith("/") || name.startsWith("__MACOSX/")) continue;
    if (name.toLowerCase().endsWith(".json")) hasMeta = true;
    if (MIME[extOf(name)]) images.push({ name, method, size, csize, offset });
    else other += 1;
  }
  images.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  return { images, other, hasMeta };
}

/** Returns a Blob of one image in the zip. */
export async function imageBlob(file, entry) {
  const head = new DataView(await file.slice(entry.offset, entry.offset + 30).arrayBuffer());
  if (head.getUint32(0, true) !== 0x04034b50) throw new Error("damaged zip entry");
  const start = entry.offset + 30 + head.getUint16(26, true) + head.getUint16(28, true);
  const raw = file.slice(start, start + entry.csize, MIME[extOf(entry.name)]);
  if (entry.method === 0) return raw;
  if (entry.method !== 8) throw new Error("unsupported compression");
  const out = await new Response(raw.stream().pipeThrough(new DecompressionStream("deflate-raw"))).blob();
  return new Blob([out], { type: MIME[extOf(entry.name)] });
}

/**
 * Renders the preview into `box` for `file`. Returns a function that frees the picture URLs (call it when the
 * file changes or the screen is left).
 */
export function showZipPreview(box, file) {
  let alive = true;
  const urls = new Map(); // index -> object URL
  box.innerHTML = `<p class="hint">Reading the zip...</p>`;

  const urlOf = async (entries, i) => {
    if (!urls.has(i)) urls.set(i, URL.createObjectURL(await imageBlob(file, entries[i])));
    return urls.get(i);
  };

  listZip(file).then(({ images, other, hasMeta }) => {
    if (!alive) return;
    if (!images.length) {
      box.innerHTML = `<p class="hint">No PNG or JPG images found in this zip${other ? ` (${other} other file${other === 1 ? "" : "s"})` : ""}. TIFF frames cannot be shown by the browser, but they can still be uploaded.</p>`;
      return;
    }
    const mb = images.reduce((s, e) => s + e.size, 0) / 1048576;
    box.innerHTML = `
      <div class="zip-head">
        <strong>Preview</strong>
        <span class="hint">${images.length} image${images.length === 1 ? "" : "s"}, ${mb.toFixed(1)} MB unpacked${hasMeta ? ", has a metadata file" : ", no metadata file found"}</span>
      </div>
      <div class="zip-grid"></div>
      <p class="hint">Click an image to enlarge it. Left and right arrow keys step through them.</p>`;
    const grid = box.querySelector(".zip-grid");

    const io = new IntersectionObserver((hits) => {
      for (const h of hits) {
        if (!h.isIntersecting) continue;
        io.unobserve(h.target);
        const i = Number(h.target.dataset.i);
        urlOf(images, i).then((u) => { if (alive) h.target.querySelector("img").src = u; })
          .catch(() => { h.target.querySelector("figcaption").textContent += " (cannot be shown)"; });
      }
    }, { rootMargin: "200px" });

    images.forEach((e, i) => {
      const fig = document.createElement("figure");
      fig.className = "zip-thumb";
      fig.dataset.i = i;
      fig.tabIndex = 0;
      fig.innerHTML = `<img alt="${e.name.replace(/"/g, "&quot;")}" /><figcaption></figcaption>`;
      fig.querySelector("figcaption").textContent = e.name.split("/").pop();
      fig.onclick = () => openLightbox(i);
      fig.onkeydown = (ev) => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); openLightbox(i); } };
      grid.appendChild(fig);
      io.observe(fig);
    });

    let box2 = null;
    function openLightbox(start) {
      let i = start;
      box2 = document.createElement("div");
      box2.className = "lightbox";
      box2.setAttribute("role", "dialog");
      box2.setAttribute("aria-label", "Image preview");
      box2.innerHTML = `
        <button type="button" class="lb-close" aria-label="Close">&times;</button>
        <button type="button" class="lb-nav lb-prev" aria-label="Previous image">&#8249;</button>
        <img alt="" />
        <button type="button" class="lb-nav lb-next" aria-label="Next image">&#8250;</button>
        <div class="lb-caption"></div>`;
      document.body.appendChild(box2);
      const img = box2.querySelector("img");
      const cap = box2.querySelector(".lb-caption");
      async function show() {
        cap.textContent = `${i + 1} of ${images.length}: ${images[i].name}`;
        try { img.src = await urlOf(images, i); } catch (e) { cap.textContent += " (cannot be shown)"; }
      }
      const step = (d) => { i = (i + d + images.length) % images.length; show(); };
      const close = () => { document.removeEventListener("keydown", onKey); box2.remove(); box2 = null; };
      function onKey(ev) {
        if (ev.key === "Escape") close();
        else if (ev.key === "ArrowLeft") step(-1);
        else if (ev.key === "ArrowRight") step(1);
      }
      document.addEventListener("keydown", onKey);
      box2.onclick = (ev) => { if (ev.target === box2) close(); };
      box2.querySelector(".lb-close").onclick = close;
      box2.querySelector(".lb-prev").onclick = () => step(-1);
      box2.querySelector(".lb-next").onclick = () => step(1);
      show();
      box2.close = close;
    }
    box._closeLightbox = () => box2 && box2.close();
  }).catch((e) => {
    if (alive) box.innerHTML = `<p class="error">${e.message}</p>`;
  });

  return () => {
    alive = false;
    if (box._closeLightbox) box._closeLightbox();
    for (const u of urls.values()) URL.revokeObjectURL(u);
    urls.clear();
    box.innerHTML = "";
  };
}
