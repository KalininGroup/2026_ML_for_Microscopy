import { inspectFrameSet } from "./api.js";
import { unzipSync } from "three/examples/jsm/libs/fflate.module.js";

export async function inspectStack(file, kind, signal, progress) {
  if (file.size > 500 * 1024 ** 2) throw Error("This ZIP is " + (file.size / 1024 ** 2).toFixed(0) + " MB. The limit is 500 MB: leave out files the reconstruction does not need, or use fewer frames.");
  if (!file.size) throw Error("This file is empty. Choose the ZIP again.");
  let bytes;
  try { bytes = new Uint8Array(await file.arrayBuffer()); }
  catch { throw Error("The browser could not read this file. It may have been moved or deleted: choose it again."); }
  signal.throwIfAborted();
  let files;
  try {
    let size = 0;
    files = unzipSync(bytes, { filter(entry) {
      if (!/\.(png|jpe?g|json)$/i.test(entry.name)) return false;
      size += entry.originalSize;
      if (size > 1024 ** 3) throw Error();
      return true;
    } });
  } catch { throw Error("Cannot open this ZIP. It may be damaged, password-protected, or unpack to more than 1 GB of images. Create it again and retry."); }
  // The server finds the metadata file by its content (any name, any folder) and checks the set. It gets the
  // entry names and the JSON texts only, so the answer comes before the upload. Same code as the upload itself.
  const names = Object.keys(files);
  if (!names.length) throw Error("This ZIP has no images and no metadata file. Zip the folder that holds the frames and their JSON file.");
  const json = {};
  for (const n of names)
    if (/\.json$/i.test(n) && files[n].length <= 5 * 1024 ** 2 && !/(^|\/)(__MACOSX\/|\.)/.test(n))
      json[n] = new TextDecoder().decode(files[n]).replace(/^\uFEFF/, "");
  const { meta: m } = await inspectFrameSet(kind, names, json);
  signal.throwIfAborted();
  const s2 = kind === "s2";
  const wds = m.frames.map(f => f.wd_mm);
  const urls = [];
  const cleanup = () => urls.forEach(url => URL.revokeObjectURL(url));
  signal.addEventListener("abort", cleanup, { once: true });
  try {
    let size = m.image_size;
    for (const [i, f] of m.frames.entries()) {
      signal.throwIfAborted();
      const data = files[f.file];
      if (!data) throw Error("Frame " + (i + 1) + " (" + f.file + ") could not be read from the ZIP.");
      const url = URL.createObjectURL(new Blob([data], { type: /\.png$/i.test(f.file) ? "image/png" : "image/jpeg" }));
      urls.push(url);
      const img = new Image();
      img.src = url;
      try { await img.decode(); } catch { throw Error("Frame " + (i + 1) + " (" + f.file + ") is not a readable image. The file may be damaged."); }
      size ??= [img.naturalWidth, img.naturalHeight];
      if (size[0] !== img.naturalWidth || size[1] !== img.naturalHeight)
        throw Error("Frame " + (i + 1) + " (" + f.file + ") is " + img.naturalWidth + " × " + img.naturalHeight + " px, but the set is " + size.join(" × ") + " px. All frames must have the same size.");
      progress(i + 1, m.frames.length);
    }
    return { meta: m, size, wds, urls };
  } catch (e) { cleanup(); throw e; }
}
