import { showRecent } from "./recent.js";
// Start screen: S2/S3 tabs, and a zip upload area.
import { pending } from "./state.js";
import { icons } from "./icons.js";
import { showZipPreview } from "./zippreview.js";

export function showStart(app) {
  app.innerHTML = `
    <div>
      <h2 class="page-title">Start a reconstruction</h2>
      <p class="page-sub">Choose the task, then upload a frame set.</p>
    </div>
    <div class="tabs">
      <button id="tab-s2">${icons.stack} Surface reconstruction height map (S2)</button>
      <button id="tab-s3">${icons.cube} 3D reconstruction (S3)</button>
    </div>
    <div class="grid-2 single">
      <div class="box">
        <h2>${icons.upload} Upload a frame set</h2>
        <div class="dropzone" id="drop">${icons.upload}Drop a .zip here or click to choose one</div>
        <input type="file" id="file" accept=".zip" hidden />
        <div class="file-chip empty" id="chip">
          ${icons.file}<span id="file-info" aria-live="polite">No file chosen.</span>
          <button type="button" id="remove-file" aria-label="Remove selected file" title="Remove selected file" hidden>${icons.trash}</button>
        </div>
        <div id="zip-preview" class="zip-preview"></div>
        <div class="row">
          <button id="next" class="btn primary" disabled>Next: settings ${icons.next}</button>
          <span class="grow"></span>
          <button id="connect-sem" class="btn" title="Record the frames on the GeminiSEM twin instead of uploading them">${icons.play} Connect to GeminiSEM</button>
        </div>
      </div>
    </div>
    <section class="box recent-results">
      <h2>${icons.stack} Recent results <a href="#/run">All bench runs ${icons.next}</a></h2>
      <div id="recent-results" aria-live="polite">Loading results…</div>
    </section>`;

  const $ = (id) => document.getElementById(id);
  showRecent($("recent-results"));
  const drop = $("drop");
  const input = $("file");

  // The picture preview of the chosen zip. Redrawn only when the file itself changes, not on a tab switch.
  let previewOf = null;
  let stopPreview = null;
  function renderPreview() {
    if (previewOf === pending.file) return;
    previewOf = pending.file;
    if (stopPreview) { stopPreview(); stopPreview = null; }
    if (pending.file) stopPreview = showZipPreview($("zip-preview"), pending.file);
  }

  function refresh() {
    $("tab-s2").classList.toggle("active", pending.kind === "s2");
    $("tab-s3").classList.toggle("active", pending.kind === "s3");
    $("file-info").textContent = pending.file
      ? `${pending.file.name} (${(pending.file.size / 1048576).toFixed(1)} MB)`
      : "No file chosen.";
    $("chip").classList.toggle("empty", !pending.file);
    $("remove-file").hidden = !pending.file;
    $("next").disabled = !pending.file;
    document.getElementById("step-2").classList.toggle("disabled", !pending.file);
    renderPreview();
  }

  $("remove-file").onclick = () => choose(null);
  function choose(file) {
    input.value = ""; // Keep the File in pending and allow choosing the same ZIP again.
    if (file && !file.name.toLowerCase().endsWith(".zip")) {
      pending.file = null;
      refresh();
      $("file-info").textContent = "That is not a .zip file.";
      return;
    }
    pending.file = file || null;
    refresh();
  }

  $("tab-s2").onclick = () => { pending.kind = "s2"; refresh(); };
  $("tab-s3").onclick = () => { pending.kind = "s3"; refresh(); };
  drop.onclick = () => input.click();
  input.onchange = () => choose(input.files[0]);
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => {
    e.preventDefault();
    drop.classList.remove("over");
    choose(e.dataTransfer.files[0]);
  };
  $("next").onclick = () => { location.hash = "#/settings"; };
  $("connect-sem").onclick = () => { location.hash = "#/sem/" + pending.kind; };

  refresh();
  return () => { if (stopPreview) stopPreview(); };   // frees the picture URLs when the screen is left
}
