import { rememberJob } from "./recent.js";
// Results screen. State comes only from the server (GET /api/jobs/{id}) and the URL, so any number of tabs can show
// the same job. Returns a dispose function that stops polling and frees the 3D viewer.
import { getJob, fileUrl } from "./api.js";
import { showViewer } from "./viewer.js";
import { icons } from "./icons.js";
import { mapPanels, attachPixelReadout } from "./maps.js";
import { qualityReport, setReport } from "./summary.js";
import { labelOf } from "./units.js";

const POLL_MS = 700;

export function showResults(app, jobId) {
  app.innerHTML = `
    <div id="mock" class="mock" hidden>${icons.alert} MOCK RESULT: synthetic data, not a real reconstruction</div>
    <div class="box">
      <div class="row">
        <span class="grow">Job <code>${jobId}</code> <span class="status" id="status">checking...</span></span>
        <button id="new" class="btn">${icons.plus} New job</button>
      </div>
      <div id="info"></div>
      <p id="error" class="error"></p>
    </div>
    <div id="result"></div>`;

  const $ = (id) => document.getElementById(id);
  let stopped = false;
  let timer = null;
  let disposeResult = null;
  let shown = false;

  $("new").onclick = () => { location.hash = "#/"; };

  async function poll() {
    if (stopped) return;
    let job;
    try {
      job = await getJob(jobId);
    } catch (e) {
      $("status").textContent = "error";
      $("error").textContent = e.message;
      return; // unknown job or server down: stop polling
    }
    if (stopped) return;
    $("status").textContent = job.status;
    $("status").className = "status " + job.status;
    $("mock").hidden = job.mock !== true;
    const secs = (v) => (typeof v === "number" ? v.toFixed(1) : null);
    const t = job.timings || {};
    const setup = [
      ["task", job.kind ? job.kind.toUpperCase() : null], ["detector", job.detector],
      ["result", job.mock === true ? "mock (synthetic)" : job.status === "done" ? "real reconstruction" : null],
      ["reconstruction time [s]", secs(t.reconstruct_s)], ["total time [s]", secs(t.total_s)],
    ].filter(([, v]) => v !== null && v !== undefined && v !== "");
    const params = Object.entries(job.params || {}).map(([k, v]) => [labelOf(k), Array.isArray(v) ? v.join(", ") : String(v)]);
    setReport($("info"), qualityReport([
      [{ title: "Setup", rows: setup }],
      [{ title: "Solver parameters", rows: params }, { title: "Score", rows: [], empty: "no score for an uploaded frame set" }],
    ]));

    if (job.status === "failed") {
      $("error").textContent = job.error || "The job failed without a message.";
      return;
    }
    if (job.status === "done") {
      rememberJob(jobId);
      if (!shown) {
        shown = true;
        disposeResult = render(job);
      }
      return;
    }
    timer = setTimeout(poll, POLL_MS);
  }

  function render(job) {
    const box = $("result");
    if (job.kind === "s2") {
      box.innerHTML = mapPanels({
        imageUrl: fileUrl(jobId, "all_in_focus.png"),
        heightUrl: fileUrl(jobId, "height_preview.png") + "?colours=2",   // bump when the server's colours change
        wdUrl: `/api/jobs/${jobId}/wd_preview.png?colours=2`,
        ranges: job.color_ranges,
      });
      const downloads = document.createElement("div");
      downloads.className = "row map-downloads";
      for (const [file, title] of [["all_in_focus.png", "Merged PNG"], ["height_um.npy", "Height (µm)"], ["focus_wd_mm.npy", "WD (mm)"]]) {
        if (!job.files.includes(file)) continue;
        const a = document.createElement("a");
        a.href = fileUrl(jobId, file);
        a.download = file;
        a.className = "btn";
        a.textContent = "↓ " + title;
        downloads.append(a);
      }
      box.append(downloads);
      attachPixelReadout(box, (x, y) => `/api/jobs/${jobId}/pixel?x=${x}&y=${y}`);
      return null;
    }
    return showViewer(box, (name) => fileUrl(jobId, name), job.files || []);
  }

  poll();
  return () => {
    stopped = true;
    clearTimeout(timer);
    if (disposeResult) disposeResult();
  };
}
