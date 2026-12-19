// Result screen for one bench run (docs/decisions/0003, "Result mode"). State comes from the server
// (GET /api/runs/{id}) and the URL, so any tab can show the same run. Returns a dispose function.
import { getRun, runFileUrl, cancelRun } from "./bench-api.js";
import { showViewer } from "./viewer.js";
import { icons } from "./icons.js";
import { labelOf } from "./units.js";
import { when } from "./time.js";
import { mapPanels, attachPixelReadout, errorLegend, loadJson, pixelSizeOf } from "./maps.js";
import { stackFrames, showFrames } from "./frames.js";
import { qualityReport, setReport } from "./summary.js";

const POLL_MS = 1000;
const SCORE_KEYS = ["score", "in_focus_fraction", "height_rms_nm", "f_score", "precision", "recall", "tau_nm",
  "chamfer_nm", "time_s", "aperture_um"];

function fmt(v) {
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(4);
  if (Array.isArray(v)) return v.map(fmt).join(", ");
  return String(v);
}

// One table for the whole run, in three groups: how it was run (setup), the solver's parameters, and the score.
// Units go in square brackets: "height rms [nm]".
function summaryTable(run) {
  const setup = [
    ["task", run.task], ["solver", run.solver], ["seed", run.seed],
    ["microscope", run.microscope ? run.microscope.label : run.backend], ["sample", run.sample],
    ["started", run.created ? when(run.created) : null],
    ["instrument time [s]", run.instrument_time_s != null ? run.instrument_time_s.toFixed(1) : null],
    ["wall time [s]", run.wall_time_s != null ? run.wall_time_s.toFixed(1) : null],
  ].filter(([, v]) => v !== null && v !== undefined && v !== "");
  const params = Object.entries(run.params || {}).map(([k, v]) => [labelOf(k), fmt(v)]);
  const score = run.score ? SCORE_KEYS.filter((k) => run.score[k] !== undefined)
    .map((k) => [labelOf(k), `<b>${fmt(run.score[k])}</b>`]) : [];
  return qualityReport([
    [{ title: "Setup", rows: setup }],
    [{ title: "Solver parameters", rows: params }, { title: "Score", rows: score, empty: "no score yet" }],
  ]);
}

export function showBenchResults(app, runId) {
  app.innerHTML = `
    <div class="box">
      <div class="row">
        <span class="grow">Run <code>${runId}</code> <span class="status" id="status">checking...</span></span>
        <button id="cancel" class="btn" hidden>${icons.trash} Cancel</button>
        <button id="new" class="btn">${icons.plus} New run</button>
      </div>
      <div id="progress" class="hint" role="status" hidden></div>
      <div class="run-summary"><div id="info"></div></div>
      <p id="error" class="error"></p>
    </div>
    <div id="result"></div>`;

  const $ = (id) => document.getElementById(id);
  let stopped = false;
  let timer = null;
  let disposeResult = null;
  let shown = false;

  $("new").onclick = () => { location.hash = "#/run"; };
  $("cancel").onclick = async () => {
    $("cancel").disabled = true;
    try { await cancelRun(runId); } catch (e) { $("error").textContent = e.message; }
  };

  // While the run is queued or running: what it is doing, frames so far, elapsed and instrument time.
  function showProgress(run) {
    const live = run.status === "queued" || run.status === "running";
    $("cancel").hidden = !live;
    $("progress").hidden = !live;
    if (!live) return;
    const p = run.progress || {};
    const since = run.started || run.created;
    const elapsed = since ? Math.max(0, (Date.now() - new Date(since).getTime()) / 1000) : null;
    const mmss = (s) => Math.floor(s / 60) + ":" + String(Math.floor(s % 60)).padStart(2, "0");
    const frames = p.n_frames != null ? `frame ${p.n_frames}${p.planned_frames ? " of " + p.planned_frames : ""}` : null;
    $("progress").textContent = run.cancel_requested
      ? "Cancel requested. The run stops at its next instrument call (a frame that is being recorded finishes first)."
      : [run.status === "queued" ? "Waiting for the microscope" : (p.step || "running"), frames,
         elapsed != null ? "elapsed " + mmss(elapsed) : null,
         p.t_clock_s != null ? "instrument time " + p.t_clock_s.toFixed(1) + " s" : null].filter(Boolean).join("  ·  ");
    if (run.cancel_requested) $("cancel").disabled = true;
  }

  async function poll() {
    if (stopped) return;
    let run;
    try {
      run = await getRun(runId);
    } catch (e) {
      $("status").textContent = "error";
      $("error").textContent = e.message;
      return;
    }
    if (stopped) return;
    $("status").textContent = run.status;
    $("status").className = "status " + run.status;
    setReport($("info"), summaryTable(run));
    showProgress(run);

    if (run.status === "cancelled") {
      $("error").textContent = run.error || "The run was cancelled.";
      return;
    }
    if (run.status === "failed") {
      $("error").textContent = run.error || "The run failed without a message.";
      render(run);
      return;
    }
    if (run.status === "done") {
      if (!shown) { shown = true; disposeResult = render(run); }
      return;
    }
    timer = setTimeout(poll, POLL_MS);
  }

  function render(run) {
    const box = $("result");
    const files = (run.files || []).map((f) => f.replace(/\\/g, "/"));   // a Windows server lists paths with backslashes
    setReport($("info"), summaryTable(run));                  // the score arrives with the finished run
    if (run.status !== "done") return null;
    if (run.task.startsWith("S2")) {
      const hasErr = files.includes("diagnostics/height_error.png");
      const lim = run.diagnostics && run.diagnostics.height_error_p99_um;
      const extra = hasErr ? `<div class="box"><h2>${icons.alert} Height error (practice seeds)</h2><img class="pixmap" src="${runFileUrl(runId, "diagnostics/height_error.png")}" alt="height error">${errorLegend(lim)}</div>` : "";
      box.innerHTML = mapPanels({
        imageUrl: runFileUrl(runId, "result/image.png"),
        heightUrl: runFileUrl(runId, "result/height_preview.png") + "?colours=2",   // bump when the server's colours change
        wdUrl: `/api/runs/${encodeURIComponent(runId)}/wd_preview.png?colours=2`,
        ranges: run.color_ranges, extra,
      });
      // meta.json gives the pixel size (scale bar) and the recorded frames (focus stack viewer at the end)
      const pixelUrl = (x, y) => `/api/runs/${encodeURIComponent(runId)}/pixel?x=${x}&y=${y}`;
      const metaOf = files.includes("meta.json") ? loadJson(runFileUrl(runId, "meta.json")) : Promise.resolve(null);
      let stopFrames = null;
      metaOf.then((meta) => {
        if (stopped) return;
        attachPixelReadout(box, pixelUrl, { scale: pixelSizeOf(meta) });
        const frames = stackFrames(meta, run.color_ranges && run.color_ranges.wd_levels).filter((f) => files.includes(f.file));
        const thumbOf = (file) => {
          const t = file.replace(/^frames\/(.*)\.png$/, "thumbs/$1.jpg");
          return files.includes(t) ? runFileUrl(runId, t) : null;
        };
        stopFrames = showFrames(box, frames, (file) => runFileUrl(runId, file), thumbOf);
      });
      return () => { if (stopFrames) stopFrames(); };
    }
    box.innerHTML = `<div id="viewer-box"></div>`;
    return showViewer($("viewer-box"), (name) => runFileUrl(runId, name), files);
  }

  poll();
  return () => {
    stopped = true;
    clearTimeout(timer);
    if (disposeResult) disposeResult();
  };
}
