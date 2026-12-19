// The bench API (docs/decisions/0003): solvers, starting and reading runs. Separate from api.js, which is the
// existing upload/example flow against /api/jobs.

async function request(path, options) {
  let res;
  try {
    res = await fetch(path, options);
  } catch {
    throw new Error("Cannot reach the server. Check your connection and that the server is running, then try again.");
  }
  if (!res.ok) {
    let message = res.status >= 502 && res.status <= 504 ? "The server is not answering (it may be restarting). Try again in a moment."
      : `The server answered with an error (${res.status}).`;
    try { message = (await res.json()).error || message; } catch { /* no JSON body */ }
    throw new Error(message);
  }
  return res.json();
}

// S2 and S3 tasks, for the task dropdown once a solver's family is known (solver.tasks holds "S2" or "S3").
export const TASKS_OF = { S2: ["S2-a", "S2-b", "S2-c", "S2-d"], S3: ["S3-a", "S3-b", "S3-c", "S3-d"] };

export const listSolvers = () => request("/api/solvers").then((r) => r.solvers);
export const listRuns = (q = {}) => {
  const qs = new URLSearchParams(Object.entries(q).filter(([, v]) => v)).toString();
  return request("/api/runs" + (qs ? "?" + qs : "")).then((r) => r.runs);
};
export const getRun = (id) => request(`/api/runs/${encodeURIComponent(id)}`);
export const startRun = (solver, task, seed, params) =>
  request("/api/runs/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ solver, task, seed, params }),
  });
export const runFileUrl = (runId, path) => `/api/runs/${encodeURIComponent(runId)}/files/${path}`;
export const listJobs = () => request("/api/jobs").then((r) => r.jobs);

// Connect to GeminiSEM (server/app/sem_api.py)
const post = (path, body) => request(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
export const semStatus = () => request("/api/sem/status");
export const semSamples = (stage) => request("/api/sem/samples?stage=" + stage).then((r) => r.samples);
export const semPresets = (stage) => request("/api/sem/presets?stage=" + stage).then((r) => r.presets);
export const semAlgorithms = (stage) => request("/api/sem/algorithms?stage=" + stage).then((r) => r.algorithms);
export const semAcquire = (task, seed, params, solver) => post("/api/sem/acquire", { task, seed, params, solver });
export const cancelRun = (id) => post(`/api/runs/${encodeURIComponent(id)}/cancel`);
