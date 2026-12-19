import { listRuns } from "./bench-api.js";
import { getJob } from "./api.js";
import { when } from "./time.js";
import { icons } from "./icons.js";

const key = "sem.completedJobs";
function history() {
  try {
    const rows = JSON.parse(localStorage.getItem(key));
    return Array.isArray(rows) ? rows.filter(r => /^[a-z0-9]+$/i.test(r?.id)) : [];
  } catch { return []; }
}

export function rememberJob(id) {
  const rows = history();
  if (rows.some(r => r.id === id)) return;
  rows.unshift({ id, created: new Date().toISOString() });
  try { localStorage.setItem(key, JSON.stringify(rows.slice(0, 12))); } catch { /* Private browsing */ }
}

export async function showRecent(box) {
  const [bench, ...jobs] = await Promise.allSettled([
    listRuns(), ...history().map(async row => {
      const job = await getJob(row.id);
      if (job.status !== "done") return null;
      return { href: "#/job/" + row.id, created: row.created,
        title: job.kind.toUpperCase() + (job.mock ? " · Synthetic example" : " · Uploaded reconstruction"),
        detail: "Job " + row.id.slice(0, 8) };
    }),
  ]);
  const rows = jobs.filter(j => j.status === "fulfilled" && j.value).map(j => j.value);
  if (bench.status === "fulfilled") {
    for (const r of bench.value.filter(r => r.status === "done")) {
      const step = r.params?.dataset?.match(/_step([\d.]+)um$/);
      rows.push({ created: r.created, href: "#/run/" + encodeURIComponent(r.run_id),
        title: r.task + " · " + (step ? step[1] + " µm step" : r.solver),
        detail: [r.params?.frames && r.params.frames + " frames", r.params?.detector, "Seed " + r.seed].filter(Boolean).join(" · ") });
    }
  }
  rows.sort((a,b) => Date.parse(b.created) - Date.parse(a.created));
  box.replaceChildren();
  for (const row of rows.slice(0, 6)) {
    const link = document.createElement("a");
    link.className = "recent-link";
    link.href = row.href;
    link.innerHTML = `<div><strong></strong><div class="hint"></div></div><span>Open ${icons.next}</span>`;
    link.querySelector("strong").textContent = row.title;
    link.querySelector(".hint").textContent = row.detail + " · " + when(row.created);
    box.append(link);
  }
  if (!rows.length) box.textContent = bench.status === "rejected" ? "Could not load recent results." : "No completed results yet.";
}
