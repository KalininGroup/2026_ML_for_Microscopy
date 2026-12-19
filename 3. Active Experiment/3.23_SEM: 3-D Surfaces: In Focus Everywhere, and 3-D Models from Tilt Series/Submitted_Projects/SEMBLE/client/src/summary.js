// The "Quality report" drop-down shared by the bench run screen and the job (upload) screen.
// The whole report starts closed; inside it Setup, Solver parameters and Score can each be hidden too.
// `columns` is a list of columns, each a list of { title, rows: [[label, valueHtml]], empty } groups.

function group({ title, rows, empty }) {
  if (!rows.length && !empty) return "";
  const body = rows.length
    ? rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("")
    : `<tr><td colspan="2" class="hint">${empty}</td></tr>`;
  return `<details class="summary-group" open><summary>${title}</summary><table class="runs-table compact summary">${body}</table></details>`;
}

// Put a new report in `el` but keep what the user opened or closed (the run screen redraws while it polls).
export function setReport(el, html) {
  const was = [...el.querySelectorAll("details")].map((d) => d.open);
  el.innerHTML = html;
  if (was.length) el.querySelectorAll("details").forEach((d, i) => { if (i < was.length) d.open = was[i]; });
}

export function qualityReport(columns) {
  return `<details class="quality-report"><summary>Quality report</summary>
    <div class="summary-groups">${columns.map((c) => `<div>${c.map(group).join("")}</div>`).join("")}</div>
  </details>`;
}
