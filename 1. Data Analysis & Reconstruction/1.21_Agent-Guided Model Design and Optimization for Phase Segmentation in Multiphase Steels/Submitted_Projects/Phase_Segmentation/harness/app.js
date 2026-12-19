// Harness registry dashboard. Reads window.REG (registry/bundle.js, built by harness/build.py). No dependencies.
const R = window.REG;
const $ = (s, el = document) => el.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const f4 = x => x == null ? "–" : Number(x).toFixed(4);
const sign = x => x == null ? "–" : (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(4);
const usd = x => x == null ? "–" : "$" + Number(x).toFixed(3);
const role = r => `<span class="role ${esc(r)}">${esc(r)}</span>`;
const badge = (t, c = "") => `<span class="badge ${c}">${esc(t)}</span>`;
const ROLES = ["main", "researcher", "critic", "analyst"];
const VIDS = Object.keys(R.versions);
const card = (title, body, right = "") => `<div class="card"><h3><span>${title}</span><span>${right}</span></h3>${body}</div>`;
const change = c => Object.entries(c || {}).map(([k, v]) => `${k} ${v}`).join(", ") || "–";
const short = m => String(m || "").replace("claude-", "").replace("-5-5", " 5.5");

// B0 reference per platform: the mean martensite IoU of its seeds (what the keep rule uses for try 1)
const B0 = {};
for (const id of ["hub-B0", "colab-B0"]) {
  const v = R.runs[id].logbook.map(r => r.val?.iou_martensite).filter(x => x != null);
  B0[R.runs[id].meta.platform] = {mean: v.reduce((a, b) => a + b, 0) / v.length, seeds: v};
}
const ref = run => B0[R.runs[run].meta.platform].mean;

function head(eyebrow, title, lede, right = "") {
  return `<div class="head"><div><div class="eyebrow">${eyebrow}</div><h1>${title}</h1><p class="lede">${lede}</p></div><div class="actions">${right}</div></div>`;
}

function tryCells(id) {
  const r0 = ref(id);
  return `<div class="cells">${R.runs[id].meta.tries.map(t => `<div class="cell ${t.decision}" title="${esc(t.reason)}">
    <span>t${t.try} · ${esc(change(t.change))}</span><b>${f4(t.iou_martensite)}</b>${t.decision}${t.iou_martensite != null ? " · " + sign(t.iou_martensite - r0) : ""}</div>`).join("")}</div>`;
}

// ------------------------------------------------------------------ Agents (home)
function viewAgents() {
  const agents = R.agents.map(a => {
    const m = R.versions[a.version].config.components.models[a.track];
    const runs = a.runs.map(id => {
      const meta = R.runs[id].meta, best = Math.max(...meta.tries.map(t => t.iou_martensite ?? 0));
      const kept = meta.tries.filter(t => t.decision === "keep").length;
      return `<div class="stack" style="gap:6px"><div class="t" style="display:flex;justify-content:space-between;font:12px var(--mono)">
        <a href="#run/${id}" class="muted">${id} · ${esc(meta.gpu)}</a>
        <span>best ${f4(best)} <span class="${best - ref(id) >= .005 ? "" : "dim"}">(${sign(best - ref(id))} vs own B0)</span> · ${kept} kept · ${usd(meta.cost_usd)}</span></div>${tryCells(id)}</div>`;
    }).join("") || `<span class="dim">no runs</span>`;
    return `<div class="card agent"><div class="t"><b>${a.id}</b>${badge(a.version, a.version === "v1.2.1" ? "mart" : "")}</div>
      <div>${ROLES.map(r => `<span class="chip">${role(r)} ${short(m[r])}</span>`).join("")}</div>${runs}</div>`;
  }).join("");
  const vrows = VIDS.map(v => {
    const c = R.versions[v].config;
    return `<tr><td><a href="#version/${v}"><b class="mono">${v}</b></a></td><td class="mono">${c.commit}<div class="dim">${esc(c.branch)}</div></td>
      <td>${esc(c.title)}<div class="dim" style="font-size:12px;margin-top:4px">${esc(c.pinning)}</div></td><td class="mono dim">${esc(c.date.slice(0, 16))}<div>${esc(c.author)}</div></td></tr>`;
  }).join("");
  const nv = Object.entries(R.index_not_versions || {}).map(([k, v]) => `<li><b>${esc(k)}</b>: <span class="muted">${esc(v)}</span></li>`).join("");
  return `<div class="page">${head("Agent registry", "Every agent that ran on the real data",
    "An agent is a harness version plus a model per role. Only configurations that ran with a real API key on split_v2 and were scored are listed. Gains are against the B0 mean of the same platform: hub " + f4(B0.hub.mean) + ", Colab " + f4(B0.colab.mean) + ".",
    `<a class="btn" href="#compare">Compare versions</a><a class="btn pri" href="#session/hub-B3">Replay the hub run</a>`)}
    <div class="grid2">${agents}</div>
    <div class="grid2" style="margin-top:16px">${card("Harness versions", `<table><tr><th>Version</th><th>Commit</th><th>What</th><th>Date</th></tr>${vrows}</table>`)}
    ${card("Not versions", `<div class="body"><p class="note" style="margin-top:0">These states never ran on the real data with an API key, so they have no results to compare.</p><ul style="margin:8px 0 0 18px;padding:0;font-size:13px">${nv}</ul>
      <p class="note">v1.2.1 only changed logging and quote scoring, so <b>both versions behave the same</b>: Colab vs hub differences come from the platform, its B0 and run-to-run spread.</p></div>`)}</div></div>`;
}

// ------------------------------------------------------------------ Configuration of one version
const TABS = [["overview", "Overview"], ["models", "Models & roles"], ["tools", "Tools"], ["skills", "Skills"], ["prompts", "System prompts"], ["judge", "Judge & menu"], ["briefing", "Briefing"]];

function viewVersion(vid = "v1.2.1", tab = "overview", sub) {
  const V = R.versions[vid]; if (!V) return viewAgents();
  const C = V.config.components;
  const side = `<aside class="side"><h4>Versions</h4>${VIDS.map(v => `<a href="#version/${v}/${tab}" class="${v === vid ? "on" : ""}">${v}<small>${R.versions[v].config.commit}</small></a>`).join("")}
    <h4>Components</h4>${TABS.map(([k, n]) => `<a href="#version/${vid}/${k}" class="${k === tab ? "on" : ""}">${n}</a>`).join("")}
    <h4>Raw files</h4><a class="mono" style="font-size:11.5px">registry/versions/${vid}/</a></aside>`;
  let body = "";
  if (tab === "overview") {
    const o = C.orchestration;
    const steps = [["propose", "main", "plans the try, writes the hypothesis card"], ["research", "researcher", "via ask_researcher; ≤ " + o.literature_calls_per_try + " literature calls per try"],
      ["critic", "critic", "go | revise; sees the card, not the author"], ["train", "code", "480 s on the GPU"], ["verdict", "code", "keep rule + prediction verdict"], ["analyse", "analyst", "explains the numbers code computed"]];
    body = card("Agent loop · " + esc(o.loop), `<div class="flow">${steps.map(([s, r, d], i) => `${i ? '<div class="farrow">→</div>' : ""}<div class="fstep">${role(r)}<b>${s}</b><small>${d}</small></div>`).join("")}</div>
      <div class="body" style="border-top:1px solid var(--line)"><p class="note" style="margin:0">${esc(o.revise)}</p></div>`) +
      `<div class="grid2" style="margin-top:16px">${card("Budget", `<div class="body"><dl class="kv">
        <dt>tries per track</dt><dd>${o.tries}</dd><dt>card attempts per round</dt><dd>${o.proposal_attempts}</dd>
        <dt>ask_researcher per round</dt><dd>${o.researcher_calls_per_round}</dd><dt>literature calls per try</dt><dd>${o.literature_calls_per_try}</dd>
        <dt>model calls per role</dt><dd class="mono">${esc(JSON.stringify(o.model_call_limits))}</dd><dt>training</dt><dd>${C.fixed.budget_s} s, ${esc(C.fixed.lr_schedule)}</dd></dl></div>`)}
      ${card("Roles: who sees what", `<table><tr><th>Role</th><th>Skills</th><th>Tools</th><th>Sees</th></tr>${ROLES.map(r => `<tr><td>${role(r)}</td><td class="mono">${C.roles[r].skills.join(", ")}</td><td class="mono">${C.roles[r].tools.join(", ")}</td><td class="muted">${esc(C.roles[r].sees)}</td></tr>`).join("")}</table>`)}</div>`;
  } else if (tab === "models") {
    body = card("Model per role", `<table><tr><th>Role</th><th>B2</th><th>B3</th><th>Why (B3)</th><th>Effort</th></tr>${ROLES.map(r => `<tr><td>${role(r)}</td><td class="mono">${C.models.B2[r]}</td><td class="mono">${C.models.B3[r]}</td><td class="muted">${esc(C.models.B3_why[r])}</td><td class="mono">${C.models.effort[r]}</td></tr>`).join("")}</table>`) +
      `<div class="grid2" style="margin-top:16px">${card("B3 escalation ladder", `<div class="body"><p class="note" style="margin-top:0">After a failed call, B3 moves that role one step up, cheapest first.</p>${C.models.escalation_ladder.map(m => `<span class="chip">${m}</span>`).join("→ ")}</div>`)}
      ${card("Prices (USD per million tokens)", `<table><tr><th>Model</th><th>In</th><th>Out</th></tr>${Object.entries(C.models.prices_usd_per_mtok).map(([m, [i, o]]) => `<tr><td class="mono">${m}</td><td class="mono">${i}</td><td class="mono">${o}</td></tr>`).join("")}</table>`)}</div>`;
  } else if (tab === "tools") {
    const cats = [...new Set(C.tools.map(t => t.category))];
    body = `<div class="stack">${cats.map(c => card(esc(c), `<table><tr><th>Tool</th><th>Role</th><th>Limit</th><th>Description and arguments</th></tr>${C.tools.filter(t => t.category === c).map(t => `<tr><td class="mono"><b>${esc(t.name)}</b></td><td>${role(t.role === "nobody" ? "code" : t.role)}</td><td class="mono dim">${esc(t.limit ?? "–")}</td>
      <td>${esc(t.description)}${t.schema ? `<pre class="full" style="padding:8px 0 0;max-height:none;color:var(--muted)">${esc(typeof t.schema === "string" ? t.schema : JSON.stringify(t.schema, null, 1))}</pre>` : ""}</td></tr>`).join("")}</table>`, C.tools.filter(t => t.category === c).length)).join("")}</div>`;
  } else if (tab === "skills") {
    body = `<div class="stack">${Object.entries(V.skills).map(([k, t]) => card(`${esc(k)}.md`, `<pre class="full">${esc(t)}</pre>`, `${t.length} chars · loaded by ${C.skills[k].loaded_by.map(role).join(" ")}`)).join("")}</div>`;
  } else if (tab === "prompts") {
    const r = ROLES.includes(sub) ? sub : "main";
    body = `<div class="seg" style="margin-bottom:12px">${ROLES.map(x => `<a href="#version/${vid}/prompts/${x}" class="${x === r ? "on" : ""}">${x}</a>`).join("")}</div>` +
      card(`System prompt · ${r}`, `<pre class="full">${esc(V.system_prompts[r])}</pre>`, `${V.system_prompts[r].length} chars · ${esc(C.system_prompt.how)}`) +
      `<div style="margin-top:16px">${card(`User message template · ${r}`, `<pre class="full">${esc(C.user_prompts[r])}</pre>`)}</div>`;
  } else if (tab === "judge") {
    const j = C.judge;
    body = `<div class="grid2">${card("Judge (code, not an LLM)", `<div class="body"><dl class="kv"><dt>keep if IoU gain ≥</dt><dd>${j.keep_min_iou_gain}</dd><dt>fraction MAE worse ≤</dt><dd>${j.keep_max_frac_mae_worse_pp} pp</dd><dt>reference</dt><dd>${esc(j.reference)}</dd><dt>noise band</dt><dd>${esc(j.noise_band)}</dd></dl></div>`)}
      ${card("Fixed (nobody may change)", `<div class="body"><dl class="kv">${Object.entries(C.fixed).map(([k, v]) => `<dt>${k}</dt><dd class="mono">${esc(v)}</dd>`).join("")}</dl></div>`)}</div>
      <div style="margin-top:16px">${card("Settings menu (what the agent may change)", `<table><tr><th>Setting</th><th>Options</th><th>B0</th></tr>${Object.entries(C.search_space).map(([k, v]) => `<tr><td class="mono">${k}</td><td>${v.map(o => `<span class="chip">${esc(o)}</span>`).join("")}</td><td class="mono">${esc(C.b0_config[k])}</td></tr>`).join("")}</table>`)}</div>`;
  } else if (tab === "briefing") {
    body = card("docs/briefing/briefing.md (first part of every system prompt)", `<pre class="full">${esc(V.briefing)}</pre>`, `${V.briefing.length} chars`);
  }
  return `<div class="shell">${side}<div class="page" style="padding-top:0">${head("Configuration · " + vid, esc(V.config.title), `Commit <span class="mono">${V.config.commit}</span> on ${esc(V.config.branch)} by ${esc(V.config.author)}. Runs: ${R.agents.filter(a => a.version === vid).flatMap(a => a.runs).map(r => `<a href="#run/${r}" class="mono">${r}</a>`).join(", ")}.`)}
    <div class="tabs">${TABS.map(([k, n]) => `<a href="#version/${vid}/${k}" class="${k === tab ? "on" : ""}">${n}</a>`).join("")}</div>${body}</div></div>`;
}

// ------------------------------------------------------------------ Compare
function viewCompare() {
  const [a, b] = VIDS, A = R.versions[a], B = R.versions[b], ca = A.config.components, cb = B.config.components;
  const eq = (x, y) => JSON.stringify(x) === JSON.stringify(y);
  const rows = [["models", eq(ca.models, cb.models)], ["orchestration (loop, budget)", eq(ca.orchestration, cb.orchestration)], ["roles", eq(ca.roles, cb.roles)],
    ["tools", eq(ca.tools, cb.tools)], ["skills", eq(A.skills, B.skills)], ["system prompts", eq(A.system_prompts, B.system_prompts)], ["briefing", A.briefing === B.briefing],
    ["judge", eq(ca.judge, cb.judge)], ["settings menu", eq(ca.search_space, cb.search_space)], ["card schema (card.py)", true]];
  const ch = R.changes[b] || [];
  const patch = esc(R.patch).split("\n").map(l => `<span class="${l.startsWith("+") && !l.startsWith("+++") ? "add" : l.startsWith("-") && !l.startsWith("---") ? "del" : l.startsWith("@@") ? "hunk" : ""}">${l}</span>`).join("\n");
  return `<div class="page">${head("Compare", `${a} → ${b}`, "Component by component, computed from the registry. The card schema is compared by its source file, which did not change between the two commits.")}
  <div class="grid2">${card("Components", `<table><tr><th>Component</th><th>${a} → ${b}</th></tr>${rows.map(([n, s]) => `<tr><td>${n}</td><td class="${s ? "same" : "diff"}">${s ? "same" : "changed"}</td></tr>`).join("")}
    <tr><td>logging</td><td class="diff">changed</td></tr><tr><td>evidence (quote outcome scoring)</td><td class="diff">changed</td></tr></table>`)}
  ${card("What changed", `<table><tr><th>Category</th><th>Commit</th><th>What</th></tr>${ch.map(c => `<tr><td>${badge(c.category, "mart")}</td><td class="mono">${c.commit}</td><td>${esc(c.what)}<div class="dim" style="font-size:12px">${esc(c.file)} · changes agent behaviour: ${c.changes_behaviour ? "yes" : "no"}</div></td></tr>`).join("")}</table>`)}</div>
  <div style="margin-top:16px">${card(`git diff ${A.config.commit} ${B.config.commit} -- src/mh3 docs/briefing`, `<pre class="full diffpre">${patch}</pre>`)}</div></div>`;
}

// ------------------------------------------------------------------ Runs
function viewRuns() {
  const ids = Object.keys(R.runs).filter(id => R.runs[id].meta.track !== "B0");
  const rows = ids.map(id => {
    const m = R.runs[id].meta;
    return card(`${id} · ${m.track}@${m.version} · ${esc(m.gpu)}`, `<table><tr><th>Try</th><th>Change</th><th>IoU mart.</th><th>vs B0 mean</th><th>Decision</th><th>Prediction</th><th>Quotes</th><th>Critic</th><th>Rejected</th><th>LLM</th></tr>
      ${m.tries.map(t => `<tr><td class="mono">${t.try}</td><td class="mono">${esc(change(t.change))}</td><td class="mono">${f4(t.iou_martensite)}</td><td class="mono">${t.iou_martensite != null ? sign(t.iou_martensite - ref(id)) : "–"}</td>
      <td>${badge(t.decision, t.decision)}</td><td class="mono dim">${esc(t.verdict ?? "–")}</td><td class="mono">${t.quotes}</td><td class="mono">${t.critic.map(c => c ?? "none").join(" → ")}</td><td class="mono">${t.rejected_cards}</td><td class="mono">${usd(t.cost_usd)}</td></tr>`).join("")}</table>`,
      `<a href="#run/${id}">logbook</a>${m.has_trace ? ` · <a href="#session/${id}">session replay</a>` : ""} · ${usd(m.cost_usd)}`);
  }).join("");
  // the same configuration run more than once (any track, any platform): shows how big the spread is
  const groups = {};
  for (const [id, run] of Object.entries(R.runs)) for (const r of run.logbook) if (r.config && r.val) {
    const k = run.meta.platform + " " + JSON.stringify(r.config);
    (groups[k] = groups[k] || []).push({id, t: r.try, seed: r.seed, iou: r.val.iou_martensite, change: r.change});
  }
  const rep = Object.entries(groups).filter(([, g]) => g.length > 1).map(([k, g]) => {
    const v = g.map(x => x.iou), spread = Math.max(...v) - Math.min(...v);
    return `<tr><td class="mono">${esc(k.split(" ")[0])}</td><td class="mono" style="font-size:11.5px">${esc(Object.entries(JSON.parse(k.slice(k.indexOf(" ") + 1))).filter(([s, x]) => String(x) !== String(R.versions["v1.2.1"].config.components.b0_config[s])).map(([s, x]) => s + " " + x).join(", ") || "B0 config")}</td>
      <td class="mono">${g.map(x => `${x.id}${x.t ? " t" + x.t : ""}: ${f4(x.iou)}`).join("<br>")}</td><td class="mono ${spread > .004 ? "diff" : ""}">${spread.toFixed(4)}</td></tr>`;
  }).join("");
  return `<div class="page">${head("Runs", "Every scored try", `Hub B0 seeds ${B0.hub.seeds.map(f4).join(", ")} (mean ${f4(B0.hub.mean)}). Colab B0 seeds ${B0.colab.seeds.map(f4).join(", ")} (mean ${f4(B0.colab.mean)}). B0 seed noise band ±0.002.`)}
    <div class="stack">${rows}
    ${card("Same configuration, more than one run", `<div class="body" style="padding-bottom:0"><p class="note" style="margin:0">Identical config on the same platform. Agent tries all use seed 0; the B0 rows are seeds 0, 1, 2. A spread above 2 × the hub B0 band (0.004) means one try cannot tell a real gain from run-to-run noise.</p></div><table><tr><th>Platform</th><th>Config (vs B0)</th><th>Runs</th><th>Spread</th></tr>${rep}</table>`)}
    <div class="grid2">${card("Dry-val table · hub", `<pre class="full">${esc(R.extras.hub_dryval)}</pre>`)}${card("Dry-val table · Colab", `<pre class="full">${esc(R.extras.colab_dryval)}</pre>`)}</div>
    ${card("Process log · hub (agents.log)", `<pre class="full">${esc(R.extras.hub_agents_log)}</pre>`)}</div></div>`;
}

// ------------------------------------------------------------------ One run: the logbook
function hyp(c, cls = "") {
  if (!c) return "";
  return `<div class="hyp ${cls}"><h6><span>Hypothesis card</span><span>${esc(change(Object.fromEntries((c.changes || []).map(x => [x.key, x.value]))))}</span></h6><p>${esc(c.hypothesis)}</p>
    <dl><dt>metric</dt><dd>${esc(c.metric)} ${esc(c.direction)} by ${esc(c.expected_size)}</dd><dt>falsified if</dt><dd>${esc(c.falsified_if)}</dd>
    ${c.own_reasoning ? `<dt>own reasoning</dt><dd>${esc(c.own_reasoning)}</dd>` : ""}
    ${(c.evidence || []).map(e => `<dt>${esc(e.passage)}</dt><dd>“${esc(e.quote)}”<br><span class="dim">supports ${esc(e.supports)} · ${esc(e.expect)}</span></dd>`).join("")}</dl></div>`;
}
function analysisBlock(a) {
  if (!a) return `<div class="note">no analysis</div>`;
  const list = x => Array.isArray(x) ? `<ul>${x.map(i => `<li>${esc(i)}</li>`).join("")}</ul>` : `<p>${esc(x)}</p>`;
  return `<div class="text"><b class="dim mono" style="font-size:11px">OBSERVATIONS</b>${list(a.observations)}<b class="dim mono" style="font-size:11px">CANDIDATE CAUSES</b>${list(a.candidate_causes)}<b class="dim mono" style="font-size:11px">OPEN QUESTION</b><p style="margin:4px 0 0">${esc(a.open_question ?? a.next_question)}</p></div>`;
}
function viewRun(id) {
  const run = R.runs[id]; if (!run) return viewRuns();
  const m = run.meta;
  const tries = run.logbook.map(r => `<div class="card" id="try-${r.try}"><h3><span>Try ${r.try ?? ""} · ${esc(change(r.change))}</span><span>${badge(r.decision ?? r.status, r.decision)} ${f4(r.val?.iou_martensite)} · ${usd(r.llm?.cost_usd)}</span></h3>
    <div class="body stack" style="gap:12px">
      ${r.card ? hyp(r.card) : `<div class="mono dim">config ${esc(JSON.stringify(r.config))}</div>`}
      ${(r.critique || []).map((c, i) => c ? `<div class="chk ${c.verdict === "go" ? "ok" : "no"}">critic round ${i}: ${esc(c.verdict)}${c.issues?.length ? `<ul class="issues">${c.issues.map(x => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}</div>` : "").join("")}
      ${(r.rejected_cards || []).length ? `<div class="chk no">rejected by code: ${r.rejected_cards.map(p => esc([].concat(p).join("; "))).join(" | ")}</div>` : ""}
      ${r.decision_reason ? `<div class="mono" style="font-size:12px">decision: ${esc(r.decision_reason)}${r.verdict ? ` · prediction ${esc(r.verdict.verdict)} (Δ ${esc(r.verdict.delta)}, band ${esc(r.verdict.noise_band)}, expected ${esc(r.verdict.expected)})` : ""}</div>` : ""}
      ${r.analysis !== undefined ? analysisBlock(r.analysis) : ""}
      ${r.literature ? `<div class="mono dim" style="font-size:11.5px">literature: ${esc(Object.entries(r.literature).map(([k, v]) => k + " " + v).join(" · "))}</div>` : ""}
      ${r.val ? `<details class="tool"><summary><b>val scores</b><span>${Object.keys(r.val).length}</span></summary><pre>${esc(JSON.stringify(r.val, null, 1))}</pre></details>` : ""}
      ${r.llm ? `<details class="tool"><summary><b>LLM calls</b><span>${r.llm.calls} calls · ${r.llm.tokens_in} in · ${r.llm.tokens_out} out</span></summary><pre>${esc(JSON.stringify(r.llm.per_call, null, 1))}</pre></details>` : ""}
    </div></div>`).join("");
  return `<div class="page">${head(`Run · ${m.platform} · ${esc(m.gpu)}`, `${id}${m.version ? ` <span class="dim">· ${m.track}@${m.version}</span>` : ""}`,
    `${esc(m.note || "")} Source: <span class="mono">${esc(m.source)}</span>. Raw files: <span class="mono">registry/runs/${id}/</span>.`,
    m.has_trace ? `<a class="btn pri" href="#session/${id}">Replay the session</a>` : `<span class="badge">no trace for Colab runs</span>`)}<div class="stack">${tries}</div></div>`;
}

// ------------------------------------------------------------------ Session replay
let PLAY = null;
function feedItems(events) {
  const items = [], stack = [], lastText = {};
  let tryN = 0;
  const push = (t, html, extra = {}) => { const it = {t, html, ...extra}; items.push(it); return it; };
  for (const e of events) {
    const r = e.role;
    switch (e.kind) {
      case "try_start": tryN = e.attempt;
        push(e.t, `<div class="trysep" data-try="${e.attempt}" id="s-try-${e.attempt}"><div class="eyebrow">Try ${e.attempt}</div><div class="mono dim" style="font-size:11.5px;margin-top:6px">starts from ${esc(change(e.config))}<br>reference ${esc(JSON.stringify(e.reference))}</div></div>`, {try: tryN}); break;
      case "step": push(e.t, `<div class="sys"><b>${esc(e.step)}</b>${e.round != null ? " · round " + e.round : ""}</div>`); break;
      case "agent_start": push(e.t, `<div class="turn-h" style="border:1px solid var(--line);border-radius:10px;background:var(--panel-2)">${role(r)}<span class="model">${esc(e.model)}</span><span class="why">${esc(e.why)}</span><span class="ts">${e.t}</span></div>`); break;
      case "skill": push(e.t, `<div class="sys">skill <b>${esc(e.skill)}</b> · ${e.chars} chars · ${esc(e.role)}</div>`); break;
      case "prompt": push(e.t, `<details class="tool"><summary><b>message to ${esc(r)}</b><span>${e.text.length} chars</span></summary><pre>${esc(e.text)}</pre></details>`); break;
      case "reasoning": push(e.t, `<details class="think" open><summary>Thought · ${esc(r)}</summary><div class="reason">${esc(e.text)}</div></details>`); break;
      case "token": lastText[r] = e.text; push(e.t, `<div class="text" style="border-left:2px solid var(--line-2);padding-left:10px">${role(r)} ${esc(e.text)}</div>`); break;
      case "tool_start": { const it = push(e.t, null, {tool: e.tool, input: e.input, role: r}); stack.push(it); break; }
      case "tool_end": { const it = stack.pop(); if (it) { it.output = e.output; it.t_end = e.t; } break; }
      case "check": push(e.t, `<div class="chk ${e.ok ? "ok" : "no"}">code check of ${esc(e.tool)}: ${e.ok ? "accepted" : "rejected"}${e.problems?.length ? `<ul class="issues">${e.problems.map(p => `<li>${esc(p)}</li>`).join("")}</ul>` : ""}</div>`); break;
      case "agent_end": if (e.text && e.text !== lastText[r]) push(e.t, `<div class="text">${role(r)} ${esc(e.text)}</div>`); break;
      case "card": push(e.t, hyp(e.card)); break;
      case "critique": { const c = e.critique; push(e.t, c ? `<div class="chk ${c.verdict === "go" ? "ok" : "no"}">critic: <b>${esc(c.verdict)}</b>${c.issues?.length ? `<ul class="issues">${c.issues.map(x => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}</div>` : `<div class="chk no">critic: no review</div>`); break; }
      case "train_start": push(e.t, `<div class="sys">training <b>${esc(change(e.change))}</b> · 480 s</div>`); break;
      case "train_progress": push(e.t, `<div class="tool" style="padding:8px 10px">${lossSvg(e.points)}<div class="dim">${e.points.length} epochs · ${e.t} → ${e.t_end} · last loss ${e.points.length ? e.points[e.points.length - 1][1] : "–"}</div></div>`, {loss: e.points}); break;
      case "train_end": push(e.t, `<div class="sys">training done · <b>IoU mart. ${f4(e.val?.iou_martensite)}</b> · ${esc(e.status)} · ${esc(e.run_id)}</div>`, {iou: e.val?.iou_martensite}); break;
      case "verdict": push(e.t, `<div class="verdict"><b style="color:${e.decision === "keep" ? "var(--ok)" : "var(--warn)"}">${esc(e.decision)}</b><div class="mono" style="font-size:12px">${esc(e.reason)}<div class="dim">prediction ${esc(e.verdict?.verdict)} · Δ ${esc(e.verdict?.delta)} · band ${esc(e.verdict?.noise_band)} · expected ${esc(e.verdict?.expected)}</div></div></div>`); break;
      case "analysis": push(e.t, `<div class="hyp" style="border-color:rgba(52,211,153,.35)"><h6 style="color:var(--ok)"><span>Analysis</span></h6>${analysisBlock(e.analysis)}</div>`); break;
      case "try_end": push(e.t, `<div class="sys">try ${e.attempt} ends · <b>${esc(e.decision)}</b> · ${e.llm?.calls} LLM calls · ${usd(e.llm?.cost_usd)} · ${e.wall_seconds} s</div>`, {cost: e.llm}); break;
      case "track_end": push(e.t, `<div class="sys">track ends · best kept: <b>${e.best ? esc(change(e.best.change)) + " " + f4(e.best.val?.iou_martensite) : "none"}</b></div>`); break;
    }
  }
  for (const it of items) if (it.tool) it.html = `<details class="tool" ${it.output && it.output.length > 1500 ? "" : "open"}><summary>${role(it.role)}<b>${esc(it.tool)}</b><span class="dim">${it.t}${it.t_end ? "–" + it.t_end : ""}</span></summary><pre>${esc(it.input)}</pre>${it.output != null ? `<pre class="out">${esc(it.output)}</pre>` : ""}</details>`;
  let n = 0; for (const it of items) { if (it.try) n = it.try; it.try = n; }
  return items;
}
function lossSvg(p, w = 280, h = 56) {
  if (!p?.length) return "";
  const ys = p.map(x => x[1]), lo = Math.min(...ys), hi = Math.max(...ys), n = p.length - 1 || 1;
  const d = p.map((x, i) => `${i ? "L" : "M"}${(i / n * w).toFixed(1)},${(h - 4 - (x[1] - lo) / ((hi - lo) || 1) * (h - 8)).toFixed(1)}`).join("");
  return `<svg width="100%" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" style="display:block;height:${h}px"><path d="${d}" fill="none" stroke="url(#lg)" stroke-width="1.5"/><defs><linearGradient id="lg"><stop offset="0" stop-color="#3ec1d3"/><stop offset="1" stop-color="#f5a524"/></linearGradient></defs></svg>`;
}
function viewSession(id = "hub-B3", jump) {
  const run = R.runs[id]; if (!run?.events) id = "hub-B3";
  const items = feedItems(R.runs[id].events), rows = R.runs[id].logbook;
  const perRole = {}; let tin = 0, tout = 0, cost = 0, calls = 0;
  for (const r of rows) for (const c of r.llm?.per_call || []) {
    perRole[c.role] = (perRole[c.role] || 0) + c.cost_usd; tin += c.tokens_in; tout += c.tokens_out; cost += c.cost_usd; calls++;
  }
  const maxRole = Math.max(...Object.values(perRole));
  const traced = Object.keys(R.runs).filter(k => R.runs[k].events);
  const left = `<div class="col">${card("Runs with a trace", `<div class="tries">${traced.map(k => `<a href="#session/${k}" class="try ${k === id ? "on" : ""}" style="text-decoration:none"><div class="r1"><span>${k}</span><span class="n">${R.runs[k].meta.track}@${R.runs[k].meta.version}</span></div><div class="r2"><span>${esc(R.runs[k].meta.gpu)}</span><span>${usd(R.runs[k].meta.cost_usd)}</span></div></a>`).join("")}</div>`)}
    ${card("Tries", `<div class="tries">${run.meta.tries.map(t => `<div class="try trybtn" data-jump="${t.try}"><div class="r1"><span><span class="n">t${t.try}</span> ${esc(change(t.change))}</span>${badge(t.decision, t.decision)}</div><div class="r2"><span>IoU ${f4(t.iou_martensite)} (${sign(t.iou_martensite - ref(id))})</span><span>${usd(t.cost_usd)}</span></div><div class="r2"><span>critic ${t.critic.join(" → ")}</span><span>${t.quotes} quotes</span></div></div>`).join("")}</div>`)}
    <p class="note">Colab runs have no trace: see their <a href="#runs">logbooks</a>.</p></div>`;
  const right = `<div class="col">${card("Usage · whole run", `<div class="u2"><div><span>tokens in</span><b>${(tin / 1000).toFixed(1)}k</b></div><div><span>tokens out</span><b>${(tout / 1000).toFixed(1)}k</b></div><div><span>LLM calls</span><b>${calls}</b></div><div><span>cost</span><b>${usd(cost)}</b></div></div>
    <div class="rb">${ROLES.map(r => `<div>${role(r)}<span class="bar"><i style="width:${(perRole[r] || 0) / maxRole * 100}%;background:var(--${{main: "mart", researcher: "res", critic: "ferr", analyst: "ok"}[r]})"></i></span><em>${usd(perRole[r])}</em></div>`).join("")}</div>`)}
    ${card("Training · current try", `<div class="loss" id="lossbox"></div>`)}
    ${card("Harness for this run", `<div class="lk"><div><span>version</span><a href="#version/${run.meta.version}">${run.meta.version} · ${run.meta.commit}</a></div><div><span>track</span>${run.meta.track} · ${run.meta.track === "B2" ? "Opus for every role" : "model per role"}</div><div><span>loop</span>v1 fixed pipeline</div><div><span>prompts</span><a href="#version/${run.meta.version}/prompts">full text</a></div><div><span>B0 mean</span>${f4(ref(id))}</div></div>`)}</div>`;
  const feed = items.map((it, i) => `<div class="it" data-i="${i}">${it.html}</div>`).join("");
  const t0 = items[0]?.t, t1 = items[items.length - 1]?.t;
  setTimeout(() => initPlayer(items, jump), 0);
  return `<div class="lay">${left}<div class="card session"><h3><span>Session · ${id}</span><span>${t0} → ${t1} UTC · ${items.length} blocks · ${R.runs[id].events.length} events</span></h3>
    <div class="scroll" id="scroll"><div class="trybar"><span id="trylabel"><b>Try 1</b></span><span>hub time (UTC); Vienna = UTC+1</span></div><div class="feed" id="feed">${feed}</div><a class="jump" id="jump" href="javascript:void 0" hidden>↓ jump to latest</a></div>
    <div class="player"><button class="pbtn" id="p-start" title="back to start" aria-label="back to start">⏮</button><button class="pbtn pri" id="p-play" aria-label="play">▶</button>
    <input type="range" id="p-pos" min="0" max="${items.length - 1}" value="${items.length - 1}" aria-label="position"><span class="mono dim" id="p-time">${t1}</span>
    <select class="speed" id="p-speed" aria-label="speed"><option value="4">4×</option><option value="10" selected>10×</option><option value="40">40×</option></select></div></div>${right}</div>`;
}
function initPlayer(items, jump) {
  const scroll = $("#scroll"), feed = $("#feed"), pos = $("#p-pos"), label = $("#trylabel"), lossbox = $("#lossbox"), jumpBtn = $("#jump");
  if (!scroll) return;
  const els = [...feed.children];
  const secs = t => { const [h, m, s] = t.split(":").map(Number); return h * 3600 + m * 60 + s; };
  const showTry = n => {
    label.innerHTML = `<b>Try ${n}</b>`;
    const lp = items.filter(it => it.try === n && it.loss).pop(), io = items.filter(it => it.try === n && it.iou != null).pop();
    lossbox.innerHTML = lp ? `<div class="top"><span>${lp.loss.length} epochs</span><span>loss ${lp.loss[lp.loss.length - 1][1]}</span></div><div class="prog"></div>${lossSvg(lp.loss)}<div class="big" style="margin-top:10px">${f4(io?.iou)}</div><div class="dim mono" style="font-size:12px">val martensite IoU</div>` : `<span class="dim">not trained yet</span>`;
  };
  const set = (i, follow) => {
    els.forEach((el, k) => { el.hidden = k > i; });
    pos.value = i; $("#p-time").textContent = items[i].t;
    showTry(items[i].try || 1);
    if (follow) els[i].scrollIntoView({block: "end", behavior: "instant"});
  };
  scroll.addEventListener("scroll", () => {
    const top = scroll.getBoundingClientRect().top + 60;
    let n = 1; for (const el of feed.querySelectorAll(".trysep")) if (el.getBoundingClientRect().top <= top) n = +el.dataset.try;
    if (!PLAY) showTry(n);
    jumpBtn.hidden = scroll.scrollTop + scroll.clientHeight > scroll.scrollHeight - 80;
  });
  jumpBtn.onclick = () => scroll.scrollTo({top: scroll.scrollHeight});
  pos.oninput = () => set(+pos.value, true);
  const stop = () => { clearTimeout(PLAY); PLAY = null; $("#p-play").textContent = "▶"; };
  const step = () => {
    const i = +pos.value + 1;
    if (i >= items.length) return stop();
    set(i, true);
    const gap = Math.max(0, secs(items[Math.min(i + 1, items.length - 1)].t) - secs(items[i].t));
    PLAY = setTimeout(step, Math.min(1200, Math.max(60, gap * 1000 / +$("#p-speed").value)));
  };
  $("#p-play").onclick = () => { if (PLAY) return stop(); if (+pos.value >= items.length - 1) set(0, true); $("#p-play").textContent = "❚❚"; step(); };
  $("#p-start").onclick = () => { stop(); set(0, true); scroll.scrollTop = 0; };
  document.querySelectorAll("[data-jump]").forEach(b => b.onclick = () => { stop(); set(items.length - 1); $(`#s-try-${b.dataset.jump}`).scrollIntoView({block: "start", behavior: "instant"}); });
  set(items.length - 1);
  if (jump) $(`#s-try-${jump}`)?.scrollIntoView({block: "start", behavior: "instant"});
  showTry(jump ? +jump : 1);
}

// ------------------------------------------------------------------ Skills
function viewSkills(sel) {
  const G = R.skill_graph, N = Object.fromEntries(G.nodes.map(n => [n.id, n]));
  const used = G.nodes.filter(n => n.group === "used").map(n => n.id);
  const repl = G.nodes.filter(n => n.group === "library" && n.relation.startsWith("replaces")).map(n => n.id);
  const adds = G.nodes.filter(n => n.group === "library" && !n.relation.startsWith("replaces")).map(n => n.id);
  const roles = ROLES.map(r => "role:" + r);
  const W = 1180, rowH = 30, nh = 22, cols = {lib1: 50, used: 440, role: 660, lib2: 850}, cw = {lib1: 330, used: 150, role: 110, lib2: 285};
  const H = Math.max(repl.length, adds.length) * rowH + 40;
  const pos = {};
  const place = (ids, col) => { const top = (H - ids.length * rowH) / 2; ids.forEach((id, i) => pos[id] = {x: cols[col], y: top + i * rowH, w: cw[col], col}); };
  place(repl, "lib1"); place(used, "used"); place(roles, "role"); place(adds, "lib2");
  const color = n => !n ? "#cfd3d8" : n.group === "used" ? "#f5a524" : n.review_verdict === "use" ? "#34d399" : /test|push/.test(n.review_verdict) ? "#3ec1d3" : "#5b626c";
  const edgeStyle = {loads: ["#f5a524", ""], replaces: ["#3a414b", "4 4"], adds: ["#3a414b", "2 4"], clashes: ["#f87171", ""], mentions: ["#a78bfa", "3 3"]};
  const edges = G.edges.filter((e, i, a) => pos[e.from] && pos[e.to] && a.findIndex(x => x.from === e.from && x.to === e.to && x.type === e.type) === i).map(e => {
    const a = pos[e.from], b = pos[e.to], [c, dash] = edgeStyle[e.type];
    let d;
    if (a.col === b.col) { const x = a.col === "lib1" ? a.x : a.x + a.w, k = a.col === "lib1" ? -40 : 40; d = `M${x},${a.y + nh / 2} C${x + k},${a.y + nh / 2} ${x + k},${b.y + nh / 2} ${x},${b.y + nh / 2}`; }
    else { const [p, q] = a.x < b.x ? [a, b] : [b, a]; const x1 = p.x + p.w, x2 = q.x, y1 = p.y + nh / 2, y2 = q.y + nh / 2; d = `M${x1},${y1} C${(x1 + x2) / 2},${y1} ${(x1 + x2) / 2},${y2} ${x2},${y2}`; }
    return `<path d="${d}" fill="none" stroke="${c}" stroke-width="${e.type === "loads" || e.type === "clashes" ? 1.5 : 1}" stroke-dasharray="${dash}" opacity="${e.type === "loads" ? .9 : .75}"><title>${esc(e.from)} ${e.type} ${esc(e.to)}</title></path>`;
  }).join("");
  const nodes = Object.entries(pos).map(([id, p]) => {
    const n = N[id], label = id.startsWith("role:") ? id.slice(5) : id.replace("lib:", "");
    return `<g class="node" data-node="${esc(id)}" tabindex="0" role="button" aria-label="${esc(label)}"><rect x="${p.x}" y="${p.y}" width="${p.w}" height="${nh}" rx="6" fill="${id === sel ? "#1b2027" : "#111418"}" stroke="${color(n)}" stroke-opacity="${n?.group === "library" && n.review_verdict === "drop" ? .5 : 1}"/>
      <text x="${p.x + 9}" y="${p.y + 15}" font-size="11.5" fill="${id.startsWith("role:") ? "#e8eaed" : color(n)}">${esc(label)}${n?.words ? `<tspan fill="#5b626c"> · ${n.words}w · ${esc(n.review_verdict)}</tspan>` : ""}${n?.group === "used" ? `<tspan fill="#5b626c"> · ${n.chars} ch</tspan>` : ""}</text></g>`;
  }).join("");
  const colHead = (col, t) => `<text x="${cols[col]}" y="14" font-size="10.5" fill="#5b626c" letter-spacing="1">${t}</text>`;
  const s = sel && N[sel];
  const detail = s ? card(esc(sel.replace("lib:", "")), `<div class="body"><dl class="kv">${s.group === "used" ? `<dt>ran in</dt><dd>${s.versions.join(", ")}</dd>` : `<dt>role</dt><dd>${esc(s.role)}</dd><dt>relation</dt><dd>${esc(s.relation)}</dd><dt>use when</dt><dd>${esc(s.use_when)}</dd><dt>review</dt><dd>${esc(s.review_verdict)}</dd><dt>ran</dt><dd>no: written for loop v2, never run</dd>`}</dl></div>
      <pre class="full" style="border-top:1px solid var(--line)">${esc(s.group === "used" ? R.versions["v1.2.1"].skills[sel] : s.text)}</pre>`) : "";
  setTimeout(() => document.querySelectorAll("[data-node]").forEach(g => { const go = () => { if (!g.dataset.node.startsWith("role:")) location.hash = "#skills/" + encodeURIComponent(g.dataset.node); }; g.onclick = go; g.onkeydown = e => { if (e.key === "Enter") go(); }; }), 0);
  return `<div class="page">${head("Skills", "Which skills each role loads, and how the library relates to them",
    `Middle: the 4 skills that ran (amber) and the roles that load them. Left: library skills that would <i>replace</i> one of them. Right: library skills that would be <i>added</i> to a role. Red: skills that clash if loaded together. Library: ${esc(G.source)}. Click a skill to read it.`)}
    ${card("Skill graph", `<div style="overflow-x:auto;padding:12px"><svg viewBox="0 0 ${W} ${H + 10}" width="100%" style="min-width:900px">${colHead("lib1", "LIBRARY · REPLACES")}${colHead("used", "USED SKILLS")}${colHead("role", "ROLES")}${colHead("lib2", "LIBRARY · ADDS")}${edges}${nodes}</svg></div>
    <div class="body" style="border-top:1px solid var(--line);display:flex;gap:18px;flex-wrap:wrap;font:11.5px var(--mono);color:var(--muted)"><span style="color:#f5a524">— loads</span><span>- - replaces</span><span>·· adds</span><span style="color:#f87171">— clashes</span><span style="color:#a78bfa">- - mentions</span><span style="color:#34d399">▢ review: use</span><span style="color:#3ec1d3">▢ test / push from code</span><span>▢ drop</span></div>`)}
    <div style="margin-top:16px">${detail}</div></div>`;
}

// ------------------------------------------------------------------ router
function route() {
  clearTimeout(PLAY); PLAY = null;
  const [v, a, b, c] = location.hash.slice(1).split("/").map(decodeURIComponent);
  const views = {agents: viewAgents, version: () => viewVersion(a, b, c), compare: viewCompare, runs: viewRuns, run: () => viewRun(a), session: () => viewSession(a, b), skills: () => viewSkills(a)};
  const view = views[v] ? v : "agents";
  document.body.classList.toggle("fixed", view === "session");
  $("#view").innerHTML = views[view]();
  document.querySelectorAll("#nav a").forEach(x => x.classList.toggle("on", x.dataset.v === view || (view === "run" && x.dataset.v === "runs")));
  if (view !== "session") window.scrollTo(0, 0);
}
R.index_not_versions = {"v0.1 skeleton, v1.0 LangChain loop": "never ran with an API key on the real data", "v1.1 (PR #47)": "22 dry runs only",
  "v2.0 free single agent (loop_v2.py)": "0 runs with an API key"};
$("#built").textContent = `${VIDS.length} versions · ${R.agents.length} agents · ${Object.keys(R.runs).length} runs`;
addEventListener("hashchange", route);
route();
