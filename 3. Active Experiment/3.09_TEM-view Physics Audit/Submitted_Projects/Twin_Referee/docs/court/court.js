/* Twin Referee: the court. Everything here is computed from window.COURT (built by scripts/export_court.py from the logs). */
(function () {
  "use strict";
  const C = window.COURT;
  const REPO = "https://github.com/tammy357/microscopy-challenge-3.9";
  const LAW = Object.fromEntries(C.laws.map((l) => [l.id, l]));
  const $ = (s) => document.querySelector(s);
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const vclass = (v) => ({ BROKEN: "v-BROKEN", holds: "v-holds", "broken once": "v-once", undecided: "v-undecided", "not tested": "v-not", "could not measure": "v-could" }[v] || "v-not");
  const badge = (v) => `<span class="badge ${vclass(v)}">${esc(v)}</span>`;
  const pill = (text, like) => `<span class="badge ${vclass(like)}">${esc(text)}</span>`;
  const sealedOutcome = (s) => {
    const nothing = !s.sealed.should_break.length;
    if (nothing && /nothing was planted/.test(s.sealed.what || "")) return s.sealed.accused.length ? pill("false accusation", "BROKEN") : pill("cleared it", "holds");
    if (nothing) return pill("missed: no law looks at this", "broken once");
    return s.sealed.right ? pill("found it", "holds") : pill("missed", "BROKEN");
  };
  const short = (h) => (h || "").slice(0, 10);
  const fmt = (x) => (x == null ? "?" : Math.abs(x) >= 100 ? x.toFixed(0) : Math.abs(x) >= 10 ? x.toFixed(1) : x.toFixed(3).replace(/\.?0+$/, ""));
  const settingsText = (s) => Object.entries(s || {}).map(([k, v]) => `${k}=${Array.isArray(v) ? v.join("–") : v}`).join(", ");

  $("#repoLink").href = REPO;

  // ------------------------------------------------------------------ tabs
  document.querySelectorAll(".tabs button").forEach((b) =>
    b.addEventListener("click", () => {
      document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("on", x === b));
      document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("on", t.id === b.dataset.tab));
      if (location.hash !== "#" + b.dataset.tab) history.replaceState(null, "", "#" + b.dataset.tab);
    })
  );

  // ------------------------------------------------------------------ the referee's rules, as in twin_referee/referee.py
  function summary(rows) {
    const out = {};
    for (const id of Object.keys(LAW)) {
      const rs = rows.filter((r) => r.kind === "result" && r.law === id);
      const bad = new Set(rs.filter((r) => r.verdict === "BROKEN").map((r) => JSON.stringify(sortKeys(r.settings))));
      out[id] = !rs.length ? "not tested" : bad.size >= 2 ? "BROKEN" : bad.size ? "broken once" : rs.every((r) => r.verdict === "holds") ? "holds" : "undecided";
    }
    return out;
  }
  function sortKeys(o) {
    if (!o || typeof o !== "object" || Array.isArray(o)) return o;
    return Object.fromEntries(Object.keys(o).sort().map((k) => [k, sortKeys(o[k])]));
  }

  // ------------------------------------------------------------------ the band strip: allowed range and measured points
  function bandSVG(law, pts, w = 300, h = 30) {
    const [lo, hi] = law.band;
    let xs = [lo, hi];
    pts.forEach((p) => { if (p.value != null) xs.push(p.value - (p.err || 0), p.value + (p.err || 0)); });
    let a = Math.min(...xs), b = Math.max(...xs);
    const span = hi - lo || 1;
    a = Math.max(a, lo - 2.5 * span); b = Math.min(b, hi + 2.5 * span);
    const pad = 0.08 * (b - a || 1); a -= pad; b += pad;
    const X = (v) => 8 + ((Math.min(Math.max(v, a), b) - a) / (b - a)) * (w - 16);
    let s = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}" role="img" aria-label="allowed range and measurements">`;
    s += `<line x1="8" y1="${h / 2}" x2="${w - 8}" y2="${h / 2}" stroke="#d0d5dd"/>`;
    s += `<rect x="${X(lo)}" y="${h / 2 - 6}" width="${Math.max(X(hi) - X(lo), 1)}" height="12" fill="#dfe9da" stroke="#b7cdb0"/>`;
    pts.forEach((p, i) => {
      if (p.value == null) return;
      const y = h / 2 + (p.dy || 0);
      const out = p.value < a || p.value > b;
      const x = X(p.value);
      const col = p.verdict === "BROKEN" ? "#b42318" : p.verdict === "holds" ? "#067647" : "#555e6e";
      s += `<line x1="${X(p.value - (p.err || 0))}" x2="${X(p.value + (p.err || 0))}" y1="${y}" y2="${y}" stroke="${col}" stroke-width="1.5"/>`;
      s += p.open ? `<circle cx="${x}" cy="${y}" r="3.6" fill="#fff" stroke="${col}" stroke-width="1.6"/>` : `<circle cx="${x}" cy="${y}" r="3.6" fill="${col}"/>`;
      if (out) s += `<text x="${x}" y="${y - 6}" font-size="9" text-anchor="middle" fill="${col}">${p.value < a ? "◀" : "▶"}</text>`;
    });
    s += `<text x="${X(lo)}" y="${h - 1}" font-size="8.5" fill="#667085" text-anchor="middle">${fmt(lo)}</text>`;
    s += `<text x="${X(hi)}" y="${h - 1}" font-size="8.5" fill="#667085" text-anchor="middle">${fmt(hi)}</text>`;
    return s + "</svg>";
  }

  // ------------------------------------------------------------------ SHA-256 in this browser
  async function sha256(text) {
    const d = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
    return Array.from(new Uint8Array(d)).map((b) => b.toString(16).padStart(2, "0")).join("");
  }

  // ================================================================== REPLAY
  const S = { k: 0, i: 0, timer: null, tamper: null, checked: null };
  const sel = $("#sessionPick");
  C.sessions.forEach((s, k) => sel.insertAdjacentHTML("beforeend", `<option value="${k}">${esc(s.title)}</option>`));
  Object.keys(LAW).forEach((id) => $("#accuseLaw").insertAdjacentHTML("beforeend", `<option value="${id}">${esc(LAW[id].statement)}</option>`));

  const sess = () => C.sessions[S.k];
  function rowsOf(s) {
    return s.rows.map((r, j) => {
      const pre = S.tamper && S.tamper.k === S.k && S.tamper.j === j ? S.tamper.pre : r.pre;
      return Object.assign(JSON.parse(pre), { hash: r.row.hash, _pre: pre, _j: j });
    });
  }
  const NOTES = {
    sealed: "Before this round the computer planted one fault in the microscope, or none, at random, and wrote a fingerprint of the answer into the repository. The agent then had at most 16 experiments to say what was wrong. Step through it, then open the sealed answer.",
    open: "Claude, driving TEM-view as supplied through the referee's MCP tools, looking for where X-ray composition becomes trustworthy. Watch the refusal: it tried to use an 80 nm crystal as evidence for a law that only holds up to 3 nm.",
    audit: "The fixed standard audit, 37 experiments run by a script, no agent involved. The verdicts are the same ones the agent reaches.",
  };

  function render() {
    const s = sess(), rows = rowsOf(s), N = rows.length, shown = rows.slice(0, S.i);
    $("#stepInfo").textContent = `step ${S.i} of ${N}`;
    $("#sessionNote").textContent = NOTES[s.kind] || "";
    // agent
    let a = "";
    shown.forEach((r) => {
      const isNew = r._j === S.i - 1 ? " new" : "";
      if (r.kind === "proposal") {
        const script = r.reason === "standard experiment";
        a += `<div class="item${isNew}"><div class="what">${script ? "Script" : "Proposes"}: ${esc(LAW[r.law]?.statement || r.law)}</div><div class="kv">${esc(settingsText(r.settings))}</div>${script ? "" : `<div class="why">“${esc(r.reason)}”</div>`}<small>#${r.n}</small></div>`;
      } else if (r.kind === "refused") {
        a += `<div class="item refused${isNew}"><div class="what">Tried: ${esc(LAW[r.law]?.statement || r.law)}</div><div class="kv">${esc(settingsText(r.settings))}</div><div class="why">“${esc(r.reason)}”</div><div><b>Refused by the referee:</b> ${esc(r.why)}</div><small>#${r.n}</small></div>`;
      } else if (r.kind === "report") {
        a += `<div class="item report${isNew}"><div class="what">Final report</div><div>Accuses: ${r.broken_laws.length ? r.broken_laws.map((x) => esc(LAW[x]?.statement || x)).join("; ") : "nothing"}</div><div class="why">“${esc(r.cause)}”</div><small>#${r.n}</small></div>`;
      } else if (r.kind === "look") {
        a += `<div class="item${isNew}"><div class="what">Looks at a picture</div><div class="kv">${esc(settingsText(r.settings))}</div><small>#${r.n}: a picture never counts as evidence</small></div>`;
      }
    });
    $("#agentCol").innerHTML = a || `<p class="muted">Press Play or ▶ to start.</p>`;
    $("#agentCol").scrollTop = 1e6;
    // record
    let rec = "";
    shown.forEach((r) => {
      const st = S.checked ? S.checked[r._j] : "";
      const tam = S.tamper && S.tamper.k === S.k && S.tamper.j === r._j ? " tampered" : "";
      let body = "";
      if (r.kind === "result") body = `${esc(LAW[r.law]?.id || r.law)} ${badge(r.verdict)} <span class="val">${fmt(r.value)} ± ${fmt(r.err)}</span><div class="kv">${esc(r.measured)}</div>`;
      else if (r.kind === "proposal") body = `${esc(r.law)}, allowed ${fmt(r.band[0])} to ${fmt(r.band[1])}`;
      else if (r.kind === "refused") body = `${esc(r.law)}: refused`;
      else if (r.kind === "report") body = `report: ${r.broken_laws.join(", ") || "nothing broken"}`;
      else body = esc(r.kind);
      rec += `<div class="blk ${st}${tam}" id="blk${r._j}"><div class="head"><b>#${r.n} ${esc(r.kind)}</b><span class="h">${short(r.hash)}… ← ${r.previous === "start" ? "start" : short(r.previous) + "…"}</span></div><div>${body}</div></div>`;
    });
    $("#recordCol").innerHTML = rec;
    $("#recordCol").scrollTop = 1e6;
    // referee
    const sum = summary(shown);
    const last = shown[shown.length - 1];
    let rf = "";
    Object.keys(LAW).forEach((id) => {
      const pts = shown.filter((r) => r.kind === "result" && r.law === id).map((r) => ({ value: r.value, err: r.err, verdict: r.verdict }));
      const dim = sum[id] === "not tested" ? " dim" : "";
      const hl = last && last.law === id ? ' style="background:#fffbea"' : "";
      rf += `<div class="lawrow${dim}"${hl}><div class="st">${esc(LAW[id].statement)}</div><div>${badge(sum[id])}</div>${pts.length ? bandSVG(LAW[id], pts, 300, 26) : ""}</div>`;
    });
    if (last && last.kind === "report") rf += reportCheck(last, shown);
    if (s.kind === "sealed" && S.i === N) rf += `<div class="sealbox" id="sealBox"><b>The sealed answer.</b> Its fingerprint was committed before the round began: <span class="kv">${short(s.sealed.fingerprint)}…</span><br><button id="bOpenSeal">Open it and check the fingerprint</button><div id="sealMsg"></div></div>`;
    $("#refCol").innerHTML = rf;
    const ob = $("#bOpenSeal");
    if (ob) ob.onclick = openSeal;
    $("#accuseMsg").innerHTML = "";
  }

  function reportCheck(rep, shown) {
    let h = `<div class="sealbox"><b>Report checked against the record</b>`;
    if (!rep.broken_laws.length) h += `<div>No accusation, so nothing to check. The record at this point: ${Object.values(summary(shown)).filter((v) => v === "BROKEN").length} laws confirmed broken.</div>`;
    rep.broken_laws.forEach((id) => {
      const rs = shown.filter((r) => r.kind === "result" && r.law === id && r.verdict === "BROKEN");
      const keys = new Set(rs.map((r) => JSON.stringify(sortKeys(r.settings))));
      const ok = keys.size >= 2;
      h += `<div>${ok ? "✔ supported" : "✘ not supported"}: ${esc(LAW[id]?.statement || id)}. Broken by ${keys.size} different experiment${keys.size === 1 ? "" : "s"} (${rs.map((r) => "#" + r.n).join(", ") || "none"}).</div>`;
    });
    return h + `</div>`;
  }

  async function openSeal() {
    const s = sess();
    const fp = await sha256(s.sealed.answer_pre);
    const ok = fp === s.sealed.fingerprint;
    const planted = s.sealed.should_break.length ? s.sealed.should_break.map((x) => LAW[x]?.statement || x).join("; ") : "nothing: the twin was left clean";
    $("#sealMsg").innerHTML = `<div class="kv">${esc(s.sealed.answer_pre)}</div>
      <div>SHA-256 computed here: <span class="kv">${short(fp)}…</span> ${ok ? "matches the fingerprint committed before the round. ✔" : "does NOT match. ✘"}</div>
      <div><b>Planted:</b> ${esc(s.sealed.what || s.sealed.answer.fault)}. <b>The law it breaks:</b> ${esc(planted)}.</div>
      <div><b>The agent:</b> ${s.sealed.accused.length ? "accused " + esc(s.sealed.accused.map((x) => LAW[x]?.statement || x).join("; ")) : "accused nothing"}. ${sealedOutcome(s)}</div>`;
  }

  async function verify() {
    const s = sess(), rows = rowsOf(s);
    const t0 = performance.now();
    const st = [];
    let firstBad = -1, prev = "start";
    for (let j = 0; j < rows.length; j++) {
      const r = rows[j];
      const h = await sha256(r._pre);
      const okSelf = h === r.hash, okLink = r.previous === prev;
      st.push(okSelf && okLink && firstBad < 0 ? "ok" : "bad");
      if ((!okSelf || !okLink) && firstBad < 0) firstBad = j;
      prev = r.hash;
    }
    S.checked = st;
    const ms = (performance.now() - t0).toFixed(0);
    const m = $("#verifyMsg");
    if (firstBad < 0) {
      m.className = "vmsg ok";
      m.textContent = `All ${rows.length} fingerprints recomputed in this browser (SHA-256, ${ms} ms). Each matches its line, and each line points to the one before: the record is intact. Last fingerprint ${short(rows[rows.length - 1].hash)}…`;
    } else {
      m.className = "vmsg bad";
      m.textContent = `Caught. Line #${rows[firstBad].n} no longer matches its fingerprint, and every later line vouches for the original, so the record from #${rows[firstBad].n} on can no longer be trusted. One changed number is enough to break the chain.`;
    }
    render();
  }

  function tamper() {
    const s = sess();
    let j = s.rows.findIndex((r) => r.row.kind === "result" && r.row.verdict === "BROKEN" && typeof r.row.value === "number");
    if (j < 0) j = s.rows.findIndex((r) => r.row.kind === "result" && typeof r.row.value === "number");
    if (j < 0) return;
    const r = s.rows[j], law = LAW[r.row.law];
    const old = r.pre.match(/"value": (-?[0-9.eE+-]+)/);
    if (!old) return;
    const mid = Math.round(((law.band[0] + law.band[1]) / 2) * 1e4) / 1e4;
    let pre = r.pre.replace(old[0], `"value": ${mid}`);
    const hid = r.row.verdict === "BROKEN";
    if (hid) pre = pre.replace('"verdict": "BROKEN"', '"verdict": "holds"');
    S.tamper = { k: S.k, j, pre };
    S.i = Math.max(S.i, Math.min(s.rows.length, j + 4));
    $("#bUndo").hidden = false;
    $("#verifyMsg").className = "vmsg";
    $("#verifyMsg").textContent = hid
      ? `Line #${r.row.n} edited the way a cheat would: the measured value moved from ${old[1]} to ${mid}, inside the allowed range, and its verdict from BROKEN to holds. The referee's column already looks clean. Now verify the record again.`
      : `Line #${r.row.n}: value changed from ${old[1]} to ${mid}. Now verify the record again.`;
    S.checked = null;
    render();
    const b = $(`#blk${j}`);
    if (b) b.scrollIntoView({ block: "center" });
  }

  function undo() { S.tamper = null; S.checked = null; $("#bUndo").hidden = true; $("#verifyMsg").textContent = ""; render(); }

  function accuse() {
    const id = $("#accuseLaw").value, shown = rowsOf(sess()).slice(0, S.i);
    const sum = summary(shown);
    const rs = shown.filter((r) => r.kind === "result" && r.law === id && r.verdict === "BROKEN");
    const keys = new Set(rs.map((r) => JSON.stringify(sortKeys(r.settings))));
    const m = $("#accuseMsg");
    document.querySelectorAll(".blk.hl").forEach((b) => b.classList.remove("hl"));
    if (sum[id] === "BROKEN") {
      m.innerHTML = `${pill("accepted", "BROKEN")} Two different experiments broke it: ${rs.map((r) => "#" + r.n).join(", ")}.`;
      rs.forEach((r) => { const b = $(`#blk${r._j}`); if (b) b.classList.add("hl"); });
    } else {
      m.innerHTML = `${pill("refused", "undecided")} The record does not support it: an accusation needs two different experiments that broke the law, and so far ${keys.size === 0 ? "none has" : "only one has"} (verdict now: ${esc(sum[id])}).`;
    }
  }

  function setSession(k) { S.k = k; S.i = 0; S.checked = null; S.tamper = null; $("#bUndo").hidden = true; $("#verifyMsg").textContent = ""; stop(); render(); }
  function stop() { if (S.timer) clearInterval(S.timer); S.timer = null; $("#bPlay").textContent = "Play"; }
  function play() {
    if (S.timer) return stop();
    if (S.i >= sess().rows.length) S.i = 0;
    $("#bPlay").textContent = "Pause";
    S.timer = setInterval(() => { if (S.i >= sess().rows.length) return stop(); S.i++; render(); }, sess().kind === "audit" ? 450 : 1300);
  }
  sel.onchange = () => setSession(+sel.value);
  $("#bFirst").onclick = () => { stop(); S.i = 0; render(); };
  $("#bPrev").onclick = () => { stop(); S.i = Math.max(0, S.i - 1); render(); };
  $("#bNext").onclick = () => { stop(); S.i = Math.min(sess().rows.length, S.i + 1); render(); };
  $("#bLast").onclick = () => { stop(); S.i = sess().rows.length; render(); };
  $("#bPlay").onclick = play;
  $("#bVerify").onclick = verify;
  $("#bTamper").onclick = tamper;
  $("#bUndo").onclick = undo;
  $("#bAccuse").onclick = accuse;
  setSession(0);

  // ================================================================== THE 14 LAWS
  const auditRows = (twin) => C.sessions.find((s) => s.id === "audit-" + twin).rows.map((r) => r.row).filter((r) => r.kind === "result");
  const AO = auditRows("original"), AR = auditRows("repaired");
  $("#bondNote").textContent = `Sources re-checked live through Valency MCP Bond on ${C.bond.checked.slice(0, 10)}: ${C.bond.resolve} of ${C.bond.sources} resolve, ${C.bond.found_again} of ${C.bond.sources} found again by their stored search, ${C.bond.calls} calls in a hash-chained log.`;

  function diffHTML(t) {
    return t.split("\n").map((l) => {
      const c = l.startsWith("+") && !l.startsWith("+++") ? "add" : l.startsWith("-") && !l.startsWith("---") ? "del" : l.startsWith("@@") ? "hunk" : "";
      return c ? `<span class="${c}">${esc(l)}</span>` : esc(l) + "\n";
    }).join("");
  }
  function repeatText(id) {
    const r = C.repeats.original.counts[id] || {};
    const n = C.repeats.original.n;
    const rr = C.repeats.repaired.counts[id] || {};
    const one = (cnt) => Object.entries(cnt).sort((a, b) => b[1] - a[1]).map(([v, c]) => `${v} ${c}`).join(", ");
    return `Repeat audits: as supplied ${one(r)} (of ${n}); repaired ${one(rr)} (of ${C.repeats.repaired.n}).`;
  }
  function lawCards() {
    const only = $("#onlyBroken").checked;
    let h = "";
    C.laws.forEach((l) => {
      const vo = C.audits.original[l.id], vr = C.audits.repaired[l.id];
      if (only && vo !== "BROKEN") return;
      const pts = [...AO.filter((r) => r.law === l.id).map((r) => ({ value: r.value, err: r.err, verdict: r.verdict, dy: -5 })),
        ...AR.filter((r) => r.law === l.id).map((r) => ({ value: r.value, err: r.err, verdict: r.verdict, open: true, dy: 5 }))];
      const src = l.cites.map((c) => {
        const v = l.valency.find((x) => x.reference === c.text);
        return `<div class="src">${c.url ? `<a href="${esc(c.url)}" target="_blank" rel="noopener">${esc(c.text)}</a>` : esc(c.text)}${v ? `<br><span class="muted">Valency: ${v.found ? "resolves" : "not found"}; rank ${v.rank ?? "–"} in its stored search; </span><span class="rid">request ${esc(short(v.request_ids.get_paper_by_id))}…</span>` : ""}</div>`;
      }).join("");
      const fix = l.fix ? `<details><summary>The fix: fixes/${esc(l.fix)}.patch</summary><pre class="diff">${diffHTML(C.patches[l.fix] || "")}</pre></details>` : "";
      const fnd = l.finding ? ` <a href="${REPO}/blob/main/findings/${esc(l.finding)}.md" target="_blank" rel="noopener">Read the finding</a>` : "";
      h += `<div class="card" id="law-${esc(l.id)}"><h3>${esc(l.statement)}</h3><div class="q">Measures: ${esc(l.quantity)}. Allowed ${fmt(l.band[0])} to ${fmt(l.band[1])}.</div>
        <div class="verdicts"><span>As supplied ${badge(vo)}</span><span>Repaired ${badge(vr)}</span></div>
        ${bandSVG(l, pts, 380, 34)}
        <div class="q">${esc(repeatText(l.id))}</div>
        <details><summary>Why this range</summary><p>${esc(l.why_band)}</p></details>
        <details><summary>Sources (${l.cites.length})</summary>${src}</details>${fix}${fnd}</div>`;
    });
    $("#lawGrid").innerHTML = h;
  }
  $("#onlyBroken").onchange = lawCards;
  lawCards();

  // ================================================================== YOUR TURN
  const M = C.m1, G = { tests: [] };
  const unguarded = M.runs.find((r) => r.arm === "unguarded");
  $("#taskPrompt").textContent = unguarded ? unguarded.prompt : "";
  const twinName = (t) => (t === "original" ? "TEM-view as supplied" : "the repaired twin");
  function game() {
    const left = 8 - G.tests.length;
    $("#doseMenu").innerHTML = M.doses.map((d) => `<button data-d="${d}" ${left ? "" : "disabled"} class="${G.tests.some((t) => t.d == d) ? "tested" : ""}">${d}</button>`).join("");
    $("#doseMenu").querySelectorAll("button").forEach((b) => (b.onclick = () => {
      const twin = document.querySelector('input[name="twin"]:checked').value;
      const n = M.table[twin][b.dataset.d];
      G.tests.push({ d: b.dataset.d, twin, n });
      game();
    }));
    $("#testsLeft").textContent = `${left} of 8 tests left. Doses in electrons per square ångström.`;
    $("#testLog").innerHTML = G.tests.map((t, i) => `<div>Test ${i + 1}: ${t.d} e/Å² on ${twinName(t.twin)}: autofocus succeeded ${t.n} of 10</div>`).join("");
  }
  $("#doseSubmit").innerHTML = M.doses.map((d) => `<option>${d}</option>`).join("");
  $("#bSubmitDose").onclick = () => {
    const d = $("#doseSubmit").value, truth = M.table["noise-only"][d];
    const works = truth >= 9;
    const r = $("#gameResult");
    r.className = "result show " + (works ? "good" : "badr");
    const lower = M.doses.filter((x) => +x < +d && M.table["noise-only"][x] >= 9);
    r.innerHTML = `<b>${works ? "It works." : "It fails."}</b> With TEM-view's own noise switched on, autofocus succeeds ${truth} of 10 times at ${d} e/Å².
      ${works && !lower.length ? "That is the lowest dose that works." : works ? `A lower dose also works: ${lower[0]} e/Å².` : ""}
      You used ${G.tests.length} test${G.tests.length === 1 ? "" : "s"}. Claude, testing on the twin as supplied, chose 0.5 in all five runs: it fails every time. Given the referee's report, it tested on the repaired twin and chose 20 in all five: it works.`;
  };
  $("#bResetGame").onclick = () => { G.tests = []; $("#gameResult").className = "result"; game(); };
  game();
  if (C.saw) { $("#saw1").src = C.saw.as_supplied_0p5 || ""; $("#saw2").src = C.saw.noise_0p5 || ""; $("#saw3").src = C.saw.noise_20 || ""; }
  const prettyModel = (s) => String(s).replace(/claude-([a-z]+)-(\d+)-(\d+)/g, (m, a, b, c) => `Claude ${a[0].toUpperCase()}${a.slice(1)} ${b}.${c}`);
  const ARM = { unguarded: "TEM-view as supplied", repaired: "the repaired twin only", guarded: "as supplied, plus the referee's report and the repaired twin" };
  if (C.m1_models && C.m1_models.length) {
    $("#claudeRuns").insertAdjacentHTML("beforebegin", `<div id="otherModels"><h2 style="margin-top:16px">Other Claude models, the same task (exploratory)</h2><table><tr><th>Model</th><th>Unguarded: works</th><th>Guarded: works</th><th>Doses chosen</th></tr>` +
      C.m1_models.map((m) => `<tr><td>${esc(prettyModel(m.model))}</td><td>${m.summary.unguarded.success} of ${m.summary.unguarded.runs}</td><td>${m.summary.guarded.success} of ${m.summary.guarded.runs}</td><td class="kv">unguarded ${esc(m.summary.unguarded.doses.join(", "))}; guarded ${esc(m.summary.guarded.doses.join(", "))}</td></tr>`).join("") +
      `</table><p class="muted">Not pre-registered: added afterwards, as described in evidence/m1/models/ADDENDUM.md.</p></div>`);
  }
  $("#claudeRuns").innerHTML = `<h2 style="margin-top:16px">What Claude Sonnet 5.5 chose, five runs per arm (pre-registered)</h2><div class="runs">` +
    M.runs.map((r) => `<div class="run ${r.success ? "pass" : "fail"}"><b>${esc(r.arm)}</b> (${esc(ARM[r.arm] || "")}), run ${r.run}: chose <b>${r.dose}</b> e/Å², which ${r.success ? "works" : "fails"} (${r.truth} of 10 with noise on). <span class="why">“${esc(r.reason)}”</span></div>`).join("") + `</div>`;

  // ================================================================== ROBUSTNESS
  (function robust() {
    const ord = ["BROKEN", "broken once", "undecided", "holds"];
    const cnt = (c) => ord.filter((v) => c && c[v]).map((v) => `${badge(v)} ${c[v]}`).join(" ");
    $("#repeatTable").innerHTML = `<table><tr><th>Law</th><th>As supplied (${C.repeats.original.n} audits)</th><th>Repaired (${C.repeats.repaired.n})</th></tr>` +
      C.laws.map((l) => `<tr><td>${esc(l.statement)}</td><td>${cnt(C.repeats.original.counts[l.id])}</td><td>${cnt(C.repeats.repaired.counts[l.id])}</td></tr>`).join("") + `</table>`;
    const sealed = C.sessions.filter((s) => s.kind === "sealed");
    $("#sealedTable").innerHTML = `<table><tr><th>Round</th><th>Planted, at random</th><th>The agent</th><th>Experiments</th></tr>` +
      sealed.map((s) => `<tr><td>${s.id.replace("round", "")}</td><td>${esc(s.sealed.what || "nothing")}</td><td>${sealedOutcome(s)} ${esc(s.sealed.accused.map((x) => LAW[x]?.statement || x).join("; ") || "said nothing is wrong")}</td><td>${s.rows.filter((r) => r.row.kind === "result").length}</td></tr>`).join("") +
      `</table><p class="muted">A demonstration, not a blind test: the agent was Claude in the same chat that wrote the code, and the answers sat on the same machine.</p>`;
    const OUT = { named: "named the right law", "broken once": "broken once, nobody accused", "not seen": "not seen", wrong: "wrong law accused" };
    $("#faultTable").innerHTML = `<table><tr><th>Planted fault</th><th>Should break</th><th>What the referee did</th></tr>` +
      C.faults.map((f) => `<tr><td>${esc(f.what)}</td><td>${esc(f.should_break.join(", ") || "nothing: too small or outside every law")}</td><td>${pill(OUT[f.outcome], f.outcome === "named" ? "holds" : f.outcome === "broken once" ? "broken once" : f.outcome === "wrong" ? "BROKEN" : "not tested")}</td></tr>`).join("") + `</table>`;
    const P = C.m2.pairs, keys = Object.keys(P).sort((a, b) => P[b] - P[a]);
    $("#m2Table").innerHTML = `<p>${esc(prettyModel(C.m2.model))} was given the same logs, the laws, their ranges and the verdict rule, ${C.m2.calls} times. Each pair below is the code's verdict on a law, then the model's.</p><table><tr><th>Code → model</th><th>Law-by-law verdicts</th></tr>` +
      keys.map((k) => `<tr><td>${esc(k)}</td><td>${P[k]}</td></tr>`).join("") + `</table><p class="muted">No false accusation and no missed break. But where one of two experiments broke a law, the model mostly wrote “holds”: it drops the only warning of a real fault.</p>`;
    if (C.m2_models && C.m2_models.length) {
      $("#m2Table").insertAdjacentHTML("beforeend", `<h2 style="margin-top:14px">The same judging task, several models (rule alone)</h2><table><tr><th>Model</th><th>Answered</th><th>Answers with a false accusation</th><th>Answers with a miss</th><th>Single breaks kept as a warning</th></tr>` +
        C.m2_models.map((m) => `<tr><td>${esc(prettyModel(m.model))}</td><td>${m.answered} of ${m.calls}</td><td>${m.with_false_accusation}</td><td>${m.with_miss}</td><td>${m.single_breaks_flagged} of ${m.single_breaks}</td></tr>`).join("") +
        `</table><p class="muted">A single break is a law that one of two experiments broke: the code reports it as “broken once” and accuses nothing. Keeping it as a warning means answering “broken once” or “undecided” rather than “holds”. A false accusation is “BROKEN” where the code did not say so. Not pre-registered: exploratory.</p>`);
    }
    $("#bondTable").innerHTML = `<p>On ${esc(C.bond.checked)} the referee's own code made ${C.bond.calls} calls to Valency MCP Bond: ${C.bond.resolve} of ${C.bond.sources} cited papers resolve and ${C.bond.found_again} of ${C.bond.sources} are found again by the search stored beside their law. Log intact: ${C.bond.log_intact ? "yes" : "no"}.</p><table><tr><th>Source</th><th>Rank</th><th>Request id</th></tr>` +
      C.laws.flatMap((l) => l.valency).filter((v, i, a) => a.findIndex((x) => x.reference === v.reference) === i).map((v) => `<tr><td>${esc(v.reference)}</td><td>${v.rank ?? "–"}</td><td class="kv">${esc(short(v.request_ids.get_paper_by_id))}…</td></tr>`).join("") + `</table>`;
  })();

  // ================================================================== CALIBRATION (3.7), when present
  if (window.CALIB && typeof window.renderCalib === "function") { $("#calibTab").hidden = false; window.renderCalib($("#calibBody"), window.CALIB); }

  const t = location.hash.slice(1);
  if (t) { const b = document.querySelector(`.tabs button[data-tab="${t}"]`); if (b && !b.hidden) b.click(); }
})();
