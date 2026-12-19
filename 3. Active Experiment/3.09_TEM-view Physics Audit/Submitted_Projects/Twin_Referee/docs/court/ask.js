/* Ask the record. As you type, it searches what this page already holds (laws, recorded numbers, planted faults, sessions, the 3.7
   calibration) and a few common questions answered from the same data; that search writes no new answers, and every number it shows
   is computed here from window.COURT and window.CALIB. When config.js names a server, Enter also asks Claude, which answers from
   window.RECORD (built from the same files) and cites its entries; referee.js then checks every number in the answer. */
(function () {
  "use strict";
  const C = window.COURT, K = window.CALIB;
  const REPO = "https://github.com/tammy357/microscopy-challenge-3.9";
  const REPO37 = "https://github.com/tammy357/microscopy-challenge-3.7";
  const $ = (s) => document.querySelector(s);
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const human = (k) => k.replace(/^\d+-/, "").replace(/-/g, " ");

  // ------------------------------------------------------------------ facts computed from the record
  const nLaws = C.laws.length;
  const audit = (twin, v) => Object.values(C.audits[twin]).filter((x) => x === v).length;
  const falseAcc = C.faults.filter((f) => f.accused.some((a) => !f.should_break.includes(a))).length;
  const named = C.faults.filter((f) => f.outcome === "named").length;
  const sealed = C.sessions.filter((s) => s.sealed);
  const sealedSeen = sealed.filter((s) => s.sealed.should_break.length);
  const sealedFound = sealedSeen.filter((s) => s.sealed.right).length;
  const sealedClean = sealed.filter((s) => /nothing was planted/.test(s.sealed.what || "") && !s.sealed.accused.length).length;
  const sealedBlind = sealed.filter((s) => !s.sealed.should_break.length && !/nothing was planted/.test(s.sealed.what || "")).length;
  const m1 = C.m1.summary;
  const bond = C.bond;
  const findings = [...new Set(C.laws.map((l) => l.finding).filter(Boolean))].sort();
  const FACTS = [
    { html: `<b>${nLaws}</b> laws of physics, each with its limits and sources set before testing`, go: { tab: "laws" } },
    { html: `<b>${audit("original", "BROKEN")}</b> broken by TEM-view as supplied, <b>${audit("repaired", "holds")}</b> of ${nLaws} hold after our fixes`, go: { tab: "laws", only: true } },
    { html: `<b>${falseAcc}</b> false accusations in ${C.faults.length} planted faults`, go: { tab: "robust" } },
    { html: `agent alone: <b>${m1.unguarded.success} of ${m1.unguarded.runs}</b> doses work; with the referee: <b>${m1.guarded.success} of ${m1.guarded.runs}</b>`, go: { tab: "play" } },
    { html: `<b>${bond.resolve} of ${bond.sources}</b> sources re-checked live through Valency MCP Bond`, go: { tab: "robust", sel: "#bondTable" } },
  ];
  if (K) FACTS.push({ html: `3.7: <b>${K.synthetic.length}</b> synthetic instruments check the calibration's uncertainties`, go: { tab: "calib" } });
  $("#facts").innerHTML = FACTS.map((f, i) => `<button class="fact" data-i="${i}">${f.html}</button>`).join("");
  $("#facts").querySelectorAll(".fact").forEach((b) => (b.onclick = () => go(FACTS[+b.dataset.i].go)));

  // ------------------------------------------------------------------ navigation
  function go(g) {
    if (!g) return;
    const b = document.querySelector(`.tabs button[data-tab="${g.tab}"]`);
    if (b && !b.hidden) b.click();
    const only = $("#onlyBroken");
    if (only && g.tab === "laws" && only.checked !== !!g.only) { only.checked = !!g.only; only.dispatchEvent(new Event("change")); }
    if (g.session != null) { const s = $("#sessionPick"); s.value = String(g.session); s.dispatchEvent(new Event("change")); }
    if (g.sel) {
      const el = document.querySelector(g.sel);
      if (el) {
        el.scrollIntoView({ behavior: "smooth", block: "center" });
        el.classList.remove("flash"); void el.offsetWidth; el.classList.add("flash");
      }
    } else window.scrollTo({ top: 0, behavior: "smooth" });
  }

  // ------------------------------------------------------------------ the index
  const IDX = [];
  const add = (kind, title, answer, keys, goTo, evidence) => IDX.push({ kind, title, answer, keys: keys || "", go: goTo, evidence });
  const verdictWord = (v) => (v === "BROKEN" ? "broken" : v);

  C.laws.forEach((l) => {
    const vo = C.audits.original[l.id], vr = C.audits.repaired[l.id];
    add("Law", l.statement,
      `As supplied: ${verdictWord(vo)}. Repaired twin: ${verdictWord(vr)}. Measures ${l.quantity}; allowed ${l.band[0]} to ${l.band[1]}. ${l.why_band}`,
      `${l.id} ${l.quantity} ${(l.cites || []).map((c) => c.text).join(" ")} ${l.finding ? human(l.finding) : ""} ${l.fix ? human(l.fix) : ""}`,
      { tab: "laws", sel: `#law-${l.id}` }, l.finding ? `${REPO}/blob/main/findings/${l.finding}.md` : null);
  });
  findings.forEach((f) => {
    const laws = C.laws.filter((l) => l.finding === f);
    add("Finding", `Finding ${f.slice(0, 2)}: ${human(f)}`, `Broken law${laws.length > 1 ? "s" : ""}: ${laws.map((l) => l.statement).join("; ")}. ${laws[0].fix ? `Fix: ${human(laws[0].fix)}.` : ""}`,
      `${f} finding bug inaccuracy wrong error physics ${laws.map((l) => l.id).join(" ")}`, { tab: "laws", sel: `#law-${laws[0].id}` }, `${REPO}/blob/main/findings/${f}.md`);
  });
  (C.claims || []).forEach((c) => add("Recorded number", c.claim, `${c.value}${c.how ? ` (${c.how})` : ""}`, `${c.id} ${c.evidence}`, null,
    c.evidence && !/\s/.test(c.evidence.split(" ")[0]) ? `${REPO}/blob/main/${c.evidence.split(/[ ,]/)[0]}` : null));
  C.faults.forEach((f) => add("Planted fault", f.what, `Outcome: ${f.outcome}. Should break: ${f.should_break.join(", ") || "nothing"}. Accused: ${f.accused.join(", ") || "none"}.`,
    `${f.id} fault planted sealed referee`, { tab: "robust", sel: "#faultTable" }));
  C.sessions.forEach((s, k) => add("Session", s.title, s.sealed ? `A sealed round: ${s.sealed.what || ""}` : "A recorded session you can replay step by step.",
    `${s.id} replay session agent`, { tab: "replay", session: k }));

  if (K) {
    Object.entries(K.profile).forEach(([p, v]) => {
      const sd = K.sd[p];
      add("Calibration (3.7)", `${p} of the mystery instrument`, sd != null ? `${v} ± ${Number(sd).toPrecision(2)} (1 sd), from the 3.7 calibration` :
        `${v}: not identifiable on its own; only the focal spread is in the data`, `${p} mystery calibration 3.7 parameter`, { tab: "calib" },
        `${REPO37}/blob/main/docs/calibration-certificate.md`);
    });
  }

  // common questions, answered from the same data
  const Q = (title, answer, keys, goTo, evidence) => add("Question", title, answer, keys, goTo, evidence);
  Q("What did you find wrong with TEM-view?", `${findings.length} gaps in the physics, each with evidence and a fix: ${findings.map(human).join("; ")}. And one outside the laws: in one session an image can depend on what was simulated before (finding 07, a cache that rounds the pixel size).`,
    "found wrong bug bugs inaccuracies findings physics errors problems", { tab: "laws", only: true }, `${REPO}/tree/main/findings`);
  Q("Can I trust an AI agent to tune the twin?", `Not on its own. On the twin as supplied, which has no shot noise, the agent chose a dose that fails in ${m1.unguarded.runs - m1.unguarded.success} of ${m1.unguarded.runs} runs. Reading the referee's report, it chose a working dose in ${m1.guarded.success} of ${m1.guarded.runs}.`,
    "agent trust ai tune dose autofocus claude misled", { tab: "play" });
  Q("Could a language model be the referee?", "The models we tried found every law the code calls broken, but none of them ever gave the 'broken once' verdict the rule asks for on a single break, and Opus twice convicted on one break. The code applies the rule the same way every time.",
    "language model llm referee judge haiku sonnet opus", { tab: "robust", sel: "#m2Table" });
  Q("How good is the referee?", `In ${C.faults.length} planted faults it named ${named} and made ${falseAcc} false accusations. In ${sealed.length} sealed rounds the agent named the fault in ${sealedFound} of the ${sealedSeen.length} a law could see, cleared ${sealedClean} clean twins and missed ${sealedBlind} fault that no law looks at.`,
    "good accurate referee faults sealed false accusation reliable", { tab: "robust" });
  Q("How do I check the record myself?", "Open a session in Replay and press Verify: your browser recomputes every row's SHA-256 fingerprint. Change one number and Verify again to see it caught.",
    "check verify record fingerprint hash tamper trust", { tab: "replay", sel: "#bVerify" });
  Q("How do I reproduce the audit?", "sh scripts/get_twin.sh && python -m twin_referee audit --twin original (about a minute); python -m twin_referee verify checks every log.",
    "reproduce run audit command install colab", null, `${REPO}#readme`);
  Q("Where do the limits come from?", `Each law cites published work, and the referee's own code re-checks every source live through Valency MCP Bond: ${bond.resolve} of ${bond.sources} resolve and ${bond.found_again} are found again by their stored search.`,
    "limits sources literature references valency citations band why", { tab: "robust", sel: "#bondTable" });
  if (K) {
    Q("Why can't Cc and dE be recovered?", `TEM-view uses them only through their focal spread, ${Number(K.focal_spread).toFixed(2)} Å here, so every point on that curve gives identical images. The 3.7 entry reports the focal spread and picks the point with the best expected score.`,
      "cc de chromatic energy spread focal identifiable curve degenerate", { tab: "calib" });
    Q("What is the cache trap?", "TEM-view caches projected potentials under a key that rounds the pixel size, so in one session the same settings can give a different image depending on what was simulated before. Calibration meets it; the 3.7 pipeline uses a fresh process for every magnification.",
      "cache trap history magnification staircase fresh process bug", { tab: "calib" }, `${REPO37}#a-trap-in-the-twin-found-by-our-own-synthetic-test`);
    if (K.trackb) Q("What does the real graphene data show?", `Graphene's bonds put these frames at ${Number(K.trackb.field_nm).toFixed(1)} nm, not the 16 nm they are labelled with; the scan distortion changes from frame to frame; and TEM-view cannot match this microscope's sharpness or its Si/C contrast at any setting.`,
      "real data graphene track b nion experiment microscope", { tab: "calib" });
    Q("What would a calibration with this twin get wrong on a real microscope?", "The geometry comes back right, but the focal spread comes out far too large, the illumination angle collapses and the source size grows; the misfit gives it away.",
      "real microscope wrong coherence cross-examination bias focal spread", { tab: "calib" });
  }

  // ------------------------------------------------------------------ search
  const STOP = new Set("a an the of to in on for and or is are was were be by with what why how does do did can i we you it this that these those which who when where there their its from as at into about".split(" "));
  const SYN = { cs: "spherical", spherical: "cs", cc: "chromatic", chromatic: "cc", de: "energy", magnification: "magcal", magcal: "magnification",
    noise: "shot", dose: "electrons", damage: "knock", llm: "language", ai: "agent", claude: "agent", bug: "finding", bugs: "finding",
    wrong: "finding", literature: "sources", references: "sources", valency: "sources", stem: "probe", haadf: "dark", graphene: "real" };
  const stem = (w) => w.replace(/(ings|ing|ies|es|s|ed)$/, (m) => (m === "ies" ? "y" : "")).slice(0, 12);
  const toks = (s) => String(s).toLowerCase().replace(/[^a-z0-9.\s]/g, " ").split(/\s+/).filter((w) => w.length > 1 && !STOP.has(w));
  IDX.forEach((e) => {
    e._t = new Set(toks(e.title).map(stem));
    e._k = new Set(toks(e.keys).map(stem));
    e._a = new Set(toks(e.answer).map(stem));
    e._raw = (e.title + " " + e.keys + " " + e.answer).toLowerCase();
  });
  function search(q) {
    const words = toks(q);
    if (!words.length) return [];
    const ws = words.map(stem);
    const out = [];
    for (const e of IDX) {
      let s = 0;
      ws.forEach((w, i) => {
        const alt = SYN[words[i]] ? stem(SYN[words[i]]) : null;
        const hit = (set) => set.has(w) || (alt && set.has(alt)) || (w.length > 3 && [...set].some((x) => x.startsWith(w)));
        if (hit(e._t)) s += 3; else if (hit(e._k)) s += 2; else if (hit(e._a)) s += 1;
      });
      if (e.kind === "Question") s *= 1.25;
      if (q.length > 6 && e._raw.includes(q.toLowerCase().trim())) s += 4;
      if (s > 0) out.push([s, e]);
    }
    return out.sort((a, b) => b[0] - a[0]).slice(0, 7).map((x) => x[1]);
  }

  // ------------------------------------------------------------------ the box: search as you type; Enter asks Claude when switched on
  const ENDPOINT = String(window.ASK_ENDPOINT || "").trim();
  const REC = window.RECORD, REF = window.Referee;
  const AI = !!(ENDPOINT && REC && REF);
  const box = $("#askBox"), res = $("#askResults"), panel = $("#askPanel");
  if (AI) {
    box.placeholder = "Ask Claude about the record, e.g. why can't Cc and dE be recovered?";
    box.closest(".ask").classList.add("ai");
  }
  let shown = [], sel = AI ? -1 : 0;
  function render() {
    const q = box.value.trim();
    if (!q) { res.hidden = true; return; }
    shown = search(q);
    sel = AI ? -1 : 0;
    res.innerHTML = (AI ? `<div class="askitem askai${sel < 0 ? " sel" : ""}" data-ai="1"><div class="kind">Enter</div><div class="t">Ask Claude: “${esc(q)}”</div>
        <div class="a">Claude answers from this page's record only, and a referee in your browser checks every number it gives.</div></div>` : "") +
      (shown.length ? shown.map((e, i) => `<div class="askitem${i === sel ? " sel" : ""}" data-i="${i}">
        <div class="kind">${esc(e.kind)}</div><div class="t">${esc(e.title)}</div><div class="a">${esc(e.answer)}</div>
        ${e.evidence ? `<div class="ev"><a href="${esc(e.evidence)}" target="_blank" rel="noopener">evidence</a></div>` : ""}</div>`).join("")
      : AI ? "" : `<div class="askitem none">Nothing in the record matches. Try a law ("Thon rings"), a parameter ("Cs", "magCal"), "agent", "faults" or "graphene".</div>`) +
      `<div class="askfoot">${AI ? "Enter asks Claude; ↑ ↓ pick a search result instead; Esc closes. The search results come from the record itself, with no model involved."
        : "Searches the recorded evidence on this page; it does not write new answers. Enter opens the first result, Esc closes."}</div>`;
    res.hidden = false;
    res.querySelectorAll(".askitem[data-i]").forEach((el) => (el.onclick = (ev) => { if (ev.target.tagName === "A") return; pick(+el.dataset.i); }));
    const ai = res.querySelector(".askitem[data-ai]");
    if (ai) ai.onclick = () => askClaude(box.value.trim());
  }
  function pick(i) {
    const e = shown[i];
    if (!e) return;
    res.hidden = true;
    if (e.go) go(e.go); else if (e.evidence) window.open(e.evidence, "_blank", "noopener");
  }
  function highlight() {
    res.querySelectorAll(".askitem[data-i]").forEach((el, j) => el.classList.toggle("sel", j === sel));
    const ai = res.querySelector(".askitem[data-ai]");
    if (ai) ai.classList.toggle("sel", sel < 0);
  }
  box.addEventListener("input", render);
  box.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") { res.hidden = true; box.blur(); }
    else if (ev.key === "Enter") { ev.preventDefault(); if (AI && sel < 0) askClaude(box.value.trim()); else pick(sel); }
    else if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
      ev.preventDefault();
      sel = Math.max(AI ? -1 : 0, Math.min(shown.length - 1, sel + (ev.key === "ArrowDown" ? 1 : -1)));
      highlight();
    }
  });
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "/" && document.activeElement !== box && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) { ev.preventDefault(); box.focus(); }
  });
  document.addEventListener("click", (ev) => { if (!res.contains(ev.target) && ev.target !== box) res.hidden = true; });

  // ------------------------------------------------------------------ Ask Claude: the answer, its sources, and the referee's check
  const ENTRY = new Map((REC ? REC.entries : []).map((e) => [e.id, e]));
  const PREFIX = { L: "law", F: "finding", N: "number", P: "fault", S: "session", T: "record", C: "3.7" };
  const label = (id) => `${PREFIX[id[0]] || id[0]} · ${id.slice(2).replace(/[_-]/g, " ")}`;
  const turns = [];
  let busy = false;

  async function askClaude(q) {
    if (!AI || busy || q.length < 3) return;
    busy = true;
    res.hidden = true;
    box.value = "";
    const turn = { q: q.slice(0, 300), pending: true };
    turns.push(turn);
    while (turns.length > 4) turns.shift();
    draw();
    try {
      const history = turns.slice(0, -1).filter((t) => t.a).slice(-2).flatMap((t) => [{ role: "user", content: t.q }, { role: "assistant", content: t.a }]);
      const r = await fetch(ENDPOINT, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: turn.q, history }) });
      const j = await r.json().catch(() => ({}));
      if (!r.ok || typeof j.answer !== "string") throw Object.assign(new Error(j.error || ""), { plain: true });
      Object.assign(turn, { a: j.answer, model: j.model, truncated: !!j.truncated, check: REF.check(j.answer, REC) });
    } catch (err) {
      turn.error = err.plain && err.message ? err.message : "Could not reach the assistant.";
    }
    turn.pending = false;
    busy = false;
    draw();
  }

  function answerHTML(c) {
    return c.parts.map((p) => {
      if (p.type === "text") return esc(p.s);
      if (p.type === "num") {
        const tip = p.where === "cited" ? `In the entry this sentence cites (${p.ids.filter((id) => (p.cites || []).includes(id)).join(", ")})`
          : p.where === "elsewhere" ? `In the record (${p.ids.slice(0, 4).join(", ")}${p.ids.length > 4 ? ", …" : ""}), but not in an entry this sentence cites`
          : "Not in the record at this precision: it may be worked out from the record, rounded another way, or wrong";
        return `<span class="n ${p.where}" title="${esc(tip)}">${esc(p.s)}</span>`;
      }
      return p.ids.map((c) => c.known
        ? `<button class="cite" data-id="${esc(c.id)}" title="${esc(ENTRY.get(c.id).text.slice(0, 240))}">${esc(label(c.id))}</button>`
        : `<span class="cite bad" title="There is no entry with this id in the record">${esc(c.id)}?</span>`).join("");
    }).join("");
  }

  function refereeHTML(t) {
    const c = t.check, bits = [];
    if (!c.checked) bits.push("no numbers to check");
    else {
      bits.push(`<b>${c.checked}</b> number${c.checked > 1 ? "s" : ""} checked`);
      bits.push(`<span class="r-cited">${c.inCited} in the entry cited</span>`);
      if (c.elsewhere) bits.push(`<span class="r-else">${c.elsewhere} elsewhere in the record</span>`);
      bits.push(c.missing ? `<span class="r-miss">${c.missing} not in the record</span>` : "none missing");
    }
    bits.push(!c.cited ? `<span class="r-miss">no sources cited</span>` : c.unknown ? `<span class="r-miss">${c.unknown} of ${c.cited} cited sources ${c.unknown === 1 ? "does" : "do"} not exist</span>`
      : `${c.cited} source${c.cited > 1 ? "s" : ""} cited, all in the record`);
    if (t.truncated) bits.push(`<span class="r-miss">the answer was cut short</span>`);
    return `<div class="aref"><span class="rlabel">Referee</span> ${bits.join(" · ")}
      <details><summary>how it checks</summary>The referee is plain code running in your browser, not a model. It finds every number in
      Claude's answer and looks for it, at the precision quoted, first in the entries that sentence cites and then anywhere in the same
      record Claude was given; it also checks that every cited source exists. Green: in the cited entry. Grey: elsewhere in the record.
      Amber: not in the record. It checks that numbers are there, not that they are used correctly, so open the cited entries for anything
      that matters. Counts of 12 or less are not checked.</details></div>`;
  }

  // Questions a microscopist might start with, shown until the first one is asked.
  const TRY = ["Which laws does TEM-view break, and why?", "What would an autofocus agent learn wrong from this twin?",
    "What would a calibration with TEM-view get wrong on a real microscope?", "Why can't Cc and dE be recovered?"];
  const tryRow = $("#askTry");
  if (AI && tryRow) {
    tryRow.innerHTML = `<span class="rlabel">Try</span>` + TRY.map((q, i) => `<button class="tryq" data-i="${i}">${esc(q)}</button>`).join("");
    tryRow.querySelectorAll(".tryq").forEach((b) => (b.onclick = () => askClaude(TRY[+b.dataset.i])));
    tryRow.hidden = false;
  }

  function draw() {
    if (tryRow) tryRow.hidden = !AI || turns.length > 0;
    if (!turns.length) { panel.hidden = true; panel.innerHTML = ""; return; }
    panel.innerHTML = `<div class="aphead"><span class="apbadge">Claude</span><span>answers from this page's record only</span>
      <button class="apclose" title="Close and forget this conversation" aria-label="Close">×</button></div>` +
      turns.map((t) => {
        const also = search(t.q).slice(0, 3);
        return `<div class="turn"><div class="aq">${esc(t.q)}</div>
          ${t.pending ? `<div class="aa pending">Reading the record<span class="dots"><i>.</i><i>.</i><i>.</i></span></div>`
          : t.error ? `<div class="aa err">${esc(t.error)} The search below still works.</div>`
          : `<div class="aa">${answerHTML(t.check)}</div>${refereeHTML(t)}`}
          ${!t.pending && also.length ? `<div class="amatch"><span class="rlabel">Also in the record</span> ${also.map((e) => `<button class="also" data-k="${IDX.indexOf(e)}">${esc(e.title.length > 70 ? e.title.slice(0, 68) + "…" : e.title)}</button>`).join("")}</div>` : ""}
          ${t.model ? `<div class="amodel">${esc(t.model)}</div>` : ""}</div>`;
      }).join("");
    panel.hidden = false;
    panel.querySelector(".apclose").onclick = () => { turns.length = 0; draw(); };
    panel.querySelectorAll(".cite[data-id]").forEach((b) => (b.onclick = () => {
      const e = ENTRY.get(b.dataset.id);
      if (e.go) go(e.go); else if (e.evidence) window.open(e.evidence, "_blank", "noopener");
    }));
    panel.querySelectorAll(".also").forEach((b) => (b.onclick = () => {
      const e = IDX[+b.dataset.k];
      if (e.go) go(e.go); else if (e.evidence) window.open(e.evidence, "_blank", "noopener");
    }));
  }

  window.ASK = { search, IDX, ai: AI };
})();
