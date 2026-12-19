/* The number referee: plain code in the visitor's browser that checks Claude's answer against the record Claude was given.
   It finds every number in the answer and looks for it at the precision the answer quotes, first in the entries that the
   sentence cites, then anywhere in the record, and it checks that every cited source exists. It checks that numbers are there,
   not that they are used correctly. Counts of 12 or less are not checked: almost any small whole number is somewhere in the record. */
(function (root) {
  "use strict";
  const SUP = { "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9", "⁻": "-", "⁺": "+" };
  const NUM = /\d+(?:\.\d+)?(?:\s?[eE][-−+]?\d+|\s?[×x]\s?10(?:\^\(?[-−+]?\d+\)?|[⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))?/g;
  const CITE = /\[\s*([A-Z]:[^\]\s,;]+(?:\s*[,;]\s*[A-Z]:[^\]\s,;]+)*)\s*\]/g;
  const LETTER = /[\p{L}_]/u, WORD = /[\p{L}\p{N}_]/u;

  // Every number in a piece of text, with the precision it is written to: value v matches a quoted number q when |v - q| <= tol.
  function numbers(text) {
    const out = [];
    for (const m of String(text).matchAll(NUM)) {
      const s = m[0], i = m.index, p1 = text[i - 1] || " ", p2 = text[i - 2] || " ";
      if (i > 0 && (text[i - 1] === "." || /\d/.test(p1))) continue;
      if (LETTER.test(p1) && !(/[x×]/.test(p1) && !WORD.test(p2))) continue;                 // part of a name, like SrTiO3 or fix05
      if (/[-–]/.test(p1) && LETTER.test(p2)) continue;                                      // part of an identifier, like CC-37
      let mant = s, exp = 0;
      const e = s.match(/^(\S+?)\s?[eE]([-−+]?\d+)$/);
      const t = s.match(/^(\S+?)\s?[×x]\s?10(?:\^\(?([-−+]?\d+)\)?|([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+))$/);
      if (e) { mant = e[1]; exp = parseInt(e[2].replace("−", "-"), 10); }
      else if (t) { mant = t[1]; exp = parseInt((t[2] || [...t[3]].map((c) => SUP[c]).join("")).replace("−", "-"), 10); }
      const dec = (mant.split(".")[1] || "").length;
      const value = parseFloat(mant) * Math.pow(10, exp);
      out.push({ s, index: i, value, tol: 0.5 * Math.pow(10, exp - dec), small: !mant.includes(".") && !e && !t && value <= 12 });
    }
    return out;
  }

  // An index of every number in the record, remembering which entries hold it.
  const cache = new WeakMap();
  function index(record) {
    if (cache.has(record)) return cache.get(record);
    const nums = [], ids = new Map();
    for (const e of record.entries) {
      ids.set(e.id, e);
      for (const n of numbers(e.text)) nums.push({ v: Math.abs(n.value), id: e.id });
    }
    const idx = { nums, ids };
    cache.set(record, idx);
    return idx;
  }
  function find(idx, n) {
    const q = Math.abs(n.value), tol = n.tol * (1 + 1e-9) + 1e-15;
    return [...new Set(idx.nums.filter((x) => Math.abs(x.v - q) <= tol).map((x) => x.id))];
  }

  // Splits an answer into text, numbers and citations, and says what the referee found.
  function check(answer, record) {
    const idx = index(record), parts = [];
    let checked = 0, found = 0;
    const cited = new Map();
    const pushText = (s) => {
      let at = 0;
      for (const n of numbers(s)) {
        if (n.index > at) parts.push({ type: "text", s: s.slice(at, n.index) });
        if (n.small) parts.push({ type: "text", s: n.s });
        else {
          const where = find(idx, n);
          checked += 1; if (where.length) found += 1;
          parts.push({ type: "num", s: n.s, ok: where.length > 0, ids: where });
        }
        at = n.index + n.s.length;
      }
      if (at < s.length) parts.push({ type: "text", s: s.slice(at) });
    };
    let at = 0;
    for (const m of String(answer).matchAll(CITE)) {
      if (m.index > at) pushText(answer.slice(at, m.index));
      const list = m[1].split(/\s*[,;]\s*/).map((id) => ({ id, known: idx.ids.has(id) }));
      list.forEach((c) => cited.set(c.id, c.known));
      parts.push({ type: "cite", ids: list });
      at = m.index + m[0].length;
    }
    if (at < String(answer).length) pushText(String(answer).slice(at));

    // Which entries does each number's sentence cite? A citation covers the numbers since the last citation, unless a sentence
    // ended in between without one; citations side by side cover the same numbers.
    let pending = [], last = [];
    for (const p of parts) {
      if (p.type === "num") { pending.push(p); last = []; }
      else if (p.type === "cite") {
        const ids = p.ids.filter((c) => c.known).map((c) => c.id);
        const to = pending.length ? pending : last;
        to.forEach((n) => (n.cites = (n.cites || []).concat(ids)));
        last = to; pending = [];
      } else if (/[.!?]\s+[\p{L}\p{N}(]/u.test(p.s)) { pending = []; last = []; }
      else if (/[\p{L}\p{N}]/u.test(p.s)) last = [];
    }
    let inCited = 0, elsewhere = 0;
    for (const p of parts) if (p.type === "num") {
      p.where = p.ids.some((id) => (p.cites || []).includes(id)) ? "cited" : p.ok ? "elsewhere" : "missing";
      if (p.where === "cited") inCited += 1; else if (p.where === "elsewhere") elsewhere += 1;
    }
    const unknown = [...cited.values()].filter((k) => !k).length;
    return { parts, checked, found, inCited, elsewhere, missing: checked - found, cited: cited.size, unknown };
  }

  const api = { numbers, check };
  root.Referee = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof window !== "undefined" ? window : globalThis);
