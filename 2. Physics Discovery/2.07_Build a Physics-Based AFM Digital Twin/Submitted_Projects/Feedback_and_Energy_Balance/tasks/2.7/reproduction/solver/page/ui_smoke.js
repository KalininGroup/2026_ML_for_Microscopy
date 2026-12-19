// Smoke test of the page script with stubbed DOM (no browser): catches syntax/runtime errors in the UI code and runs one contact rescan and one tapping load.
const fs = require("fs"); const html = fs.readFileSync(process.argv[2], "utf8");
const scripts = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)].map(m => m[1]);
const mkctx = () => new Proxy({}, { get: (t, k) => (k in t ? t[k] : (k === "canvas" ? {} : () => {})), set: (t, k, v) => { t[k] = v; return true; } });
const els = {}; const mkel = (sel) => { const e = { _sel: sel, style: {}, className: "", value: "500", textContent: "", innerHTML: "", children: [], width: 320, height: 256, onclick: null, oninput: null, onchange: null, listeners: {},
  appendChild(c) { this.children.push(c); }, addEventListener(n, f) { this.listeners[n] = f; }, querySelector(s) { return (this._q = this._q || {})[s] || ((this._q[s]) = mkel(sel + ">" + s)); },
  getContext() { return this._ctx = this._ctx || mkctx(); }, getBoundingClientRect() { return { left: 0, top: 0, width: 320, height: 256 }; }, fill() {}, set options(v) {} }; return e; };
global.document = { querySelector: (s) => els[s] = els[s] || mkel(s), createElement: () => mkel("new"), body: {} };
global.getComputedStyle = () => ({ color: "#000" }); global.performance = { now: () => Date.now() }; let raf = 0; global.requestAnimationFrame = (f) => { raf++; }; global.atob = (s) => Buffer.from(s, "base64").toString("binary");
global.window = global; const code = scripts.join("\n"); (0, eval)(code + "\n;globalThis.__t = { rescan, loadTap, runContact, get R_() { return R_; }, set mode(m) { mode = m; }, P };");
const t = globalThis.__t; let R = t.R_; console.log("contact rescan ok:", !!R, "fmax", R.fmax.toFixed(3), "ms", R.ms.toFixed(0));
const stub = (id, v) => { global.document.querySelector(id).value = String(v); }; stub("#s_tr", 1); stub("#s_tv", 0); t.mode = "tapping"; t.loadTap(); R = t.R_; console.log("tapping load ok:", !!R, "fmax", R.fmax.toFixed(3));
