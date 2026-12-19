// Node harness: runs the page's JavaScript physics (extracted from afm_twin.html) on the same surface and settings as the Python test.
const fs = require("fs"); const html = fs.readFileSync(process.argv[2], "utf8");
const phys = html.match(/<script id="physics">([\s\S]*?)<\/script>/)[1]; const mod = {exports: {}}; new Function("module", phys)(mod); const { runContact, chooseDt } = mod.exports;
const spec = JSON.parse(fs.readFileSync(process.argv[3], "utf8")); const rawb = fs.readFileSync(process.argv[4]); const surfArr = Float64Array.from(new Float32Array(rawb.buffer.slice(rawb.byteOffset, rawb.byteOffset + rawb.length)));
const surf = { h: surfArr, nx: spec.n, ny: spec.n, ds: spec.ds, pad: spec.pad, L: spec.L };
const out = spec.cases.map((p) => { const t0 = Date.now(); const Tpix = (p.L / p.nx) / p.v; p.dt = chooseDt(Tpix); const r = runContact(surf, p); return { zTr: Array.from(r.zTr), zRt: Array.from(r.zRt), eTr: Array.from(r.eTr), fTr: Array.from(r.fTr), fmax: r.fmax, ms: Date.now() - t0, dt: p.dt }; });
fs.writeFileSync(process.argv[5], JSON.stringify(out));
