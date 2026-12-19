// Replay every frozen vol_20 trace for the public controllers with engine.js and require an
// exact match of outcome, charges, distance, final setting and every logged event.
//   node presentation/workstation/parity.mjs DATA_DIR TRACES.jsonl.gz
import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import { ARMS, Lattice, Model } from "./engine.js";

const [dataDir, tracePath] = process.argv.slice(2);
const lattice = new Lattice(JSON.parse(readFileSync(`${dataDir}/grid.json`, "utf8")));
const model = new Model(JSON.parse(readFileSync(`${dataDir}/model.json`, "utf8")));
const traces = gunzipSync(readFileSync(tracePath)).toString("utf8").trim().split("\n").map(JSON.parse);
const FIELDS = ["outcome", "success", "charges", "distance", "last_acquired", "events"];
const EXTRA = { history: ["candidate", "logical_path"], L: ["target_ever_acquired"], "L+E": ["target_ever_acquired"], "L+E+F": ["target_ever_acquired"] };
const canon = (v) => JSON.stringify(v, (k, x) => (x && typeof x === "object" && !Array.isArray(x) ? Object.fromEntries(Object.keys(x).sort().map((y) => [y, x[y]])) : x));

const counts = {};
let mismatches = 0;
const began = Date.now();
for (const trace of traces) {
  if (!(trace.arm in ARMS)) continue;
  const got = ARMS[trace.arm].run(lattice, model, trace.start, trace.cap);
  const fields = FIELDS.concat(EXTRA[trace.arm] || []);
  const bad = fields.filter((f) => canon(got[f]) !== canon(trace[f]));
  const tag = `${trace.arm} cap ${trace.cap}`;
  counts[tag] = counts[tag] || { matched: 0, total: 0 };
  counts[tag].total += 1;
  if (bad.length) {
    mismatches += 1;
    if (mismatches <= 5) {
      const i = got.events.findIndex((e, j) => canon(e) !== canon(trace.events[j]));
      console.log(`MISMATCH ${tag} start ${trace.start}: ${bad.join(", ")}; first event ${i}`,
        canon(got.events[i]), "expected", canon(trace.events[i]));
    }
  } else counts[tag].matched += 1;
}
for (const [tag, c] of Object.entries(counts)) console.log(`${tag}: ${c.matched}/${c.total}`);
const total = Object.values(counts).reduce((s, c) => s + c.total, 0);
console.log(`${total - mismatches}/${total} frozen vol_20 episodes reproduced exactly in ${((Date.now() - began) / 1000).toFixed(1)} s`);
process.exit(mismatches ? 1 : 0);
