// Validación con las seis formas de pérdida sobre píxeles medidos de las 122 imágenes oficiales.
// Uso: node scripts/validate.js [--methods a,b] [--workers N] [--limit N] [--pixels N] [--out dir]
import { Worker } from 'node:worker_threads';
import { mkdirSync, writeFileSync } from 'node:fs';
import { cpus } from 'node:os';
import { officialCatalog } from '../services/official.js';
import { TYPES } from '../validation/protocol.js';

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const methods = arg('methods', 'nearest,linear,biharmonic,local,structured').split(',');
const workers = +arg('workers', Math.max(1, cpus().length - 2));
const limit = +arg('limit', 0);
const pixels = +arg('pixels', 600);
const out = arg('out', 'outputs/validation');
mkdirSync(out, { recursive: true });

const ids = Object.values(officialCatalog().samples).flat().map(s => s.id);
let tasks = ids.flatMap(id => TYPES.map(type => ({ id, type, methods, pixelLimit: pixels })));
if (limit) tasks = tasks.filter((_, i) => i % Math.ceil(tasks.length / limit) === 0);

const records = [];
let next = 0, done = 0;
const started = Date.now();
await new Promise(resolve => {
  const pool = Array.from({ length: Math.min(workers, tasks.length) }, () => {
    const w = new Worker(new URL('../validation/worker.js', import.meta.url));
    const feed = () => (next < tasks.length ? w.postMessage(tasks[next++]) : (w.terminate(), --active === 0 && resolve()));
    w.on('message', m => {
      if (m.error) console.error('Fallo', m.id, m.type, m.error.split('\n')[0]);
      else if (!m.skipped) records.push(m.record);
      if (++done % 50 === 0) console.log(`${done}/${tasks.length} · ${Math.round((Date.now() - started) / 1000)} s`);
      feed();
    });
    w.on('error', e => { console.error(e); feed(); });
    feed();
    return w;
  });
  var active = pool.length;
});
records.sort((a, b) => (a.id + a.type).localeCompare(b.id + b.type));
writeFileSync(`${out}/records.json`, JSON.stringify({ generated_at: new Date().toISOString(), methods, records }));
console.log(`${records.length} ejecuciones en ${Math.round((Date.now() - started) / 1000)} s → ${out}/records.json`);
