// One CBED or LACBED pattern from TEM-view, for KikuchiAlign (see NOTICE.txt).
// stdin: JSON {kind: "lacbed" | "cbed", tilt_x, tilt_y (deg), kV, thickness_nm, alpha_mrad, size, a (A), basis: [[x, y, z, Z], ...]}
// stdout: one JSON line {size, half_rad}, then size x size float32, little endian
import { defaultState } from './js/state.js';
import { Sim } from './js/sim.js';
import * as P from './js/physics.js';

const chunks = [];
for await (const c of process.stdin) chunks.push(c);
const o = JSON.parse(Buffer.concat(chunks).toString('utf8'));
const c = P.CRYST.si;                                   // seen along [110]; same geometry for every cubic crystal
c.a = o.a; c.Vc = o.a ** 3; c.basis = o.basis; c.name = o.name ?? 'crystal';
const S = defaultState(), lac = o.kind === 'lacbed';
Object.assign(S, { mode: 'cbed', cbedKind: o.kind, spec: 'si', cx: -300, cy: 0, kV: o.kV, thick: o.thickness_nm, tiltX: o.tilt_x, tiltY: o.tilt_y, holz: true, cbedW: o.size,
  camL: 300, [lac ? 'alphaLA' : 'alphaCB']: o.alpha_mrad });
const sim = new Sim(S), maps = sim.maps.bind(sim);
if (lac) sim.maps = (q) => { const m = maps(q); m.zHi = new Float32Array(m.zHi.length).fill(1); return m; };   // a foil of uniform thickness
sim.cbed.compute();
const d = sim.cbed.disp;
process.stdout.write(JSON.stringify({ size: d.W, half_rad: d.span }) + '\n');
process.stdout.write(Buffer.from(Float32Array.from(d.arr).buffer));
