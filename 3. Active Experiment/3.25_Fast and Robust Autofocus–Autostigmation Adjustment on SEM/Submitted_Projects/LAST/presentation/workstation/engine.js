// LAST workstation engine: SEM-FASTGym accounting and the LAST controllers, ported from
// src/last (learned.py, observations.py, stopping.py, classical.py, search_port.py,
// verification.py) and the pinned simulator. Runs in the browser and in Node.
// presentation/workstation/parity.mjs replays every frozen vol_20 trace with it.

export const MOVES = [
  null,
  [-2, 0, 0], [-1, 0, 0], [1, 0, 0], [2, 0, 0],
  [0, -2, 0], [0, -1, 0], [0, 1, 0], [0, 2, 0],
  [0, 0, -2], [0, 0, -1], [0, 0, 1], [0, 0, 2],
];
const NEIGHBOR_OFFSETS = [
  [-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1],
  [-2, 0, 0], [2, 0, 0], [0, -2, 0], [0, 2, 0], [0, 0, -2], [0, 0, 2],
];
const HISTORY_LENGTH = 5;
const ZERO = [0, 0, 0];

export const key = (p) => p.join(",");
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const same = (a, b) => a[0] === b[0] && a[1] === b[1] && a[2] === b[2];

// Python's round(): halves go to the even integer.
export function roundHalfEven(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

// ---------------------------------------------------------------------------------------------
// Lattice and simulator accounting (sem_fastgym.simulator.SEMSimulator, open-world mode)
// ---------------------------------------------------------------------------------------------

export class Lattice {
  constructor(data) {
    this.data = data;
    this.half = data.half;
    this.margin = data.margin;
    this.byKey = new Map(data.settings.map((s) => [key(s.p), s]));
  }
  recorded(p) {
    return p.every((v, a) => Math.abs(v) <= this.half[a]);
  }
  open(p) {
    return p.every((v, a) => Math.abs(v) <= this.half[a] + this.margin);
  }
  at(p) {
    return this.byKey.get(key(p));
  }
  recordedStarts() {
    return this.data.settings.filter((s) => s.r).map((s) => s.p);
  }
}

export class Simulator {
  constructor(lattice) {
    this.lattice = lattice;
  }
  reset(start, cap) {
    if (!this.lattice.recorded(start)) throw new Error("start must be a recorded setting");
    this.start = [...start];
    this.pos = [...start];
    this.cap = cap;
    this.steps = 1;
    this.outcome = null;
    this.frame = this.lattice.at(start);
    return this.frame;
  }
  get rel() {
    return [0, 1, 2].map((a) => this.pos[a] - this.start[a]);
  }
  // Episode-relative jump. Returns {frame, done, inBounds}. Charges like SEMSimulator.step.
  moveTo(rel) {
    if (this.outcome) throw new Error("episode already ended");
    if (this.steps >= this.cap) {
      this.outcome = "truncated";
      return { frame: this.frame, done: true };
    }
    const target = add(this.start, rel);
    if (!this.lattice.open(target)) {
      this.pos = target;
      this.steps += 1;
      this.outcome = "left_area";
      return { frame: this.frame, done: true };
    }
    this.pos = target;
    this.frame = this.lattice.at(target);
    this.steps += 1;
    return { frame: this.frame, done: false, inBounds: this.lattice.recorded(target) };
  }
  stop() {
    if (!this.outcome) this.outcome = same(this.pos, ZERO) ? "success" : "wrong_stop";
    return this.outcome;
  }
  get distance() {
    return Math.abs(this.pos[0]) + Math.abs(this.pos[1]) + Math.abs(this.pos[2]);
  }
}

// ---------------------------------------------------------------------------------------------
// Learned policy: observation (observations.py) and gradient-boosted trees
// ---------------------------------------------------------------------------------------------

export class Model {
  constructor(data) {
    Object.assign(this, data);
  }
  rawScores(x) {
    const raw = this.baseline.slice();
    for (const iteration of this.trees) {
      for (let k = 0; k < iteration.length; k++) {
        const t = iteration[k];
        let n = 0;
        while (!t.leaf[n]) {
          const v = x[t.feature[n]];
          const left = Number.isNaN(v) ? t.missing_left[n] : v <= t.threshold[n];
          n = left ? t.left[n] : t.right[n];
        }
        raw[k] += t.value[n];
      }
    }
    return raw;
  }
  // sklearn HalfMultinomialLoss.predict_proba: softmax with the maximum subtracted.
  proba(x) {
    const raw = this.rawScores(x);
    const top = Math.max(...raw);
    const e = raw.map((r) => Math.exp(r - top));
    const total = e.reduce((s, v) => s + v, 0);
    return e.map((v) => v / total);
  }
}

class Memory {
  constructor(f0) {
    this.u = [0, 0, 0];
    this.steps = 1;
    this.seen = new Map([[key(ZERO), { p: [0, 0, 0], f: f0 }]]);
    this.past = [{ p: [0, 0, 0], f: f0 }];
    this.f0 = f0;
  }
  acquired(u, f) {
    this.u = u;
    this.steps += 1;
    const k = key(u);
    if (this.seen.has(k)) this.seen.get(k).f = f;
    else this.seen.set(k, { p: u, f });
    this.past.push({ p: u, f });
  }
  best() {
    let best = null;
    for (const entry of this.seen.values()) if (!best || entry.f[0] > best.f[0]) best = entry;
    return best;
  }
}

function observe(memory, model) {
  const ch = model.channels;
  const n = ch.length;
  const pos = memory.u;
  const cur = ch.map((c) => memory.seen.get(key(pos)).f[c]);
  const x = [];
  ch.forEach((c, i) => x.push((cur[i] - model.mean[i]) / model.std[i]));
  ch.forEach((c, i) => x.push(cur[i] - memory.f0[c]));
  for (const offset of NEIGHBOR_OFFSETS) {
    const nb = memory.seen.get(key(add(pos, offset)));
    if (nb) {
      x.push(1);
      ch.forEach((c, i) => x.push(nb.f[c] - cur[i]));
    } else {
      for (let i = 0; i <= n; i++) x.push(0);
    }
  }
  const earlier = memory.past.slice(Math.max(0, memory.past.length - HISTORY_LENGTH - 1), -1).reverse();
  for (let row = 0; row < HISTORY_LENGTH; row++) {
    const e = earlier[row];
    if (e) {
      ch.forEach((c, i) => x.push(e.f[c] - cur[i]));
      for (let a = 0; a < 3; a++) x.push(e.p[a] - pos[a]);
    } else {
      for (let i = 0; i < n + 3; i++) x.push(0);
    }
  }
  const best = memory.best();
  ch.forEach((c, i) => x.push(best.f[c] - cur[i]));
  for (let a = 0; a < 3; a++) x.push(best.p[a] - pos[a]);
  x.push(memory.seen.size);
  return x;
}

function selectAction(labels, scores, variant, charges, cap) {
  const suppressStop = variant === "L+E+F" && charges < cap - 1;
  let best = -1;
  for (let i = 0; i < labels.length; i++) {
    if (suppressStop && labels[i] === 0) continue;
    if (best < 0 || scores[i] > scores[best]) best = i;
  }
  return labels[best];
}

function usesReserve(variant, action, charges, cap) {
  return charges === cap - 1 && (variant === "L+E+F" || (variant === "L+E" && action !== 0));
}

const frameId = (setting, length) => setting.h.slice(0, length);

export function runLearned(lattice, model, start, cap, variant) {
  const sim = new Simulator(lattice);
  const first = sim.reset(start, cap);
  const memory = new Memory(first.f);
  const events = [{ kind: "reset", acquired: [0, 0, 0], charged: sim.steps, frame: frameId(first, 16) }];
  const mark = (kind, request) => events.push({ kind, request, acquired: memory.u, charged: sim.steps });
  const acquire = (request) => {
    const r = sim.moveTo(request);
    if (r.done) {
      mark(sim.outcome, request);
      return false;
    }
    memory.acquired(request, r.frame.f);
    mark("acquire", request);
    Object.assign(events[events.length - 1], {
      frame: frameId(r.frame, 16),
      origin: r.inBounds ? "recorded" : "rendered",
    });
    return true;
  };
  for (;;) {
    const scores = model.proba(observe(memory, model));
    let action = selectAction(model.classes, scores, variant, memory.steps, cap);
    if (usesReserve(variant, action, memory.steps, cap)) {
      const best = memory.best().p;
      if (!same(best, memory.u)) {
        mark("return_requested", best);
        if (!acquire(best)) break;
      }
      action = 0;
    }
    if (action === 0) {
      sim.stop();
      mark("stop", memory.u);
      break;
    }
    if (sim.steps >= cap) {
      sim.moveTo(memory.u); // at the cap this only records truncation, as sim.step(0, 0, 0)
      events.push({ kind: "truncated", acquired: memory.u, charged: sim.steps });
      break;
    }
    if (!acquire(add(memory.u, MOVES[action]))) break;
  }
  return {
    arm: variant,
    start,
    cap,
    outcome: sim.outcome,
    success: sim.outcome === "success",
    charges: sim.steps,
    distance: sim.distance,
    last_acquired: memory.u,
    target_ever_acquired: memory.seen.has(key(start.map((v) => -v))),
    events,
  };
}

// ---------------------------------------------------------------------------------------------
// Classical quadratic line search (baselines.methods) behind the cached search port
// ---------------------------------------------------------------------------------------------

class Ended extends Error {}
class ReserveReached extends Error {}

function parabolaVertex(xs, ys) {
  // np.polyfit(xs, ys, 2) on three points is exact interpolation; vertex of that parabola.
  const [x0, x1, x2] = xs;
  const [y0, y1, y2] = ys;
  const d0 = (x0 - x1) * (x0 - x2);
  const d1 = (x1 - x0) * (x1 - x2);
  const d2 = (x2 - x0) * (x2 - x1);
  const a = y0 / d0 + y1 / d1 + y2 / d2;
  const b = -(y0 * (x1 + x2)) / d0 - (y1 * (x0 + x2)) / d1 - (y2 * (x0 + x1)) / d2;
  if (a >= -1e-12) return null;
  return -b / (2 * a);
}

function quadraticLineSearch(port) {
  const pos = [...port.pos];
  const visited = new Set([key(pos)]);
  for (let iteration = 0; iteration < 12; iteration++) {
    let moved = false;
    for (let axis = 0; axis < 3; axis++) {
      const here = pos[axis];
      const xs = [here, here - 1, here + 1];
      const ys = xs.map((x) => {
        const probe = [...pos];
        probe[axis] += x - here;
        return port.value(probe);
      });
      let target = parabolaVertex(xs, ys);
      if (target === null || !(Math.min(...xs) <= target && target <= Math.max(...xs))) {
        let arg = 0;
        for (let i = 1; i < 3; i++) if (ys[i] > ys[arg]) arg = i;
        target = xs[arg];
      }
      const next = roundHalfEven(target);
      if (next !== here) {
        pos[axis] = next;
        moved = true;
      }
      port.move(pos);
    }
    if (!moved || visited.has(key(pos))) break;
    visited.add(key(pos));
  }
  return [...pos];
}

class SearchPort {
  constructor(scan, firstScore, log) {
    this.scan = scan;
    this.log = log;
    this.pos = [0, 0, 0];
    this.resetScore = firstScore;
    this.resetAvailable = true;
    this.scores = new Map([[key(ZERO), firstScore]]);
    this.path = [];
  }
  move(position) {
    this.pos = [...position];
  }
  value(position) {
    const target = [...position];
    this.path.push(target);
    if (same(target, ZERO) && this.resetAvailable) {
      this.resetAvailable = false;
      this.log("reset_read", target);
      return this.resetScore;
    }
    if (this.scores.has(key(target))) {
      this.log("saved_score", target);
      return this.scores.get(key(target));
    }
    const score = this.scan(target).t;
    this.scores.set(key(target), score);
    return score;
  }
}

export function runClassical(lattice, start, cap, withReserve = false) {
  const sim = new Simulator(lattice);
  const first = sim.reset(start, cap);
  let acquired = [0, 0, 0];
  const featuresAt = new Map([[key(ZERO), { p: [0, 0, 0], f: first.f }]]);
  const events = [{ kind: "reset", acquired: [0, 0, 0], charged: 1, frame: frameId(first, 20), origin: "recorded" }];
  let reserveReleased = false;
  const event = (kind, target) => events.push({ kind, request: target, acquired, charged: sim.steps });
  const scan = (target) => {
    if (withReserve && sim.steps === cap - 1 && !reserveReleased) throw new ReserveReached();
    const r = sim.moveTo(target);
    if (r.done) {
      event(sim.outcome, target);
      throw new Ended();
    }
    acquired = [...target];
    const k = key(acquired);
    if (featuresAt.has(k)) featuresAt.get(k).f = r.frame.f;
    else featuresAt.set(k, { p: acquired, f: r.frame.f });
    events.push({
      kind: "acquire", request: target, acquired, charged: sim.steps,
      frame: frameId(r.frame, 20), origin: r.inBounds ? "recorded" : "rendered",
    });
    return r.frame;
  };
  const bestAcquired = () => {
    let best = null;
    for (const e of featuresAt.values()) if (!best || e.f[0] > best.f[0]) best = e;
    return best.p;
  };
  const port = new SearchPort(scan, first.t, event);
  let candidate = null;
  try {
    try {
      candidate = quadraticLineSearch(port);
      if (!same(candidate, acquired)) {
        event("return_requested", candidate);
        scan(candidate);
      }
      if (withReserve && sim.steps < cap) {
        const best = bestAcquired();
        if (!same(best, acquired)) {
          reserveReleased = true;
          event("verify_return", best);
          scan(best);
        }
      }
      sim.stop();
      event("stop", withReserve ? acquired : candidate);
    } catch (error) {
      if (!(error instanceof ReserveReached)) throw error;
      const best = bestAcquired();
      event("reserve", best);
      reserveReleased = true;
      if (!same(best, acquired)) scan(best);
      sim.stop();
      event("stop", acquired);
    }
  } catch (error) {
    if (!(error instanceof Ended)) throw error;
  }
  return {
    arm: withReserve ? "verified" : "history",
    start,
    cap,
    outcome: sim.outcome,
    success: sim.outcome === "success",
    charges: sim.steps,
    distance: sim.distance,
    last_acquired: acquired,
    candidate,
    logical_path: port.path,
    events,
  };
}

export const ARMS = {
  history: { label: "Classical", run: (l, m, s, c) => runClassical(l, s, c, false) },
  verified: { label: "Classical + Reserve", run: (l, m, s, c) => runClassical(l, s, c, true) },
  L: { label: "Learned", run: (l, m, s, c) => runLearned(l, m, s, c, "L") },
  "L+E": { label: "Learned + Reserve", run: (l, m, s, c) => runLearned(l, m, s, c, "L+E") },
  "L+E+F": { label: "LAST", run: (l, m, s, c) => runLearned(l, m, s, c, "L+E+F") },
};
