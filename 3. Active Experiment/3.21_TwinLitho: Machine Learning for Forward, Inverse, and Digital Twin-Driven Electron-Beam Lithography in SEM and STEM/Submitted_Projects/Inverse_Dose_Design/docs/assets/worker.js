/* Runs the planners off the main thread so drawing stays smooth. */
importScripts('twin.js');

function actualProcess(p, err) {
  // The lab process the plan is printed on: nominal plus the chosen errors.
  return Object.assign({}, p, {
    gain: p.gain * (1 + (err.gain || 0)),
    core: p.core * (1 + (err.blur || 0)),
    dx: p.dx + (err.dx || 0),
    dy: p.dy + (err.dy || 0),
  });
}

function evaluate(sim, lab, target, dose, ms) {
  const exposure = lab.forward(dose);
  const print = lab.develop(exposure);
  let s = 0; for (let i = 0; i < dose.length; i++) s += dose[i];
  return { dose, exposure, print, iou: TL.iou(print, target), meanDose: s / dose.length, ms };
}

self.onmessage = (ev) => {
  const { id, target, preset, err, which } = ev.data;
  const p = TL.PRESETS[preset];
  const sim = new TL.Twin(p);                 // the planner only sees the nominal process
  const lab = new TL.Twin(actualProcess(p, err || {}));
  const t = Float64Array.from(target);

  if (!which || which === 'host') {
    const t0 = performance.now();
    const dose = TL.hostPhysics(sim, t);
    self.postMessage({ id, kind: 'host', ...evaluate(sim, lab, t, dose, performance.now() - t0) });
  }
  if (!which || which === 'ours') {
    const t0 = performance.now();
    const res = TL.marginSolve(sim, t, {
      onIter: (it, f, x) => {
        // Show the print and score so far: the IoU usually settles well before the last iteration.
        if (it > 0 && it % 20 === 0) self.postMessage({ id, kind: 'progress', it, ...evaluate(sim, lab, t, x, performance.now() - t0) });
      },
    });
    self.postMessage({ id, kind: 'ours', iterations: res.iterations, ...evaluate(sim, lab, t, res.dose, performance.now() - t0) });
  }
};
