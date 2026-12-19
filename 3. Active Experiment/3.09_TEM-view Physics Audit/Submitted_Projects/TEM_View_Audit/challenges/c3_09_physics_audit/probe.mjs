// First look: is the phase given to the same gold particle the same at every magnification? Are the scattering factors right?
const P = await import(process.argv[2] + '/js/physics.js');
const lam = P.wavelength(200), sig = P.sigmaOf(200); console.log('lambda', lam, 'sigma', sig);
for (const id of ['au', 'gr', 'sto']) { const s = P.SPECIMENS[id]; console.log(id, 'period', s.period, 'atoms', s.atoms.x.length);
  for (const part of ['cryst']) for (const fov of [5, 10, 20, 40, 80]) { const dx = fov * 10 / 224, n = 256, half = 20;
    const m = P.projectMaps(s, { cx: 0, cy: 0, n, dx, thick: 100, part }); let a = 0, h = 0, c = 0;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const X = m.x0 + (x + .5) * dx, Y = m.y0 + (y + .5) * dx; if (Math.abs(X) < half && Math.abs(Y) < half) { a += m.phase[y * n + x]; h += m.zHi[y * n + x]; c++; } }
    console.log(' ', part, 'fov', fov, 'dx', dx.toFixed(3), 'mean phase (rad) in the same 4 nm square', (a / c * .0032).toFixed(4), 'mean zHi', (h / c).toFixed(1)); } }
for (const [k, hkls] of [['si', [[1,1,1],[2,2,0],[4,0,0]]], ['au', [[1,1,1],[2,0,0],[2,2,0]]], ['sto', [[1,0,0],[1,1,0],[2,0,0]]]]) for (const g of hkls) { const c = P.CRYST[k], F = P.structF(c, ...g); console.log(k, g.join(''), 'F', F.toFixed(2), 'xi 100 kV', (P.extinction(c, F, 100) / 10).toFixed(1), 'nm, 200 kV', (P.extinction(c, F, 200) / 10).toFixed(1)); }
