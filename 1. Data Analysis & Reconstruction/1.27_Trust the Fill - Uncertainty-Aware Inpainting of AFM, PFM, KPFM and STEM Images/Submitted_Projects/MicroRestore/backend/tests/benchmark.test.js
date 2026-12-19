import { test } from 'node:test';
import assert from 'node:assert/strict';
import { aggregateCases } from '../scripts/benchmark.js';
import { reserveObserved, scoreHeld } from '../algorithms/holdout.js';
import { benchmark } from '../services/benchmark.js';
import { officialCatalog, loadOfficialSample } from '../services/official.js';
import { TYPES } from '../algorithms/masks.js';
import { reconstruct } from '../algorithms/inpainting.js';

const names = ['rmse','rmse_normalized','ssim','nll','coverage_1sigma','coverage_2sigma','error_std_corr'];
const near = (a,b) => assert.ok(Math.abs(a-b) < 1e-10 * Math.max(1,Math.abs(b)), a + ' ≠ ' + b);

test('Al promediar por caso conserva los ceros, omite nulos y registra las cantidades válidas', () => {
  const example = (rmse,nll,observed) => ({
    metrics: { rmse, nll, error_std_corr: null },
    calibration_curve: [{ sigma: 1, expected: 0.683, observed }]
  });
  const result = aggregateCases([example(0,-2,0),example(5,null,null),example(7,-4,0.5)]);
  assert.equal(result.metrics.rmse,4);
  assert.equal(result.valid_counts.rmse,3);
  assert.equal(result.metrics.nll,-3);
  assert.equal(result.valid_counts.nll,2);
  assert.equal(result.metrics.error_std_corr,null);
  assert.equal(result.valid_counts.error_std_corr,0);
  assert.deepEqual(result.calibration_curve,[{ sigma: 1, expected: 0.683, observed: 0.25 }]);
});

test('El precálculo cubre todo el catálogo y las seis máscaras, con curva global coherente', () => {
  const info = officialCatalog();
  const data = benchmark();
  assert.equal(data.method,'local');
  assert.equal(data.synthetic,info.synthetic);
  assert.ok(Number.isFinite(Date.parse(data.generated_at)));
  assert.equal(data.sample_count,info.total);
  assert.equal(data.case_count,info.total);
  assert.equal(data.sample_count,122);
  assert.equal(data.validation, 'observed_holdout');
  assert.equal(data.synthetic,false);
  assert.equal(data.source_sha256,info.source_sha256);
  assert.equal(data.metrics.ssim,null);
  assert.equal(data.valid_counts.ssim,0);
  assert.equal(data.groups.reduce((sum,g) => sum + g.held_pixels,0),data.held_pixels);
  assert.ok(Math.abs(data.held_pixels - 0.1 * data.observed_pixels) <= 0.5 * info.total);
  assert.deepEqual(data.mask_params,{ fraction: 0.1, seed: 42 });
  assert.equal(data.groups.reduce((n,g) => n + g.count,0),data.case_count);
  for (const [modality, items] of Object.entries(info.samples)) {
    if (!items.length) continue;
    const rows = data.groups.filter(g => g.modality === modality);
    assert.deepEqual(rows.map(g => g.mask_type),TYPES);
    for (const group of rows) {
      const samples = items.filter(s => s.mask_type === group.mask_type);
      assert.equal(group.count,samples.length);
      assert.ok(samples.every(s => s.mask_kind === group.mask_kind));
      const held = samples.reduce((sum, s) => sum + Math.round(0.1 * 65536 * (1 - s.missing_fraction)),0);
      assert.equal(group.held_pixels,held);
      near(group.masked_pixels_per_image,held / samples.length);
    }
  }
  for (const row of [data,...data.groups]) {
    assert.deepEqual(Object.keys(row.metrics).sort(),[...names].sort());
    for (const key of names) {
      assert.ok(row.valid_counts[key] >= 0 && row.valid_counts[key] <= (row.count ?? data.case_count));
      if (row.valid_counts[key]) assert.ok(Number.isFinite(row.metrics[key]));
      else assert.equal(row.metrics[key],null);
    }
    assert.equal(row.calibration_curve.length,13);
    let last = 0;
    for (const [i,point] of row.calibration_curve.entries()) {
      assert.equal(point.sigma,i/4);
      assert.ok(point.expected >= 0 && point.expected <= 1);
      assert.ok(point.observed >= last && point.observed <= 1);
      last = point.observed;
    }
    near(row.calibration_curve[4].observed,row.metrics.coverage_1sigma);
    near(row.calibration_curve[8].observed,row.metrics.coverage_2sigma);
  }
  // Reconstruir la media general desde grupos de distinto tamaño.
  for (const key of names) {
    const valid = data.groups.filter(g => g.valid_counts[key]);
    const count = valid.reduce((n,g) => n + g.valid_counts[key],0);
    assert.equal(data.valid_counts[key],count);
    if (count) near(data.metrics[key],valid.reduce((n,g) => n + g.metrics[key]*g.valid_counts[key],0)/count);
  }
});

test('La separación es reproducible, no reintroduce huecos ni depende de los valores reservados', async () => {
  const sample = await loadOfficialSample('stem_0000');
  const split = reserveObserved(sample);
  const unique = new Set(split.held);
  assert.equal(unique.size,Math.round((65536 - sample.missing) * 0.10));
  assert.equal(split.held.length,unique.size);
  for (const i of unique) assert.equal(sample.mask[i],0);
  assert.ok(split.input.every((v,i) => {
    const hidden = sample.mask[i] || unique.has(i);
    return split.combined[i] === Number(hidden) && (hidden ? Number.isNaN(v) : v === sample.pixels[i]);
  }));
  const changed = sample.pixels.slice();
  for (const i of unique) changed[i] = 1e10;
  assert.deepEqual(reserveObserved({ ...sample, pixels: changed }),split);
});

test('Las métricas ignoran huecos y valores fuera de la reserva, con escala del resto visible', () => {
  const split = { input:[NaN,NaN,NaN,1,5], held:[0,1] };
  const reference = [3, 7, NaN, 1, 5];
  const prediction = { mean:[2,3,NaN,NaN,NaN], sigma:[1,2,NaN,NaN,NaN] };
  const { metrics } = scoreHeld(reference, prediction, split);
  near(metrics.rmse,Math.sqrt((1 + 4 ** 2) / 2));
  near(metrics.rmse_normalized,Math.sqrt((0.25 ** 2 + 1) / 2));
  near(metrics.nll,0.5 * (Math.log(2 * Math.PI) + Math.log(0.25 * 0.5) + 2.5));
  assert.equal(metrics.ssim,null);
  near(metrics.error_std_corr,1);
  near(metrics.coverage_1sigma,0.5);
  near(metrics.coverage_2sigma,1);
  const noScale = scoreHeld(reference, prediction, { ...split, input:[NaN,NaN,NaN,1,1] });
  assert.equal(noScale.metrics.rmse_normalized,null);
  near(noScale.metrics.rmse,metrics.rmse);
  assert.equal(noScale.metrics.nll,null);
});

test('Se puede reproducir el primer grupo con sus mediciones y máscaras asignadas', async () => {
  const data = benchmark(), first = data.groups[0];
  const rows = [];
  for (const { id, mask_type } of officialCatalog().samples[first.modality]) {
    if (mask_type !== first.mask_type) continue;
    const sample = await loadOfficialSample(id);
    const split = reserveObserved(sample);
    const pred = reconstruct(split.input,split.combined);
    rows.push(scoreHeld(sample.pixels,pred,split));
  }
  const actual = aggregateCases(rows);
  assert.deepEqual(actual.valid_counts,first.valid_counts);
  for (const key of names) {
    if (actual.metrics[key] === null) assert.equal(first.metrics[key],null);
    else near(first.metrics[key],actual.metrics[key]);
  }
  assert.deepEqual(actual.calibration_curve,first.calibration_curve);
});
