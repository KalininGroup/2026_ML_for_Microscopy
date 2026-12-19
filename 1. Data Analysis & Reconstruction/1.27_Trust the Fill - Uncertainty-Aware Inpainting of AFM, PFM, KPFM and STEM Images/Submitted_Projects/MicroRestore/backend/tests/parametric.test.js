import test from 'node:test';
import assert from 'node:assert/strict';
import { buildMask } from '../algorithms/parametricMask.js';
import { TYPES, SIDE, SIZE, generateMask } from '../algorithms/masks.js';
import { ApiError } from '../utils/errorHandler.js';

function invalid(type, params) {
  assert.throws(() => buildMask(type, params), e => e instanceof ApiError && e.status === 400);
}

test('Las seis variantes conservan el patrón base y normalizan porcentajes', () => {
  for (const type of TYPES) {
    const base = buildMask(type);
    assert.equal(base.type, type);
    assert.deepEqual(base.params, { fraction: 0.20, seed: 42 });
    assert.deepEqual(base.mask, generateMask(type, 0.20, 42));
    assert.equal(base.missing, base.mask.reduce((sum, n) => sum + n, 0));
    for (const name of ['percentage', 'percent', 'porcentaje']) {
      const seeded = buildMask(type, { [name]: 12.5, seed: 0 });
      assert.deepEqual(seeded.params, { fraction: 0.125, seed: 0 });
      assert.deepEqual(seeded.mask, generateMask(type, 0.125, 0));
    }
  }
});

test('La región respeta la posición y la forma rectangular sin salir del borde', () => {
  const result = buildMask('large_region', { width: 20, height: 10, x: 236, y: 246 });
  assert.equal(result.missing, 200);
  for (let i = 0; i < SIZE; i++) {
    assert.equal(result.mask[i], Number(i % SIDE >= 236 && Math.floor(i / SIDE) >= 246));
  }
  const square = buildMask('large_region', { gap_width: 16, seed: 0xffffffff });
  assert.equal(square.params.width, 16);
  assert.equal(square.params.height, 16);
  assert.equal(square.missing, 256);
  assert.deepEqual(square, buildMask('large_region', square.params));
  assert.deepEqual(square, buildMask('large_region', { width: 16, seed: 0xffffffff }));
  assert.equal(buildMask('large_region', { x: 0, y: 0 }).params.width, Math.round(Math.sqrt(SIZE * 0.2)));
});

test('Los discos admiten radios y diámetros, incluso impares, y respetan la pérdida total', () => {
  for (const gap_width of [1, 5, 16, 64]) {
    const params = { gap_width, percentage: 75, seed: 0 };
    const result = buildMask('small_holes', params);
    assert.equal(result.missing, Math.round(SIZE * 0.75));
    assert.deepEqual(result, buildMask('small_holes', result.params));
    assert.notDeepEqual(result.mask, buildMask('small_holes', { ...params, seed: 5 }).mask);
    if (gap_width % 2 === 0) assert.deepEqual(result.mask, buildMask('small_holes', {
      seed: 0, radius: gap_width / 2, fraction: 0.75
    }).mask);
  }
});

test('Las líneas admiten bandas horizontales y recortan la última cuando haga falta', () => {
  for (const type of ['scan_lines', 'random_lines']) {
    const result = buildMask(type, { line_width: 8 });
    assert.deepEqual(result, buildMask(type, { gap_width: 8 }));
    assert.deepEqual(buildMask(type, { line_width: 1 }).mask, buildMask(type).mask);
    assert.equal(result.missing, 51 * SIDE);
    const rows = [];
    for (let i = 0; i < SIZE; i += SIDE) {
      assert.ok(result.mask.subarray(i, i + SIDE).every(n => n === result.mask[i]));
      rows.push(result.mask[i]);
    }
    assert.deepEqual(rows.join('').match(/1+/g).map(b => b.length), [8,8,8,8,8,8,3]);
    for (const percentage of [1, 20, 55, 75]) {
      const n = Math.round(percentage * SIDE / 100);
      for (const width of [2, 3, n]) {
        assert.equal(buildMask(type, { percentage, gap_width: width }).missing, n * SIDE);
      }
    }
  }
});

test('La API rechaza parámetros no válidos, confusos o incompatibles con HTTP 400', () => {
  invalid('custom', {});
  for (const params of [null, [], '20', {percentage: '10'}, {fraction: 0}, {fraction: 0.76},
    {seed: 1.2}, {seed: 4294967296}, {seed: -1}, {seed: null}, {percentage: 0.2},
    {percent: 76}, {porcentaje: 40, fraction: 0.4}, {percent: 25, percentage: 25},
    {gap_width: 5}, {spellingError: 12}, {fraction: NaN}, {percentage: Infinity}]) {
    invalid('dropped_pixels', params);
  }
  for (const params of [{width: 0}, {gap_width: 16, width: 16}, {x: -1}, {y: 255, height: 2},
    {width: 256}, {height: 257}, {width: 8, x: 249}, {height: null}]) invalid('large_region', params);
  for (const params of [{radius: 33}, {radius: 2, gap_width: 4}, {gap_width: 0}, {gap_width: 65}])
    invalid('small_holes', params);
  for (const params of [{line_width: 52}, {gap_width: 1.5}, {gap_width: 3, line_width: 4}])
    invalid('random_lines', params);
  invalid('early_stop', {line_width: 1});
});
