import test from 'node:test';
import assert from 'node:assert/strict';
import {
  clusterSpectralEntities,
  computeMasterMaps,
  computeSavGolDerivative,
  destripeHorizontal,
  detectDefectsDoG,
  detectInGapPeaks,
  detectInGapWindows,
  estimateSubGapWindowFromTerrace,
  extractAnnulusIVAndCNR,
  invertHotColormap,
  parseScanFilename,
  phaseCrossCorrelation2D,
  runCompletePipeline,
} from './dsp';
import { computeRadialProfileMap } from './radial';
import {
  DEFAULT_PIPELINE_PARAMS,
  type AlignedBiasFrame,
  type BiasPairInput,
  type SpectrumPoint,
} from './types';
import { buildSessionJson } from '../utils/export';

function makeGaussianImage(
  size: number,
  blobs: Array<{ cx: number; cy: number; amp: number; sigma: number }>,
  base = 0.5
): Float32Array {
  const img = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let v = base;
      for (const b of blobs) {
        const d2 = (x - b.cx) ** 2 + (y - b.cy) ** 2;
        v += b.amp * Math.exp(-d2 / (2 * b.sigma * b.sigma));
      }
      img[y * size + x] = Math.max(0, Math.min(1, v));
    }
  }
  return img;
}

test('parseScanFilename parses MoS2 positive, zero, and negative bias filenames', () => {
  const pos = parseScanFilename('MoS2_0024__pos2p000V_a944183b.png');
  assert.ok(pos);
  assert.equal(pos.scanIndex, 24);
  assert.equal(pos.biasV, 2.0);

  const zero = parseScanFilename('MoS2_0064__neg0p000V_707b841a.png');
  assert.ok(zero);
  assert.equal(zero.scanIndex, 64);
  assert.equal(zero.biasV, 0);

  const neg = parseScanFilename('MoS2_0105__neg2p000V_c3ccb9d6.png');
  assert.ok(neg);
  assert.equal(neg.scanIndex, 105);
  assert.equal(neg.biasV, -2.0);
});

test('invertHotColormap exactly inverts matplotlib hot ramp endpoints and knees', () => {
  assert.equal(invertHotColormap(0, 0, 0), 0);
  assert.ok(Math.abs(invertHotColormap(255, 0, 0) - 0.375) < 1e-6);
  assert.ok(Math.abs(invertHotColormap(255, 255, 0) - 0.75) < 1e-6);
  assert.equal(invertHotColormap(255, 255, 255), 1);
});

test('phaseCrossCorrelation2D accurately recovers known 2D sub-pixel translation', () => {
  const size = 64;
  const ref = makeGaussianImage(size, [
    { cx: 22, cy: 20, amp: 0.4, sigma: 3.5 },
    { cx: 44, cy: 42, amp: 0.35, sigma: 4.0 },
  ], 0.1);
  const dxTrue = 4.3;
  const dyTrue = -2.7;
  const mov = makeGaussianImage(size, [
    { cx: 22 + dxTrue, cy: 20 + dyTrue, amp: 0.4, sigma: 3.5 },
    { cx: 44 + dxTrue, cy: 42 + dyTrue, amp: 0.35, sigma: 4.0 },
  ], 0.1);

  const res = phaseCrossCorrelation2D(ref, mov, size, 12);
  assert.ok(Math.abs(res.dx - dxTrue) < 0.35, `expected dx~${dxTrue}, got ${res.dx}`);
  assert.ok(Math.abs(res.dy - dyTrue) < 0.35, `expected dy~${dyTrue}, got ${res.dy}`);
  assert.ok(res.quality > 0.75, `expected high quality, got ${res.quality}`);
});

test('destripeHorizontal suppresses row-to-row DC offsets while keeping defect contrast', () => {
  const size = 64;
  const clean = makeGaussianImage(size, [{ cx: 32, cy: 32, amp: -0.35, sigma: 3.5 }], 0.55);
  const striped = new Float32Array(clean);
  for (let y = 0; y < size; y++) {
    const offset = y % 2 === 0 ? 0.15 : -0.15;
    for (let x = 0; x < size; x++) {
      striped[y * size + x] = Math.max(0, Math.min(1, striped[y * size + x] + offset));
    }
  }
  const fixed = destripeHorizontal(striped, size);
  // Compare background row variance before vs after
  const rowDiffBefore = Math.abs(striped[5 * size + 5] - striped[6 * size + 5]);
  const rowDiffAfter = Math.abs(fixed[5 * size + 5] - fixed[6 * size + 5]);
  assert.ok(rowDiffAfter < rowDiffBefore * 0.1, `row diff should collapse: ${rowDiffAfter} vs ${rowDiffBefore}`);
  // Defect core remains much darker than terrace
  const defectDrop = fixed[5 * size + 5] - fixed[32 * size + 32];
  assert.ok(defectDrop > 0.25, `defect contrast preserved: ${defectDrop}`);
});

test('detectDefectsDoG pinpoints two synthetic defects cleanly', () => {
  const size = 128;
  const master = makeGaussianImage(size, [
    { cx: 85, cy: 44, amp: 0.85, sigma: 4.5 },
    { cx: 36, cy: 86, amp: 0.75, sigma: 5.5 },
  ], 0.05);

  const detected = detectDefectsDoG(master, size, 86.0, 2.5, 14.0);
  assert.equal(detected.length, 2);
  // Sorted by yNm ascending -> first is (85, 44), second is (36, 86)
  assert.ok(Math.abs(detected[0].xPx - 85) < 1.5);
  assert.ok(Math.abs(detected[0].yPx - 44) < 1.5);
  assert.ok(Math.abs(detected[1].xPx - 36) < 1.5);
  assert.ok(Math.abs(detected[1].yPx - 86) < 1.5);
});

test('computeSavGolDerivative matches exact analytical derivative of quadratic curve', () => {
  // I(V) = 0.5 * V^2 - 0.3 * V + 0.1  =>  dI/dV = 1.0 * V - 0.3
  const voltages: number[] = [];
  const values: number[] = [];
  for (let i = 0; i <= 20; i++) {
    const v = Number((2.0 - i * 0.2).toFixed(2));
    voltages.push(v);
    values.push(0.5 * v * v - 0.3 * v + 0.1);
  }
  const { smoothed, derivative } = computeSavGolDerivative(voltages, values, 5);
  // Interior points should be exact for quadratic polynomial
  for (let i = 3; i < voltages.length - 3; i++) {
    const expectedDeriv = 1.0 * voltages[i] - 0.3;
    assert.ok(
      Math.abs(derivative[i] - expectedDeriv) < 1e-3,
      `at V=${voltages[i]}, got ${derivative[i]}, expected ${expectedDeriv}`
    );
    assert.ok(Math.abs(smoothed[i] - values[i]) < 1e-3);
  }
});

test('extractAnnulusIVAndCNR flags low-CNR frames and overlapping annuli accurately', () => {
  const size = 64;
  const fovNm = 86.0;
  // Frame 0: strong defect at (32, 32). Frame 1: flat noise-like terrace (zero contrast)
  const strongImg = makeGaussianImage(size, [{ cx: 32, cy: 32, amp: -0.45, sigma: 3.5 }], 0.6);
  // Add small deterministic ripple to strongImg background so sigma_bg > 0
  for (let i = 0; i < strongImg.length; i++) {
    strongImg[i] += ((i % 5) - 2) * 0.01;
  }
  const flatImg = new Float32Array(size * size);
  for (let i = 0; i < flatImg.length; i++) {
    flatImg[i] = 0.5 + (((i * 37) % 11) - 5) * 0.025;
  }

  const frames: AlignedBiasFrame[] = [
    {
      biasV: 1.5,
      size,
      raw1: strongImg,
      raw2: strongImg,
      aligned: strongImg,
      drift: {
        biasV: 1.5,
        intraDxNm: 0,
        intraDyNm: 0,
        intraPeakQuality: 1,
        repeatNoiseStd: 0.01,
        cumDxNm: 0,
        cumDyNm: 0,
        interConfidence: 1,
        interpolated: false,
        registrationSource: 'current',
      },
    },
    {
      biasV: 0.0,
      size,
      raw1: flatImg,
      raw2: flatImg,
      aligned: flatImg,
      drift: {
        biasV: 0.0,
        intraDxNm: 0,
        intraDyNm: 0,
        intraPeakQuality: 0,
        repeatNoiseStd: 0.02,
        cumDxNm: 0,
        cumDyNm: 0,
        interConfidence: 0,
        interpolated: true,
        registrationSource: 'interpolated',
      },
    },
  ];

  // Place a second defect close enough to trigger overlap flag
  const centers = [
    { id: 'D1', xPx: 32, yPx: 32 },
    { id: 'D2', xPx: 42, yPx: 32 }, // 10 px ~ 13.4 nm < r3(15) + r2(8.5)
  ];

  const { rawSpectrum, overlappingNeighborIds } = extractAnnulusIVAndCNR(
    frames,
    32,
    32,
    centers,
    'D1',
    fovNm,
    DEFAULT_PIPELINE_PARAMS
  );

  assert.equal(rawSpectrum[0].reliable, true);
  assert.ok(rawSpectrum[0].cnr > 4.0);
  assert.ok(rawSpectrum[0].iDiff < -0.2);
  assert.equal(rawSpectrum[1].reliable, false);
  assert.deepEqual(overlappingNeighborIds, ['D2']);
});

test('clusterSpectralEntities cleanly separates distinct defect spectral species', () => {
  const speciesA = [1, 1, 1, -0.5, -0.5];
  const speciesB = [-1, -1, -1, 0.8, 0.8];
  const terrace = [0, 0, 0, 0, 0];
  const matrix = [
    speciesA,
    speciesA.map((v) => v * 0.95),
    speciesB,
    terrace,
    terrace.map((v) => v + 0.01),
  ];

  const { assignments, coords2D, varianceExplained } = clusterSpectralEntities(matrix, 3);
  assert.equal(assignments[0], assignments[1]);
  assert.equal(assignments[3], assignments[4]);
  assert.notEqual(assignments[0], assignments[2]);
  assert.notEqual(assignments[0], assignments[3]);
  assert.equal(coords2D.length, 5);
  assert.ok(varianceExplained[0] + varianceExplained[1] > 0.9);
});

test('runCompletePipeline executes all 4 modules end-to-end on synthetic drifting stack', () => {
  const size = 64;
  const biases = [2.0, 1.5, 1.0, 0.5, 0.0, -0.4, -1.0, -2.0];
  const pairs: BiasPairInput[] = biases.map((biasV, idx) => {
    const driftX = idx * 0.6;
    const driftY = idx * 0.3;
    const amp1 = biasV > 0.2 ? -0.45 : biasV === -0.4 ? 0.35 : biasV === -2.0 ? -0.25 : 0;
    const amp2 = biasV > 0.2 ? -0.4 : biasV === -2.0 ? -0.42 : 0;
    const s1 = makeGaussianImage(size, [
      { cx: 42 + driftX, cy: 20 + driftY, amp: amp1, sigma: 3.0 },
      { cx: 18 + driftX, cy: 44 + driftY, amp: amp2, sigma: 3.5 },
    ], 0.55);
    const s2 = makeGaussianImage(size, [
      { cx: 42 + driftX + 0.3, cy: 20 + driftY, amp: amp1, sigma: 3.0 },
      { cx: 18 + driftX + 0.3, cy: 44 + driftY, amp: amp2, sigma: 3.5 },
    ], 0.55);
    return {
      biasV,
      scan1: { meta: { filename: `s1_${biasV}V.png`, url: '', scanIndex: idx * 2, biasV, scanOrderInBias: 1 }, size, data: s1 },
      scan2: { meta: { filename: `s2_${biasV}V.png`, url: '', scanIndex: idx * 2 + 1, biasV, scanOrderInBias: 2 }, size, data: s2 },
    };
  });

  const out = runCompletePipeline(pairs, 86.0, DEFAULT_PIPELINE_PARAMS);
  assert.equal(out.biasCount, 8);
  assert.equal(out.frameCount, 16);
  assert.equal(out.defects.length, 2);
  assert.equal(out.sweepOrder, 'descending');
  // Defect 1 had contrast inversion at -0.4 V
  assert.ok(out.defects.some((d) => d.contrastInversion));
  assert.ok(out.defects.some((d) => d.inGapWindows.length >= 1));
  assert.ok(out.defects[0].morphology.fwhmNm > 0);
  assert.ok(out.defects[0].morphology.jointClassification.length > 0);
  assert.ok(out.clusters.length >= 2);
});

test('runCompletePipeline tracks Dataset 3 (10 nm) broad defect with masked destriping and mid-gap inversion', async () => {
  const { getParamsForFov } = await import('./types');
  const size = 96;
  const fovNm = 10.0;
  const nmPerPx = fovNm / size;
  // Forward sweep +2.0 -> -2.0 V, 21 steps, single broad 4 nm defect (sigma ~ 1.8 nm)
  const biases = Array.from({ length: 21 }, (_, i) => Number((2.0 - i * 0.2).toFixed(2)));
  const pairs: BiasPairInput[] = biases.map((biasV, idx) => {
    const driftX = (idx / 20) * 1.4 / nmPerPx;
    const driftY = -(idx / 20) * 1.6 / nmPerPx;
    const amp =
      biasV >= 0.4
        ? -0.36
        : biasV <= -0.2 && biasV >= -0.6
          ? 0.34
          : biasV <= -1.6
            ? -0.28
            : 0.0;
    const sigmaPx = 1.8 / nmPerPx;
    const makeFrame = (dxPx: number) => {
      const img = makeGaussianImage(
        size,
        [{ cx: 5.0 / nmPerPx + driftX + dxPx, cy: 5.8 / nmPerPx + driftY, amp, sigma: sigmaPx }],
        0.55
      );
      // Add strong horizontal row striping like real cAFM
      for (let y = 0; y < size; y++) {
        const stripe = ((y * 17) % 7 - 3) * 0.025;
        for (let x = 0; x < size; x++) {
          img[y * size + x] = Math.max(0, Math.min(1, img[y * size + x] + stripe));
        }
      }
      return img;
    };
    return {
      biasV,
      scan1: {
        meta: { filename: `MoS2_${481 + idx * 2}.png`, url: '', scanIndex: 481 + idx * 2, biasV, scanOrderInBias: 1 },
        size,
        data: makeFrame(0),
      },
      scan2: {
        meta: { filename: `MoS2_${482 + idx * 2}.png`, url: '', scanIndex: 482 + idx * 2, biasV, scanOrderInBias: 2 },
        size,
        data: makeFrame(0.6),
      },
    };
  });

  const out = runCompletePipeline(pairs, fovNm, getParamsForFov(fovNm));
  assert.equal(out.sweepOrder, 'descending');
  assert.equal(out.defects.length, 1, `Expected 1 broad defect on 10 nm Dataset 3, got ${out.defects.length}`);
  assert.ok(out.defects[0].maxCnr >= 3.0, `Expected high CNR, got ${out.defects[0].maxCnr}`);
  assert.equal(out.defects[0].contrastInversion, true, 'Expected mid-gap contrast inversion');
  assert.ok(
    out.defects[0].inGapWindows.some((w) => w.polarityInverted && w.startV <= -0.2 && w.endV >= -0.6),
    'Expected detected polarity-inverted in-gap bias range'
  );
  assert.ok(out.defects[0].morphology.fovFraction >= 0.2, 'Expected broad halo morphology');
  assert.equal(out.clusters.length, 2, 'Single defect should cluster cleanly into Defect vs Terrace');
});

test('runCompletePipeline tracks Dataset 4 (10 nm) reverse sweep (-2V -> +2V) with large drift and border-adjacent defect', async () => {
  const { getParamsForFov } = await import('./types');
  const size = 96;
  const fovNm = 10.0;
  const nmPerPx = fovNm / size;
  // Reverse sweep -2.0 -> +2.0 V, defect starting near bottom edge (y=8.2 nm) drifting 3.2 nm upward!
  const biases = Array.from({ length: 21 }, (_, i) => Number((-2.0 + i * 0.2).toFixed(2)));
  const pairs: BiasPairInput[] = biases.map((biasV, idx) => {
    const frac = idx / 20;
    const driftX = (frac * 1.2) / nmPerPx;
    const driftY = -(frac * 3.0) / nmPerPx;
    const amp =
      biasV >= 0.4
        ? -0.35
        : biasV <= -0.3 && biasV >= -0.8
          ? 0.36
          : biasV <= -1.4
            ? -0.30
            : 0.0;
    const sigmaPx = 1.65 / nmPerPx;
    const s1 = makeGaussianImage(
      size,
      [{ cx: 4.6 / nmPerPx + driftX, cy: 8.2 / nmPerPx + driftY, amp, sigma: sigmaPx }],
      0.54
    );
    const s2 = makeGaussianImage(
      size,
      [{ cx: 4.6 / nmPerPx + driftX + 0.5, cy: 8.2 / nmPerPx + driftY, amp, sigma: sigmaPx }],
      0.54
    );
    return {
      biasV,
      scan1: {
        meta: { filename: `MoS2_${563 + idx * 2}.png`, url: '', scanIndex: 563 + idx * 2, biasV, scanOrderInBias: 1 },
        size,
        data: s1,
      },
      scan2: {
        meta: { filename: `MoS2_${564 + idx * 2}.png`, url: '', scanIndex: 564 + idx * 2, biasV, scanOrderInBias: 2 },
        size,
        data: s2,
      },
    };
  });

  const out = runCompletePipeline(pairs, fovNm, getParamsForFov(fovNm));
  assert.equal(out.sweepOrder, 'ascending');
  assert.equal(out.defects.length, 1, `Expected 1 tracked defect on Dataset 4, got ${out.defects.length}`);
  assert.ok(out.defects[0].maxCnr >= 2.5, `Expected reliable border-safe CNR, got ${out.defects[0].maxCnr}`);
  assert.equal(out.defects[0].contrastInversion, true, 'Expected polarity inversion on Dataset 4 reverse sweep');
  const maxDriftNm = out.frames.reduce(
    (m, f) => Math.max(m, Math.hypot(f.drift.cumDxNm, f.drift.cumDyNm)),
    0
  );
  assert.ok(maxDriftNm >= 1.8, `Expected large cumulative drift recovery >= 1.8 nm, got ${maxDriftNm}`);
});

test('destripeHorizontal preserves out-of-[0,1] physical range when clampUnit is false', () => {
  const size = 32;
  const img = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    const streak = y % 2 === 0 ? 0.5 : -0.5;
    for (let x = 0; x < size; x++) {
      const bump = Math.hypot(x - 16, y - 16) < 4 ? 1.8 : 0;
      img[y * size + x] = -4.0 + streak + bump;
    }
  }
  const leveled = destripeHorizontal(img, size, false, false);
  assert.ok(leveled[2 * size + 2] < -2.0, `negative nm baseline preserved, got ${leveled[2 * size + 2]}`);
  assert.ok(Math.abs(leveled[2 * size + 2] - leveled[3 * size + 2]) < 1e-3, 'row streak removed');
  assert.ok(leveled[16 * size + 16] - leveled[2 * size + 2] > 1.5, 'bump height preserved');

  const leveledBroad = destripeHorizontal(img, size, true, false);
  assert.ok(leveledBroad[2 * size + 2] < -2.0, 'broad-feature mode preserves negative nm baseline');
  assert.ok(leveledBroad[16 * size + 16] - leveledBroad[2 * size + 2] > 1.5, 'broad-feature bump preserved');
});

test('detectInGapPeaks adapts threshold to unit (nA vs norm) and noise floor', () => {
  const makePt = (biasV: number, dIdV: number): SpectrumPoint => ({
    biasV,
    iDefect: 0,
    iBg: 0,
    sigmaBg: 0.05,
    iDiff: 0.1,
    cnr: 3.0,
    reliable: true,
    iDiffSmooth: 0.1,
    dIdV,
    normConductance: 0,
  });
  const mildSpectrum = [
    makePt(-0.6, 0.05),
    makePt(-0.4, 0.28),
    makePt(-0.2, 0.05),
  ];
  assert.equal(detectInGapPeaks(mildSpectrum, 'norm').length, 1);
  assert.equal(detectInGapPeaks(mildSpectrum, 'nA').length, 0);

  const noisyNaSpectrum = [
    makePt(-1.0, 1.0),
    makePt(-0.8, 1.0),
    makePt(-0.6, 1.0),
    makePt(-0.4, 1.3),
    makePt(-0.2, 1.0),
    makePt(0.0, 1.0),
    makePt(0.2, 1.0),
  ];
  assert.equal(detectInGapPeaks(noisyNaSpectrum, 'nA').length, 0);
});

test('computeMasterMaps masks shifted-out border strips using exact fovNm shifts', () => {
  const size = 32;
  const fovNm = 32; // 1 nm/px
  const makeFrame = (biasV: number, cumDxNm: number, val: number): AlignedBiasFrame => {
    const aligned = new Float32Array(size * size).fill(0.5);
    // Inject non-constant noise in the shifted-out right strip (x >= 26)
    for (let y = 0; y < size; y++) {
      for (let x = 26; x < size; x++) {
        aligned[y * size + x] = val + (x - 26) * 0.02;
      }
      // Also a real varying Gaussian defect inside the valid overlap at (12, 16)
      for (let x = 0; x < 24; x++) {
        const g = Math.exp(-((x - 12) ** 2 + (y - 16) ** 2) / (2 * 2.5 * 2.5));
        aligned[y * size + x] += (val - 0.5) * g;
      }
    }
    return {
      biasV,
      size,
      raw1: aligned,
      raw2: aligned,
      aligned,
      drift: {
        biasV,
        intraDxNm: 0,
        intraDyNm: 0,
        intraPeakQuality: 1,
        repeatNoiseStd: 0,
        cumDxNm,
        cumDyNm: 0,
        interConfidence: 1,
        interpolated: false,
        registrationSource: 'current',
      },
    };
  };
  // cumDxNm = +6 nm -> shiftX = -6 px -> valid x is [0, 25]
  const frames = [
    makeFrame(-1.0, 6, 0.2),
    makeFrame(-0.5, 6, 0.8),
    makeFrame(0.0, 6, 0.2),
    makeFrame(0.5, 6, 0.8),
  ];
  const maps = computeMasterMaps(frames, fovNm);
  assert.equal(maps.std[16 * size + 30], 0, 'shifted-out border pixel should be masked to 0');
  assert.ok(maps.std[16 * size + 12] > 0.5, 'valid interior varying pixel should remain prominent');
});

test('extractAnnulusIVAndCNR reports per-defect Scan 1/2 repeat uncertainty', () => {
  const size = 64;
  const fovNm = 64;
  const s1 = makeGaussianImage(size, [{ cx: 32, cy: 32, amp: 0.4, sigma: 3.5 }], 0.2);
  const s2 = makeGaussianImage(size, [{ cx: 32, cy: 32, amp: 0.2, sigma: 3.5 }], 0.2);
  const avg = new Float32Array(size * size);
  for (let i = 0; i < avg.length; i++) avg[i] = 0.5 * (s1[i] + s2[i]);

  const frame: AlignedBiasFrame = {
    biasV: -0.4,
    size,
    raw1: s1,
    raw2: s2,
    aligned: avg,
    alignedScan1: s1,
    alignedScan2: s2,
    drift: {
      biasV: -0.4,
      intraDxNm: 0,
      intraDyNm: 0,
      intraPeakQuality: 1,
      repeatNoiseStd: 0,
      cumDxNm: 0,
      cumDyNm: 0,
      interConfidence: 1,
      interpolated: false,
      registrationSource: 'current',
    },
  };
  const { rawSpectrum } = extractAnnulusIVAndCNR(
    [frame],
    32,
    32,
    [{ id: 'D1', xPx: 32, yPx: 32 }],
    'D1',
    fovNm,
    DEFAULT_PIPELINE_PARAMS
  );
  const pt = rawSpectrum[0];
  assert.ok(pt.iDiffScan1 !== undefined && pt.iDiffScan2 !== undefined && pt.repeatErr !== undefined);
  assert.ok(pt.iDiffScan1! > pt.iDiffScan2!, 'Scan 1 has stronger contrast than Scan 2');
  const expectedErr = 0.5 * Math.abs(pt.iDiffScan1! - pt.iDiffScan2!);
  assert.ok(Math.abs(pt.repeatErr! - expectedErr) < 1e-3);
});

test('extractAnnulusIVAndCNR flags local ±20 nA saturation without penalizing distant rail pixels', () => {
  const size = 64;
  const fovNm = 64;
  const makePhysFrame = (biasV: number, satAtCore: boolean): AlignedBiasFrame => {
    const phys = new Float32Array(size * size).fill(1.0);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const d = Math.hypot(x - 32, y - 32);
        if (d <= 3) phys[y * size + x] = satAtCore ? 20.0 : 5.0;
        if (!satAtCore && x < 4 && y < 4) phys[y * size + x] = 20.0; // distant pixel
      }
    }
    const norm = new Float32Array(size * size);
    for (let i = 0; i < phys.length; i++) norm[i] = phys[i] / 20.0;
    return {
      biasV,
      size,
      raw1: norm,
      raw2: norm,
      aligned: norm,
      physicalAlignedNa: phys,
      isSaturated: true,
      drift: {
        biasV,
        intraDxNm: 0,
        intraDyNm: 0,
        intraPeakQuality: 1,
        repeatNoiseStd: 0,
        cumDxNm: 0,
        cumDyNm: 0,
        interConfidence: 1,
        interpolated: false,
        registrationSource: 'current',
      },
    };
  };
  const { rawSpectrum } = extractAnnulusIVAndCNR(
    [makePhysFrame(1.8, false), makePhysFrame(2.0, true)],
    32,
    32,
    [{ id: 'D1', xPx: 32, yPx: 32 }],
    'D1',
    fovNm,
    DEFAULT_PIPELINE_PARAMS
  );
  assert.equal(rawSpectrum[0].localSaturated, false, 'distant saturation should not flag defect locally');
  assert.equal(rawSpectrum[0].reliable, true);
  assert.equal(rawSpectrum[1].localSaturated, true, 'core saturation should flag defect locally');
  assert.equal(rawSpectrum[1].reliable, false, 'locally saturated point should be marked unreliable');
  assert.ok((rawSpectrum[1].coreSaturatedFraction ?? 0) > 0.2);
});

test('computeSavGolDerivative recovers exact quadratic derivative on non-uniform and masked grids', () => {
  // I(V) = 0.5 * V^2 - 0.3 * V + 0.1  =>  dI/dV = V - 0.3
  const voltages = [-2.0, -1.7, -1.1, -0.8, -0.2, 0.0, 0.5, 1.2, 1.9];
  const values = voltages.map((v) => 0.5 * v * v - 0.3 * v + 0.1);
  const { smoothed, derivative } = computeSavGolDerivative(voltages, values, 5);
  for (let i = 0; i < voltages.length; i++) {
    const v = voltages[i];
    assert.ok(Math.abs(smoothed[i] - values[i]) < 1e-3, `smoothed mismatch at V=${v}`);
    assert.ok(Math.abs(derivative[i] - (v - 0.3)) < 1e-3, `deriv mismatch at V=${v}: got ${derivative[i]}`);
  }

  // Corrupt one point and mask it out as saturated; local fit should still recover the smooth quadratic
  const corrupt = [...values];
  corrupt[4] = 99.0;
  const mask = voltages.map((_, i) => i !== 4);
  const resMasked = computeSavGolDerivative(voltages, corrupt, 5, mask);
  assert.ok(Math.abs(resMasked.smoothed[4] - values[4]) < 1e-3, 'masked outlier should be interpolated');
  assert.ok(Math.abs(resMasked.derivative[4] - (voltages[4] - 0.3)) < 1e-3, 'masked derivative should stay exact');
});

test('compareSweepHysteresis aligns shifted opposite sweeps, matches defects, and rejects FOV mismatch', async () => {
  const { compareSweepHysteresis } = await import('./hysteresis');
  const size = 64;
  const fovNm = 64;
  const biases = [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5];

  const makeSweep = (shiftX: number, hystOffset: number, ascending: boolean): BiasPairInput[] => {
    const ordered = ascending ? [...biases] : [...biases].reverse();
    return ordered.map((biasV, idx) => {
      const amp = (biasV < 0 ? 0.35 : -0.35) + hystOffset;
      const img = makeGaussianImage(size, [{ cx: 30 + shiftX, cy: 32, amp, sigma: 3.5 }], 0.5);
      return {
        biasV,
        scan1: {
          meta: { filename: `s_${idx * 2}.png`, url: '', scanIndex: idx * 2, biasV, scanOrderInBias: 1 },
          size,
          data: img,
        },
        scan2: null,
      };
    });
  };

  const sweepA = runCompletePipeline(makeSweep(0, 0, false), fovNm, DEFAULT_PIPELINE_PARAMS);
  const sweepB = runCompletePipeline(makeSweep(4, 0.08, true), fovNm, DEFAULT_PIPELINE_PARAMS);
  const cmp = compareSweepHysteresis(sweepA, sweepB);
  assert.equal(cmp.compatible, true);
  assert.ok(Math.abs(cmp.shiftDxNm - 4) < 1.0, `expected shiftDxNm~4, got ${cmp.shiftDxNm}`);
  assert.equal(cmp.pairs.length, 1);
  assert.ok(cmp.pairs[0].rmsHysteresis > 0.02, 'hysteresis offset should be measured');
  assert.ok((cmp.pairs[0].pearsonR ?? 0) > 0.9, `expected high correlation, got ${cmp.pairs[0].pearsonR}`);

  const smallFov = { ...sweepB, fovNm: 10 };
  assert.equal(compareSweepHysteresis(sweepA, smallFov).compatible, false);
});

test('clusterSpectralEntities computes silhouette score for well-separated clusters', () => {
  const feats = [
    [0, 0],
    [0.1, -0.1],
    [-0.1, 0.1],
    [10, 10],
    [10.1, 9.9],
    [9.9, 10.1],
  ];
  const res = clusterSpectralEntities(feats, 2);
  assert.ok(res.silhouetteScore !== null && res.silhouetteScore > 0.9, `expected s > 0.9, got ${res.silhouetteScore}`);
  assert.equal(clusterSpectralEntities(feats, 1).silhouetteScore, null);
});

test('estimateSubGapWindowFromTerrace and detectInGapWindows respect custom band-edge bounds', () => {
  const voltages = Array.from({ length: 41 }, (_, i) => Number((-2.0 + i * 0.1).toFixed(1)));
  // Diode-like terrace current with flat gap in [-1.2, +0.5] V
  const terraceI = voltages.map((v) =>
    v <= -1.3 ? -5 * (-v - 1.2) : v >= 0.6 ? 5 * (v - 0.5) : 0.02 * v
  );
  const [vMin, vMax] = estimateSubGapWindowFromTerrace(voltages, terraceI, -1.75, 0.9);
  assert.ok(vMin <= -1.2 && vMin >= -1.5, `expected vMin near -1.3, got ${vMin}`);
  assert.ok(vMax >= 0.5 && vMax <= 0.8, `expected vMax near +0.6, got ${vMax}`);

  // Feature at +1.4 V is ignored under MoS2 default [-1.75, 0.90] but detected when window expands to +1.6 V
  const spec: SpectrumPoint[] = voltages.map((v) => {
    const isFeat = Math.abs(v - 1.4) <= 0.11;
    return {
      biasV: v,
      iDefect: isFeat ? 2.0 : 0,
      iBg: 0,
      sigmaBg: 0.1,
      iDiff: isFeat ? 2.0 : 0,
      cnr: isFeat ? 4.0 : 0.2,
      reliable: isFeat,
      iDiffSmooth: isFeat ? 2.0 : 0,
      dIdV: isFeat ? 2.0 : 0,
      normConductance: 0,
    };
  });
  assert.equal(detectInGapWindows(spec, 'nA', -1.75, 0.9).length, 0);
  const wide = detectInGapWindows(spec, 'nA', -1.75, 1.6);
  assert.ok(wide.length >= 1 && Math.abs(wide[0].peakV - 1.4) <= 0.15);
});

test('computeRadialProfileMap decreases monotonically for a centered Gaussian, respects overlap bounds, and supports delta subtraction', () => {
  const size = 64;
  const fovNm = 64; // 1 nm/px
  const cx = 32;
  const cy = 32;
  const bgLevel = 0.25;
  const blob = makeGaussianImage(size, [{ cx, cy, amp: 0.6, sigma: 6 }], bgLevel);

  const makeFrame = (biasV: number, cumDxNm: number, cumDyNm: number, data = blob): AlignedBiasFrame => ({
    biasV,
    size,
    raw1: data,
    raw2: data,
    aligned: data,
    drift: {
      biasV,
      intraDxNm: 0,
      intraDyNm: 0,
      intraPeakQuality: 1,
      repeatNoiseStd: 0,
      cumDxNm,
      cumDyNm,
      interConfidence: 1,
      interpolated: false,
      registrationSource: 'current',
    },
  });

  // Intentionally unsorted input biases to verify ascending sort
  const frames = [makeFrame(1.0, 0, 0), makeFrame(-1.0, 0, 0)];
  const defect = { id: 'D1', masterXPx: cx, masterYPx: cy };
  const bins = 12;
  const res = computeRadialProfileMap(frames, defect, fovNm, 24, bins);

  assert.deepEqual(res.biasesV, [-1.0, 1.0]);
  assert.equal(res.radiiNm.length, bins);
  assert.equal(res.unit, 'norm');

  // Row 0 (-1.0 V) should decrease monotonically with radius r
  for (let b = 1; b < bins; b++) {
    const prev = res.matrix[b - 1];
    const curr = res.matrix[b];
    assert.ok(Number.isFinite(prev) && Number.isFinite(curr));
    assert.ok(prev >= curr - 1e-3, `expected monotonic decrease at bin ${b}: ${prev} -> ${curr}`);
  }

  // Delta subtraction using outer bins [18, 24] nm should bring outer bins near 0 while keeping core > 0
  const delta = computeRadialProfileMap(frames, defect, fovNm, 24, bins, {
    subtractBg: true,
    bgInnerNm: 18,
    bgOuterNm: 24,
  });
  assert.ok(delta.matrix[0] > 0.45, `expected strong positive core delta, got ${delta.matrix[0]}`);
  assert.ok(Math.abs(delta.matrix[bins - 1]) < 0.02, `expected near-zero outer delta, got ${delta.matrix[bins - 1]}`);

  // Shifted-out overlap bounds: defect near right edge (x=58) with cumDxNm=+20 shifts valid X to [0, 43]
  const shiftedFrame = makeFrame(0.0, 20, 0);
  const edgeDefect = { id: 'D_edge', masterXPx: 58, masterYPx: 32 };
  const shifted = computeRadialProfileMap([shiftedFrame], edgeDefect, fovNm, 10, 10);
  for (let b = 0; b < 10; b++) {
    assert.ok(Number.isNaN(shifted.matrix[b]), `expected NaN for out-of-overlap bin ${b}, got ${shifted.matrix[b]}`);
  }
});

test('buildSessionJson outputs valid JSON with params, defects, drift, and no raw Float32Array buffers', () => {
  const size = 32;
  const fovNm = 32;
  const img = makeGaussianImage(size, [{ cx: 16, cy: 16, amp: 0.45, sigma: 2.5 }], 0.2);
  const pairs: BiasPairInput[] = [-1.0, 0.0, 1.0].map((biasV, i) => ({
    biasV,
    scan1: {
      meta: { filename: `f_${i}.png`, url: '', scanIndex: i, biasV, scanOrderInBias: 1 },
      size,
      data: img,
    },
    scan2: null,
  }));
  const params = { ...DEFAULT_PIPELINE_PARAMS, r1CoreNm: 2, r2InnerNm: 4, r3OuterNm: 8 };
  const output = runCompletePipeline(pairs, fovNm, params, []);
  const raw = buildSessionJson({
    output,
    datasetLabel: 'Test Stack',
    activeSource: 'png',
    params,
    manualProbes: [],
  });

  const parsed = JSON.parse(raw);
  assert.equal(parsed.datasetLabel, 'Test Stack');
  assert.equal(parsed.activeSource, 'png');
  assert.equal(parsed.fovNm, fovNm);
  assert.equal(parsed.size, size);
  assert.deepEqual(parsed.params, params);
  assert.ok(Array.isArray(parsed.drift) && parsed.drift.length === 3);
  assert.ok(Array.isArray(parsed.defects));
  assert.ok(!raw.includes('raw1'));
  assert.ok(!raw.includes('alignedScan1'));
  assert.ok(!raw.includes('physicalAlignedNa'));
  assert.ok(!raw.includes('masterMaps'));
  assert.equal(parsed.ibwConfig, undefined);
});
