import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createSyntheticAsylumIbw,
  inferHackathonBiasFromFileNumber,
  parseIbwBuffer,
  parseIbwFileNumber,
  parseWaveNote,
} from './ibwParser';

test('parseIbwBuffer round-trips little-endian IBW v5 8-channel Asylum Research wave', () => {
  const buf = createSyntheticAsylumIbw({
    rows: 32,
    cols: 32,
    scanSizeNm: 85.0,
    biasV: -0.4,
    waveName: 'MoS2_0072',
    littleEndian: true,
    datasetMode: 'dataset1',
  });

  const parsed = parseIbwBuffer(buf, 'MoS2_0072.ibw');
  assert.equal(parsed.version, 5);
  assert.equal(parsed.littleEndian, true);
  assert.equal(parsed.rows, 32);
  assert.equal(parsed.cols, 32);
  assert.equal(parsed.numChannels, 8);
  assert.equal(parsed.waveName, 'MoS2_0072');
  assert.ok(Math.abs(parsed.scanSizeNm - 85.0) < 0.05);
  assert.equal(parsed.inferredBiasV, -0.4);
  assert.equal(parsed.fileNumber, 72);
  assert.equal(parsed.channels[0].kind, 'height');
  assert.equal(parsed.channels[4].kind, 'zsensor');
  assert.equal(parsed.channels[6].kind, 'current');
  assert.equal(parsed.channels[6].direction, 'trace');
  assert.equal(parsed.channels[7].direction, 'retrace');
  assert.equal(parsed.channelData[6].length, 32 * 32);
});

test('parseIbwBuffer handles big-endian IBW v5 waves identically', () => {
  const buf = createSyntheticAsylumIbw({
    rows: 24,
    cols: 24,
    scanSizeNm: 10.0,
    biasV: 1.8,
    waveName: 'MoS2_0485',
    littleEndian: false,
    datasetMode: 'dataset3',
  });

  const parsed = parseIbwBuffer(buf, 'MoS2_0485.ibw');
  assert.equal(parsed.version, 5);
  assert.equal(parsed.littleEndian, false);
  assert.equal(parsed.rows, 24);
  assert.equal(parsed.cols, 24);
  assert.equal(parsed.numChannels, 8);
  assert.ok(Math.abs(parsed.scanSizeNm - 10.0) < 0.05);
  assert.equal(parsed.inferredBiasV, 1.8);
  assert.equal(parsed.fileNumber, 485);
});

test('inferHackathonBiasFromFileNumber matches all 4 UC Merced Hackathon 3 dataset schedules', () => {
  // Dataset 1: 0024 (+2.0 V) -> 0105 (-2.0 V), 85 nm
  const d1Start = inferHackathonBiasFromFileNumber(24);
  assert.equal(d1Start?.datasetId, 'dataset1');
  assert.equal(d1Start?.biasV, 2.0);
  assert.equal(d1Start?.scanOrderInBias, 1);
  assert.equal(d1Start?.fovNm, 85);

  // Brief example: MoS2_0067.ibw -> -0.1 V (2nd scan of -0.1 V: 0064/65 = 0.0V, 0066/67 = -0.1V)
  const d1Mid = inferHackathonBiasFromFileNumber(67);
  assert.equal(d1Mid?.datasetId, 'dataset1');
  assert.equal(d1Mid?.biasV, -0.1);
  assert.equal(d1Mid?.scanOrderInBias, 2);

  // Dataset 2: 0106 (-2.0 V) -> 0187 (+2.0 V), 85 nm
  const d2Start = inferHackathonBiasFromFileNumber(106);
  assert.equal(d2Start?.datasetId, 'dataset2');
  assert.equal(d2Start?.biasV, -2.0);

  // Dataset 3: 0481 (+2.0 V) -> 0562 (-2.0 V), 10 nm
  const d3Start = inferHackathonBiasFromFileNumber(481);
  assert.equal(d3Start?.datasetId, 'dataset3');
  assert.equal(d3Start?.biasV, 2.0);
  assert.equal(d3Start?.fovNm, 10);

  // Dataset 4: 0563 (-2.0 V) -> 0644 (+2.0 V), 10 nm
  const d4End = inferHackathonBiasFromFileNumber(644);
  assert.equal(d4End?.datasetId, 'dataset4');
  assert.equal(d4End?.biasV, 2.0);
  assert.equal(d4End?.fovNm, 10);
});

test('parseIbwFileNumber and parseWaveNote extract Asylum Research keys cleanly', () => {
  assert.equal(parseIbwFileNumber('MoS2_0067.ibw'), 67);
  assert.equal(parseIbwFileNumber('MoS2_0481.ibw'), 481);
  const note = parseWaveNote('ScanSize: 8.5e-8\rScanRate: 1.0\rSurfaceBias: -0.400\r');
  assert.equal(note.ScanSize, '8.5e-8');
  assert.equal(note.SurfaceBias, '-0.400');
});

test('parseIbwBuffer detects ±20 nA amplifier saturation accurately', () => {
  const buf = createSyntheticAsylumIbw({
    rows: 24,
    cols: 24,
    scanSizeNm: 85,
    biasV: 2.0,
    datasetMode: 'dataset1',
  });
  const parsed = parseIbwBuffer(buf, 'MoS2_0024.ibw');
  // Normal 2.0 V synthetic current peaks ~11 nA (below ±20 nA)
  assert.equal(parsed.saturationInfo.isSaturated, false);

  // Now inject rail clipping at +20 nA on >5% of pixels in Current Trace layer (layer 6)
  const view = new DataView(buf);
  const dataOffset = 64 + 320;
  const rows = 24;
  const cols = 24;
  for (let r = 0; r < 6; r++) {
    for (let c = 0; c < 6; c++) {
      const flatIdx = r + c * rows + 6 * rows * cols;
      view.setFloat32(dataOffset + flatIdx * 4, 20.0e-9, true);
    }
  }
  const satParsed = parseIbwBuffer(buf, 'MoS2_0024_sat.ibw');
  assert.equal(satParsed.saturationInfo.isSaturated, true);
  assert.ok(satParsed.saturationInfo.saturatedPixels >= 36);
});

test('buildDemoIbwBundle feeds raw binary .ibw stacks end-to-end into physical nA pipeline with topography', async () => {
  const { buildDemoIbwBundle } = await import('./ibwRunner');
  const { runCompletePipeline } = await import('./dsp');
  const { getParamsForFov } = await import('./types');

  // Dataset 1: 85 x 85 nm, 2 defects
  const d1Bundle = buildDemoIbwBundle('dataset1', {
    channelSelection: 'current_trace',
    biasMode: 'auto',
    customStartV: 2.0,
    customEndV: -2.0,
    customStepV: -0.2,
    customScansPerBias: 2,
    targetGridSize: 64,
  });
  assert.equal(d1Bundle.detectedPresetId, 'dataset1');
  assert.equal(d1Bundle.fovNm, 85);
  assert.equal(d1Bundle.hasTopography, true);

  const out1 = runCompletePipeline(d1Bundle.pairs, d1Bundle.fovNm, getParamsForFov(d1Bundle.fovNm));
  assert.equal(out1.currentUnit, 'nA');
  assert.equal(out1.hasTopography, true);
  assert.ok(out1.defects.length >= 2, `Expected >=2 defects in Dataset 1 IBW, got ${out1.defects.length}`);
  assert.ok(out1.meanRepeatNoise > 0, 'Expected non-zero repeat-scan noise estimate');
  assert.ok(
    out1.defects.some((d) => d.topoSignature === 'protrusion' || d.topoSignature === 'depression'),
    'Expected topographic morphology signature on defects'
  );

  // Dataset 3: 10 x 10 nm, 1 defect
  const d3Bundle = buildDemoIbwBundle('dataset3', {
    channelSelection: 'current_trace',
    biasMode: 'auto',
    customStartV: 2.0,
    customEndV: -2.0,
    customStepV: -0.2,
    customScansPerBias: 2,
    targetGridSize: 64,
  });
  assert.equal(d3Bundle.detectedPresetId, 'dataset3');
  assert.equal(d3Bundle.fovNm, 10);
  const out3 = runCompletePipeline(d3Bundle.pairs, d3Bundle.fovNm, getParamsForFov(d3Bundle.fovNm));
  assert.equal(out3.currentUnit, 'nA');
  assert.ok(out3.defects.length >= 1, `Expected >=1 defect in Dataset 3 IBW, got ${out3.defects.length}`);
  assert.ok(out3.defects[0].morphology.fwhmNm > 0);
});

test('assembleIbwStack handles Dataset 4 (0563-0644) reverse sweep with constant bogus note bias', async () => {
  const { assembleIbwStack, DEFAULT_IBW_INGEST_CONFIG } = await import('./ibwRunner');
  const { runCompletePipeline } = await import('./dsp');
  const { getParamsForFov } = await import('./types');

  const waves = [];
  for (let step = 0; step < 11; step++) {
    const fileNum1 = 563 + step * 4;
    const fileNum2 = fileNum1 + 1;
    const biasV = Number((-2.0 + step * 0.4).toFixed(2));
    for (const fnum of [fileNum1, fileNum2]) {
      const buf = createSyntheticAsylumIbw({
        rows: 48,
        cols: 48,
        scanSizeNm: 10.0,
        biasV,
        waveName: `MoS2_${String(fnum).padStart(4, '0')}`,
        datasetMode: 'dataset3',
      });
      const w = parseIbwBuffer(buf, `MoS2_${String(fnum).padStart(4, '0')}.ibw`);
      // Simulate real Asylum note having constant SurfaceBias=0 while filename carries Dataset 4 schedule
      w.inferredBiasV = 0;
      waves.push(w);
    }
  }

  const bundle = assembleIbwStack(waves, { ...DEFAULT_IBW_INGEST_CONFIG, targetGridSize: 48 });
  assert.equal(bundle.detectedPresetId, 'dataset4');
  assert.equal(bundle.fovNm, 10);
  assert.equal(bundle.sweepDirection, 'ascending');
  assert.ok(bundle.pairs.length >= 10);

  const out = runCompletePipeline(bundle.pairs, bundle.fovNm, getParamsForFov(bundle.fovNm));
  assert.equal(out.sweepOrder, 'ascending');
  assert.ok(out.defects.length >= 1, `Expected >=1 defect in Dataset 4 IBW, got ${out.defects.length}`);
});

test('alignAndAverageTraceRetrace removes lateral piezo hysteresis before averaging', async () => {
  const { alignAndAverageTraceRetrace } = await import('./ibwRunner');
  const size = 64;
  const shiftPx = 3.0;
  const trace = new Float32Array(size * size);
  const retrace = new Float32Array(size * size);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      trace[y * size + x] = 5.0 * Math.exp(-((x - 30) ** 2 + (y - 32) ** 2) / (2 * 2.5 * 2.5));
      retrace[y * size + x] = 5.0 * Math.exp(-((x - (30 + shiftPx)) ** 2 + (y - 32) ** 2) / (2 * 2.5 * 2.5));
    }
  }
  const res = alignAndAverageTraceRetrace(trace, retrace, size);
  assert.equal(res.aligned, true);
  assert.ok(Math.abs(res.dxPx - shiftPx) < 0.35, `expected dxPx~${shiftPx}, got ${res.dxPx}`);
  assert.ok(Math.abs(res.dyPx) < 0.35, `expected dyPx~0, got ${res.dyPx}`);
  // Aligned peak at (30, 32) should stay near 5.0 (naive unaligned average would drop to ~3.7)
  assert.ok(res.averaged[32 * size + 30] > 4.6, `expected sharp peak > 4.6, got ${res.averaged[32 * size + 30]}`);
});

test('generatePythonRepoFiles emits valid Python with --ibw_dir and --data_dir support', async () => {
  const { generatePythonRepoFiles } = await import('../utils/export');
  const { DEFAULT_PIPELINE_PARAMS } = await import('./types');
  const files = generatePythonRepoFiles(DEFAULT_PIPELINE_PARAMS);
  const runPy = files.find((f) => f.path === 'run_pipeline.py')?.content ?? '';
  const regPy = files.find((f) => f.path === 'src/registration.py')?.content ?? '';
  const ibwPy = files.find((f) => f.path === 'src/ibw_loader.py')?.content ?? '';
  assert.ok(runPy.includes('--ibw_dir') && runPy.includes('--data_dir'));
  assert.ok(runPy.includes('load_ibw_pairs'));
  assert.ok(regPy.includes('clamp_unit'));
  assert.ok(regPy.includes('registration_source'));
  assert.ok(ibwPy.includes('use_note_bias'));
});
