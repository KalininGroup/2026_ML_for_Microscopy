/**
 * Dedicated IBW Stack Ingestion & Multi-Channel Bridge Module.
 * Converts uploaded raw Asylum Research .ibw binary files into:
 *   1. Full-resolution 8-channel parsed waves for the IBW Studio inspector
 *   2. Registered-ready BiasPairInput[] stacks with physical nA current,
 *      paired ZSensor/Height topography (nm), and ±20 nA saturation flags.
 */

import { phaseCrossCorrelation2D, shiftImageBilinear } from './dsp';
import {
  createSyntheticAsylumIbw,
  HACKATHON_DATASET_PRESETS,
  inferHackathonBiasFromFileNumber,
  parseIbwBuffer,
  type HackathonDatasetId,
  type ParsedIbwWave,
} from './ibwParser';
import type { BiasPairInput, DecodedScanFrame } from './types';

export type IbwChannelSelection = 'current_trace' | 'current_retrace' | 'current_avg';

export interface IbwIngestConfig {
  channelSelection: IbwChannelSelection;
  biasMode: 'auto' | 'custom_sweep';
  customStartV: number;
  customEndV: number;
  customStepV: number;
  customScansPerBias: 1 | 2;
  targetGridSize?: number;
}

export const DEFAULT_IBW_INGEST_CONFIG: IbwIngestConfig = {
  channelSelection: 'current_trace',
  biasMode: 'auto',
  customStartV: 2.0,
  customEndV: -2.0,
  customStepV: -0.1,
  customScansPerBias: 2,
  targetGridSize: 128,
};

export interface IbwStackBundle {
  waves: ParsedIbwWave[];
  pairs: BiasPairInput[];
  detectedPresetId: HackathonDatasetId;
  detectedPresetLabel: string;
  fovNm: number;
  sweepDirection: 'descending' | 'ascending' | 'single';
  saturatedFiles: number;
  hasTopography: boolean;
}

/** Bilinear resample a (srcRows x srcCols) Float32Array to (dstSize x dstSize). */
export function resamplePlaneBilinear(
  src: Float32Array,
  srcRows: number,
  srcCols: number,
  dstSize: number
): Float32Array {
  if (srcRows === dstSize && srcCols === dstSize) {
    return new Float32Array(src);
  }
  const out = new Float32Array(dstSize * dstSize);
  const scaleY = (srcRows - 1) / Math.max(1, dstSize - 1);
  const scaleX = (srcCols - 1) / Math.max(1, dstSize - 1);

  for (let y = 0; y < dstSize; y++) {
    const sy = y * scaleY;
    const y0 = Math.floor(sy);
    const y1 = Math.min(srcRows - 1, y0 + 1);
    const fy = sy - y0;
    for (let x = 0; x < dstSize; x++) {
      const sx = x * scaleX;
      const x0 = Math.floor(sx);
      const x1 = Math.min(srcCols - 1, x0 + 1);
      const fx = sx - x0;
      const v00 = src[y0 * srcCols + x0];
      const v10 = src[y0 * srcCols + x1];
      const v01 = src[y1 * srcCols + x0];
      const v11 = src[y1 * srcCols + x1];
      const top = v00 * (1 - fx) + v10 * fx;
      const bot = v01 * (1 - fx) + v11 * fx;
      out[y * dstSize + x] = top * (1 - fy) + bot * fy;
    }
  }
  return out;
}

/** Normalize an arbitrary physical plane using robust 1st–99th percentile bounds into [0, 1]. */
export function normalizeRobustToUnit(src: Float32Array): Float32Array {
  const sorted = new Float32Array(src);
  sorted.sort();
  const lo = sorted[Math.floor(sorted.length * 0.01)];
  const hi = sorted[Math.floor(sorted.length * 0.99)];
  const span = Math.max(hi - lo, 1e-12);
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) {
    const t = (src[i] - lo) / span;
    out[i] = t < 0 ? 0 : t > 1 ? 1 : t;
  }
  return out;
}

/** Extract selected current plane (in Amperes) and preferred topography plane (in meters) from a parsed IBW wave.
 * When `selection === 'current_avg'`, returns both raw Trace and Retrace so `alignAndAverageTraceRetrace`
 * can correct lateral piezo hysteresis before averaging on the target square grid. */
function extractWavePlanes(
  wave: ParsedIbwWave,
  selection: IbwChannelSelection
): { currentA: Float32Array; retraceA: Float32Array | null; topoM: Float32Array | null } {
  const curTraceIdx = wave.channels.findIndex((c) => c.kind === 'current' && c.direction === 'trace');
  const curRetraceIdx = wave.channels.findIndex((c) => c.kind === 'current' && c.direction === 'retrace');
  const anyCurIdx = wave.channels.findIndex((c) => c.kind === 'current');

  const traceIdx = curTraceIdx >= 0 ? curTraceIdx : anyCurIdx >= 0 ? anyCurIdx : Math.min(6, wave.numChannels - 1);
  const retraceIdx = curRetraceIdx >= 0 ? curRetraceIdx : traceIdx;

  let currentA: Float32Array;
  let retraceA: Float32Array | null = null;
  if (selection === 'current_retrace') {
    currentA = wave.channelData[retraceIdx];
  } else if (selection === 'current_avg' && retraceIdx !== traceIdx) {
    currentA = wave.channelData[traceIdx];
    retraceA = wave.channelData[retraceIdx];
  } else {
    currentA = wave.channelData[traceIdx];
  }

  // Prefer ZSensor (Trace) because it has no piezo hysteresis, fallback to Height (Trace)
  const zIdx = wave.channels.findIndex((c) => c.kind === 'zsensor' && c.direction === 'trace');
  const hIdx = wave.channels.findIndex((c) => c.kind === 'height' && c.direction === 'trace');
  const anyTopoIdx =
    zIdx >= 0
      ? zIdx
      : hIdx >= 0
        ? hIdx
        : wave.channels.findIndex((c) => c.kind === 'zsensor' || c.kind === 'height');

  return {
    currentA,
    retraceA,
    topoM: anyTopoIdx >= 0 ? wave.channelData[anyTopoIdx] : null,
  };
}

/**
 * Align Retrace onto Trace via 2D phase cross-correlation before averaging to prevent
 * lateral piezo hysteresis from blurring defects when combining trace & retrace.
 */
export function alignAndAverageTraceRetrace(
  trace: Float32Array,
  retrace: Float32Array,
  size: number,
  minQuality = 0.2
): { averaged: Float32Array; dxPx: number; dyPx: number; quality: number; aligned: boolean } {
  const maxShiftPx = Math.max(4, Math.round(size * 0.08));
  const traceNorm = normalizeRobustToUnit(trace);
  const retraceNorm = normalizeRobustToUnit(retrace);
  const corr = phaseCrossCorrelation2D(traceNorm, retraceNorm, size, maxShiftPx);
  const useShift = corr.quality >= minQuality;
  const shiftedRetrace = useShift
    ? shiftImageBilinear(retrace, size, -corr.dx, -corr.dy, 'edge')
    : retrace;
  const averaged = new Float32Array(trace.length);
  for (let i = 0; i < trace.length; i++) {
    averaged[i] = 0.5 * (trace[i] + shiftedRetrace[i]);
  }
  return {
    averaged,
    dxPx: Number(corr.dx.toFixed(3)),
    dyPx: Number(corr.dy.toFixed(3)),
    quality: Number(corr.quality.toFixed(3)),
    aligned: useShift,
  };
}

/**
 * Assemble an array of already-parsed IBW waves into a pipeline-ready IbwStackBundle.
 * Automatically resolves UC Merced Dataset 1–4 bias voltages (or custom sweep),
 * pairs Scan 1 & Scan 2 per bias, and preserves physical nA + nm topography channels.
 */
export function assembleIbwStack(
  rawWaves: ParsedIbwWave[],
  config: IbwIngestConfig = DEFAULT_IBW_INGEST_CONFIG
): IbwStackBundle {
  if (rawWaves.length === 0) {
    throw new Error('No valid .ibw waves were provided.');
  }

  const targetSize = config.targetGridSize ?? 128;

  // Sort deterministically by fileNumber if available, otherwise lexicographically by filename
  const waves = [...rawWaves].sort((a, b) => {
    if (a.fileNumber !== null && b.fileNumber !== null && a.fileNumber !== b.fileNumber) {
      return a.fileNumber - b.fileNumber;
    }
    return a.filename.localeCompare(b.filename);
  });

  // Detect UC Merced Hackathon 3 dataset preset from file numbers
  let detectedPresetId: HackathonDatasetId = 'custom';
  const presetHits = new Map<Exclude<HackathonDatasetId, 'custom'>, number>();
  for (const w of waves) {
    if (w.fileNumber !== null) {
      const hit = inferHackathonBiasFromFileNumber(w.fileNumber);
      if (hit) {
        presetHits.set(hit.datasetId, (presetHits.get(hit.datasetId) ?? 0) + 1);
      }
    }
  }
  let topPresetCount = 0;
  for (const [pid, cnt] of presetHits.entries()) {
    if (cnt > topPresetCount) {
      topPresetCount = cnt;
      detectedPresetId = pid;
    }
  }
  const hasStrongPresetMatch = topPresetCount >= Math.max(1, Math.floor(waves.length * 0.6));
  if (!hasStrongPresetMatch) detectedPresetId = 'custom';

  // Check if explicit note/filename biases truly vary across the sweep
  const explicitBiases = waves.map((w) => w.inferredBiasV).filter((v): v is number => v !== null);
  const distinctExplicit = new Set(explicitBiases.map((v) => v.toFixed(3)));
  const minDistinctForRealSweep = hasStrongPresetMatch
    ? Math.max(2, Math.floor(waves.length / 4))
    : 2;
  const useExplicitNoteBiases =
    config.biasMode === 'auto' &&
    explicitBiases.length === waves.length &&
    (waves.length === 1 || distinctExplicit.size >= minDistinctForRealSweep);

  // Resolve bias voltage for every wave
  const resolvedWaves = waves.map((w, idx) => {
    let biasV: number;
    if (config.biasMode === 'custom_sweep') {
      const stepIdx = Math.floor(idx / config.customScansPerBias);
      const rawV = config.customStartV + stepIdx * config.customStepV;
      biasV = Math.abs(rawV) < 1e-6 ? 0 : Number(rawV.toFixed(3));
    } else if (useExplicitNoteBiases && w.inferredBiasV !== null) {
      biasV = w.inferredBiasV;
    } else if (w.fileNumber !== null) {
      const hit = inferHackathonBiasFromFileNumber(w.fileNumber);
      if (hit) {
        biasV = hit.biasV;
      } else {
        const stepIdx = Math.floor(idx / config.customScansPerBias);
        const rawV = config.customStartV + stepIdx * config.customStepV;
        biasV = Math.abs(rawV) < 1e-6 ? 0 : Number(rawV.toFixed(3));
      }
    } else {
      const stepIdx = Math.floor(idx / config.customScansPerBias);
      const rawV = config.customStartV + stepIdx * config.customStepV;
      biasV = Math.abs(rawV) < 1e-6 ? 0 : Number(rawV.toFixed(3));
    }
    return { wave: w, biasV, orderIdx: idx };
  });

  // Group into bias pairs
  const grouped = new Map<number, Array<{ wave: ParsedIbwWave; orderIdx: number }>>();
  for (const item of resolvedWaves) {
    const list = grouped.get(item.biasV) ?? [];
    list.push({ wave: item.wave, orderIdx: item.orderIdx });
    grouped.set(item.biasV, list);
  }

  // Determine sweep ordering (preserve ascending vs descending, with descending default)
  const firstBias = resolvedWaves[0].biasV;
  const lastBias = resolvedWaves[resolvedWaves.length - 1].biasV;
  const sweepDirection: IbwStackBundle['sweepDirection'] =
    resolvedWaves.length <= 1 ? 'single' : lastBias > firstBias ? 'ascending' : 'descending';

  // Pipeline convention: sort voltages high (+2V) to low (-2V) for consistent I-V / SavGol derivative direction
  const sortedBiases = Array.from(grouped.keys()).sort((a, b) => b - a);

  let hasTopography = false;
  let saturatedFiles = 0;
  for (const w of waves) {
    if (w.saturationInfo.isSaturated) saturatedFiles++;
  }

  const makeDecodedFrame = (
    w: ParsedIbwWave,
    biasV: number,
    scanOrderInBias: 1 | 2,
    fallbackIdx: number
  ): DecodedScanFrame => {
    const { currentA, retraceA, topoM } = extractWavePlanes(w, config.channelSelection);
    let resampledA = resamplePlaneBilinear(currentA, w.rows, w.cols, targetSize);
    if (retraceA) {
      const resampledRetraceA = resamplePlaneBilinear(retraceA, w.rows, w.cols, targetSize);
      resampledA = alignAndAverageTraceRetrace(resampledA, resampledRetraceA, targetSize).averaged;
    }

    // Physical current in nanoamperes (nA)
    const physicalDataNa = new Float32Array(resampledA.length);
    for (let i = 0; i < resampledA.length; i++) {
      physicalDataNa[i] = resampledA[i] * 1e9;
    }

    // Normalized [0, 1] display/registration plane
    const data = normalizeRobustToUnit(physicalDataNa);

    let topoDataNm: Float32Array | undefined;
    if (topoM) {
      hasTopography = true;
      const resampledM = resamplePlaneBilinear(topoM, w.rows, w.cols, targetSize);
      topoDataNm = new Float32Array(resampledM.length);
      for (let i = 0; i < resampledM.length; i++) {
        topoDataNm[i] = resampledM[i] * 1e9;
      }
    }

    return {
      meta: {
        filename: w.filename,
        url: '',
        scanIndex: w.fileNumber ?? fallbackIdx,
        biasV,
        scanOrderInBias,
      },
      size: targetSize,
      data,
      physicalDataNa,
      topoDataNm,
      saturatedFraction: w.saturationInfo.saturatedFraction,
      isSaturated: w.saturationInfo.isSaturated,
    };
  };

  const pairs: BiasPairInput[] = sortedBiases.map((biasV) => {
    const entries = grouped.get(biasV)!;
    const scan1 = makeDecodedFrame(entries[0].wave, biasV, 1, entries[0].orderIdx);
    const scan2 =
      entries.length > 1 ? makeDecodedFrame(entries[1].wave, biasV, 2, entries[1].orderIdx) : null;
    return { biasV, scan1, scan2 };
  });

  // Compute representative FOV in nm from wave scaling (with preset fallback)
  const fovNm =
    waves[0].scanSizeNm > 0
      ? waves[0].scanSizeNm
      : detectedPresetId !== 'custom'
        ? HACKATHON_DATASET_PRESETS[detectedPresetId].fovNm
        : 85.0;

  const detectedPresetLabel =
    detectedPresetId !== 'custom'
      ? `UC Merced ${HACKATHON_DATASET_PRESETS[detectedPresetId].label}`
      : `Custom IBW Stack (${waves.length} file${waves.length === 1 ? '' : 's'})`;

  return {
    waves,
    pairs,
    detectedPresetId,
    detectedPresetLabel,
    fovNm,
    sweepDirection,
    saturatedFiles,
    hasTopography,
  };
}

/** Parse raw browser FileList of .ibw files directly into an IbwStackBundle. */
export async function loadIbwFileList(
  files: FileList | File[],
  config: IbwIngestConfig = DEFAULT_IBW_INGEST_CONFIG,
  onProgress?: (loaded: number, total: number) => void
): Promise<IbwStackBundle> {
  const arr = Array.from(files).filter((f) => f.name.toLowerCase().endsWith('.ibw'));
  if (arr.length === 0) {
    throw new Error('Please select one or more Igor Binary Wave (.ibw) files.');
  }

  const parsedWaves: ParsedIbwWave[] = [];
  for (let i = 0; i < arr.length; i++) {
    const f = arr[i];
    const buf = await f.arrayBuffer();
    const wave = parseIbwBuffer(buf, f.name);
    parsedWaves.push(wave);
    onProgress?.(i + 1, arr.length);
  }

  return assembleIbwStack(parsedWaves, config);
}

/**
 * Build a complete synthetic binary .ibw v5 dataset matching UC Merced Hackathon 3
 * (Dataset 1: 85x85 nm, 2 defects; or Dataset 3: 10x10 nm, 1 defect) and decode it
 * through the exact same binary parseIbwBuffer pipeline.
 */
export function buildDemoIbwBundle(
  preset: 'dataset1' | 'dataset3',
  config: IbwIngestConfig = DEFAULT_IBW_INGEST_CONFIG
): IbwStackBundle {
  const spec = HACKATHON_DATASET_PRESETS[preset];
  const parsedWaves: ParsedIbwWave[] = [];
  // Generate 21 biases (+2.0 V to -2.0 V in 0.2 V steps) x 2 repeat scans = 42 real binary .ibw files
  const numBiases = 21;
  let fileIdx = spec.fileStart;

  for (let b = 0; b < numBiases; b++) {
    const rawV = 2.0 - b * 0.2;
    const biasV = Math.abs(rawV) < 1e-6 ? 0 : Number(rawV.toFixed(2));
    // Smooth thermal piezo drift across the bias sweep
    const baseDriftX = Math.sin(b * 0.19) * 2.1 + b * 0.08;
    const baseDriftY = Math.cos(b * 0.14) * 1.4 - b * 0.05;

    for (let rep = 0; rep < 2; rep++) {
      const fNum = fileIdx;
      fileIdx += 2; // space across dataset file numbers cleanly
      const fname = `MoS2_${String(fNum).padStart(4, '0')}.ibw`;
      const buf = createSyntheticAsylumIbw({
        rows: 64,
        cols: 64,
        scanSizeNm: spec.fovNm,
        biasV,
        waveName: `MoS2_${String(fNum).padStart(4, '0')}`,
        driftXPx: baseDriftX + rep * 0.35,
        driftYPx: baseDriftY - rep * 0.25,
        seed: fNum * 131 + rep * 29,
        datasetMode: preset,
      });
      parsedWaves.push(parseIbwBuffer(buf, fname));
    }
  }

  return assembleIbwStack(parsedWaves, config);
}
