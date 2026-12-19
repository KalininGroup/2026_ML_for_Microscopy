import type {
  AlignedBiasFrame,
  BiasPairInput,
  ClusterSummary,
  DefectMorphology,
  DefectTrack,
  DriftSample,
  InGapPeak,
  InGapWindow,
  MasterMaps,
  ParsedScanMeta,
  PipelineOutput,
  PipelineParams,
  SpectrumPoint,
  TerraceSample,
  TrackPoint,
} from './types';

export const DEFECT_PALETTE = [
  '#1D4E89', // Cobalt (primary)
  '#C4452B', // Vermilion (complementary warm)
  '#0F766E', // Deep teal
  '#B4690E', // Warm ochre
  '#6D3B8E', // Plum indigo
  '#3B6E8C', // Steel cerulean
];

/**
 * Parse cAFM scan filenames such as:
 * - MoS2_0024__pos2p000V_a944183b.png -> scanIndex=24, biasV=+2.0
 * - MoS2_0064__neg0p000V_707b841a.png -> scanIndex=64, biasV=0.0
 * - custom_scan_01_-1.5V.png -> fallback numeric parser
 */
export function parseScanFilename(filename: string, url = ''): ParsedScanMeta | null {
  const mos2Match = filename.match(/(\d+)__(pos|neg)(\d+)p(\d+)V/i);
  if (mos2Match) {
    const scanIndex = parseInt(mos2Match[1], 10);
    const sign = mos2Match[2].toLowerCase() === 'neg' ? -1 : 1;
    const whole = parseInt(mos2Match[3], 10);
    const frac = parseInt(mos2Match[4], 10) / Math.pow(10, mos2Match[4].length);
    const rawBias = sign * (whole + frac);
    const biasV = Math.abs(rawBias) < 1e-6 ? 0 : Number(rawBias.toFixed(3));
    return {
      filename,
      url,
      scanIndex,
      biasV,
      scanOrderInBias: 1,
    };
  }

  // Fallback for user-uploaded generic filenames like "scan01_+1.2V.png" or "frame_02_-0.50V.png"
  const genericBias = filename.match(/([+-]?\d+(?:\.\d+)?)\s*V/i);
  if (genericBias) {
    const rawBias = parseFloat(genericBias[1]);
    const idxMatch = filename.match(/(\d+)/);
    const scanIndex = idxMatch ? parseInt(idxMatch[1], 10) : 0;
    const biasV = Math.abs(rawBias) < 1e-6 ? 0 : Number(rawBias.toFixed(3));
    return {
      filename,
      url,
      scanIndex,
      biasV,
      scanOrderInBias: 1,
    };
  }

  return null;
}

/**
 * Exact algebraic inverse of matplotlib's `hot` colormap:
 * t in [0, 0.375] -> R = t/0.375, G = 0, B = 0
 * t in [0.375, 0.75] -> R = 1, G = (t-0.375)/0.375, B = 0
 * t in [0.75, 1.0] -> R = 1, G = 1, B = (t-0.75)/0.25
 * Therefore t = 0.375*(R/255) + 0.375*(G/255) + 0.25*(B/255) exactly.
 */
export function invertHotColormap(r: number, g: number, b: number): number {
  const val = (0.375 * r + 0.375 * g + 0.25 * b) / 255;
  return val < 0 ? 0 : val > 1 ? 1 : val;
}

/** Compute median of a numeric array without mutating input. */
export function medianOf(values: ArrayLike<number>): number {
  const n = values.length;
  if (n === 0) return 0;
  const copy = new Float32Array(n);
  for (let i = 0; i < n; i++) copy[i] = values[i];
  copy.sort();
  const mid = n >> 1;
  return n % 2 === 0 ? 0.5 * (copy[mid - 1] + copy[mid]) : copy[mid];
}

/**
 * 0th-order SPM/cAFM line leveling (horizontal destriping):
 * Subtracts each fast-scan row's background median and restores the frame's global median,
 * suppressing line-to-line tip-state & piezo offset streaks without erasing defects.
 * When `preserveBroadFeatures` is true (high-mag 10 nm scans where a single defect covers
 * 40–55% of a scan line), uses masked 2-pass background leveling so the broad defect
 * cannot bias the row median and create bright horizontal ghost wings.
 */
export function destripeHorizontal(
  src: Float32Array,
  size: number,
  preserveBroadFeatures = false,
  clampUnit = true
): Float32Array {
  const out = new Float32Array(src.length);
  const globalMed = medianOf(src);

  if (!preserveBroadFeatures) {
    const rowBuf = new Float32Array(size);
    for (let y = 0; y < size; y++) {
      const offset = y * size;
      for (let x = 0; x < size; x++) {
        rowBuf[x] = src[offset + x];
      }
      const rowMed = medianOf(rowBuf);
      const delta = globalMed - rowMed;
      for (let x = 0; x < size; x++) {
        const v = src[offset + x] + delta;
        out[offset + x] = clampUnit ? (v < 0 ? 0 : v > 1 ? 1 : v) : v;
      }
    }
    return out;
  }

  // Pass 1: Estimate clean terrace reference using upper-middle quantile (robust even when
  // a dark defect occupies the center like Dataset 3 OR sits along the bottom border like Dataset 4)
  const sortedSrc = new Float32Array(src);
  sortedSrc.sort();
  const refBg = sortedSrc[Math.floor(sortedSrc.length * 0.58)] ?? globalMed;
  const srcSpan = Math.max(sortedSrc[sortedSrc.length - 1] - sortedSrc[0], 1e-12);

  // Coarse 2D smoothed map to mask out large low-frequency defect blobs before estimating per-row offset
  const coarse = gaussianBlur2D(src, size, Math.max(4.0, size * 0.05));
  const coarseDevs = new Float32Array(coarse.length);
  for (let i = 0; i < coarse.length; i++) coarseDevs[i] = Math.abs(coarse[i] - refBg);
  const sortedDevs = new Float32Array(coarseDevs);
  sortedDevs.sort();
  // Pixels in the top 38% of coarse deviation are excluded from row-baseline estimation
  const minCutoff = clampUnit ? 0.03 : srcSpan * 0.03;
  const devCutoff = Math.max(minCutoff, sortedDevs[Math.floor(sortedDevs.length * 0.62)]);

  const rowBgVals: number[] = [];
  for (let y = 0; y < size; y++) {
    rowBgVals.length = 0;
    const offset = y * size;
    for (let x = 0; x < size; x++) {
      if (coarseDevs[offset + x] <= devCutoff) {
        rowBgVals.push(src[offset + x]);
      }
    }
    // Fallback: pick pixels in this row closest to refBg so border-adjacent defects don't bias the row
    if (rowBgVals.length < Math.max(8, Math.round(size * 0.18))) {
      rowBgVals.length = 0;
      const rowWithDist: Array<{ val: number; dist: number }> = [];
      for (let x = 0; x < size; x++) {
        rowWithDist.push({ val: src[offset + x], dist: coarseDevs[offset + x] });
      }
      rowWithDist.sort((a, b) => a.dist - b.dist);
      const keepN = Math.max(8, Math.round(size * 0.35));
      for (let i = 0; i < keepN; i++) rowBgVals.push(rowWithDist[i].val);
    }
    const rowMed = medianOf(rowBgVals);
    const delta = refBg - rowMed;
    for (let x = 0; x < size; x++) {
      const v = src[offset + x] + delta;
      out[offset + x] = clampUnit ? (v < 0 ? 0 : v > 1 ? 1 : v) : v;
    }
  }
  return out;
}

/** Separable 2D Gaussian blur with reflected boundary handling. */
export function gaussianBlur2D(src: Float32Array, size: number, sigma: number): Float32Array {
  if (sigma <= 0.1) return new Float32Array(src);
  const radius = Math.max(1, Math.ceil(sigma * 3));
  const kLen = radius * 2 + 1;
  const kernel = new Float32Array(kLen);
  let sum = 0;
  const inv2s2 = 1 / (2 * sigma * sigma);
  for (let i = -radius; i <= radius; i++) {
    const w = Math.exp(-i * i * inv2s2);
    kernel[i + radius] = w;
    sum += w;
  }
  for (let i = 0; i < kLen; i++) kernel[i] /= sum;

  const tmp = new Float32Array(src.length);
  const out = new Float32Array(src.length);

  // Horizontal pass
  for (let y = 0; y < size; y++) {
    const row = y * size;
    for (let x = 0; x < size; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        let sx = x + k;
        if (sx < 0) sx = -sx;
        else if (sx >= size) sx = 2 * size - 1 - sx;
        sx = Math.max(0, Math.min(size - 1, sx));
        acc += src[row + sx] * kernel[k + radius];
      }
      tmp[row + x] = acc;
    }
  }

  // Vertical pass
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        let sy = y + k;
        if (sy < 0) sy = -sy;
        else if (sy >= size) sy = 2 * size - 1 - sy;
        sy = Math.max(0, Math.min(size - 1, sy));
        acc += tmp[sy * size + x] * kernel[k + radius];
      }
      out[y * size + x] = acc;
    }
  }
  return out;
}

/** In-place iterative Radix-2 Cooley-Tukey 1D FFT (n must be a power of 2). */
export function fft1D(re: Float64Array, im: Float64Array, inverse = false): void {
  const n = re.length;
  // Bit-reversal permutation
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }

  const sign = inverse ? 1 : -1;
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (sign * 2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextRe;
      }
    }
  }

  if (inverse) {
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

/** 2D Radix-2 FFT over a square size x size array (size must be power of 2). */
export function fft2D(re: Float64Array, im: Float64Array, size: number, inverse = false): void {
  const rowRe = new Float64Array(size);
  const rowIm = new Float64Array(size);

  // Transform rows
  for (let y = 0; y < size; y++) {
    const off = y * size;
    for (let x = 0; x < size; x++) {
      rowRe[x] = re[off + x];
      rowIm[x] = im[off + x];
    }
    fft1D(rowRe, rowIm, inverse);
    for (let x = 0; x < size; x++) {
      re[off + x] = rowRe[x];
      im[off + x] = rowIm[x];
    }
  }

  // Transform columns
  for (let x = 0; x < size; x++) {
    for (let y = 0; y < size; y++) {
      rowRe[y] = re[y * size + x];
      rowIm[y] = im[y * size + x];
    }
    fft1D(rowRe, rowIm, inverse);
    for (let y = 0; y < size; y++) {
      re[y * size + x] = rowRe[y];
      im[y * size + x] = rowIm[y];
    }
  }
}

export interface PhaseCorrelationResult {
  /** Shift (dx, dy) of `moving` relative to `reference` in pixels.
   * Shifting `moving` by (-dx, -dy) aligns it onto `reference`. */
  dx: number;
  dy: number;
  /** Confidence metric in [0, 1] combining peak sharpness & normalized correlation */
  quality: number;
}

/**
 * 2D FFT Cross-Correlation with Hann windowing and sub-pixel parabolic interpolation.
 * Uses lightly whitened correlation (gamma = 0.65) for robustness against cAFM shot noise.
 */
export function phaseCrossCorrelation2D(
  reference: Float32Array,
  moving: Float32Array,
  size: number,
  maxShiftPx = 18
): PhaseCorrelationResult {
  const n = size * size;
  let minA = Infinity;
  let minB = Infinity;
  let meanA = 0;
  let meanB = 0;
  for (let i = 0; i < n; i++) {
    const va = reference[i];
    const vb = moving[i];
    if (va < minA) minA = va;
    if (vb < minB) minB = vb;
    meanA += va;
    meanB += vb;
  }
  meanA /= n;
  meanB /= n;

  // Use background baseline (lower 30th percentile for non-negative envelopes, median otherwise)
  // so the terrace equals 0 and seamlessly matches the zero-padded FFT surround without a (0,0) box lock
  const sortedA = new Float32Array(reference);
  const sortedB = new Float32Array(moving);
  sortedA.sort();
  sortedB.sort();
  const isNonNegative = minA >= -1e-6 && minB >= -1e-6;
  const qIdx = Math.floor(n * (isNonNegative ? 0.30 : 0.50));
  const baseA = sortedA[qIdx];
  const baseB = sortedB[qIdx];

  // Pad to next power-of-2 large enough to avoid circular wrap-around for shifts up to maxShiftPx
  let fftSize = 1;
  const minRequired = Math.max(size, maxShiftPx * 2 + 4);
  while (fftSize < minRequired) fftSize <<= 1;
  const fftN = fftSize * fftSize;

  // Mild Tukey window (outer 6% taper only, flat 1.0 on inner 88%)
  // Preserves border-adjacent defects (e.g. Dataset 4 at y=8.5–9.5 nm) while suppressing edge ringing
  const taper = new Float64Array(size);
  const edge = Math.max(2, Math.floor(size * 0.06));
  for (let i = 0; i < size; i++) {
    if (i < edge) {
      taper[i] = 0.5 * (1 - Math.cos((Math.PI * i) / edge));
    } else if (i >= size - edge) {
      taper[i] = 0.5 * (1 - Math.cos((Math.PI * (size - 1 - i)) / edge));
    } else {
      taper[i] = 1.0;
    }
  }

  const reA = new Float64Array(fftN);
  const imA = new Float64Array(fftN);
  const reB = new Float64Array(fftN);
  const imB = new Float64Array(fftN);

  let energyA = 0;
  let energyB = 0;
  for (let y = 0; y < size; y++) {
    const wy = taper[y];
    const srcRow = y * size;
    const dstRow = y * fftSize;
    for (let x = 0; x < size; x++) {
      const w = wy * taper[x];
      const rawA = reference[srcRow + x] - baseA;
      const rawB = moving[srcRow + x] - baseB;
      const a = (isNonNegative ? Math.max(0, rawA) : rawA) * w;
      const b = (isNonNegative ? Math.max(0, rawB) : rawB) * w;
      reA[dstRow + x] = a;
      reB[dstRow + x] = b;
      energyA += a * a;
      energyB += b * b;
    }
  }

  if (energyA < 1e-8 || energyB < 1e-8) {
    return { dx: 0, dy: 0, quality: 0 };
  }

  fft2D(reA, imA, fftSize, false);
  fft2D(reB, imB, fftSize, false);

  // Cross-power spectrum: F(moving) * conj(F(reference)) -> peak at (+dx, +dy)
  const reC = new Float64Array(fftN);
  const imC = new Float64Array(fftN);
  // Moderate phase whitening preserves broad low-frequency 10 nm defect blobs while rejecting shot noise
  const gamma = isNonNegative ? 0.35 : 0.55;
  for (let i = 0; i < fftN; i++) {
    const cRe = reB[i] * reA[i] + imB[i] * imA[i];
    const cIm = imB[i] * reA[i] - reB[i] * imA[i];
    const mag = Math.hypot(cRe, cIm);
    const denom = Math.pow(mag, gamma) + 1e-12;
    reC[i] = cRe / denom;
    imC[i] = cIm / denom;
  }

  fft2D(reC, imC, fftSize, true);

  // Find peak within [-maxShiftPx, +maxShiftPx]
  let bestVal = -Infinity;
  let bestSx = 0;
  let bestSy = 0;
  let sumAll = 0;
  let sumSq = 0;
  let count = 0;

  for (let sy = -maxShiftPx; sy <= maxShiftPx; sy++) {
    const yy = (sy + fftSize) % fftSize;
    for (let sx = -maxShiftPx; sx <= maxShiftPx; sx++) {
      const xx = (sx + fftSize) % fftSize;
      const v = reC[yy * fftSize + xx];
      sumAll += v;
      sumSq += v * v;
      count++;
      if (v > bestVal) {
        bestVal = v;
        bestSx = sx;
        bestSy = sy;
      }
    }
  }

  // Sub-pixel 1D parabolic fit along x and y around peak
  const sampleAt = (sx: number, sy: number) => {
    const yy = ((sy % fftSize) + fftSize) % fftSize;
    const xx = ((sx % fftSize) + fftSize) % fftSize;
    return reC[yy * fftSize + xx];
  };

  const lx = sampleAt(bestSx - 1, bestSy);
  const cx = bestVal;
  const rx = sampleAt(bestSx + 1, bestSy);
  const denomX = lx - 2 * cx + rx;
  const subX = Math.abs(denomX) > 1e-12 ? 0.5 * (lx - rx) / denomX : 0;

  const ly = sampleAt(bestSx, bestSy - 1);
  const ry = sampleAt(bestSx, bestSy + 1);
  const denomY = ly - 2 * cx + ry;
  const subY = Math.abs(denomY) > 1e-12 ? 0.5 * (ly - ry) / denomY : 0;

  const clampedSubX = Math.max(-0.5, Math.min(0.5, subX));
  const clampedSubY = Math.max(-0.5, Math.min(0.5, subY));

  const meanC = sumAll / count;
  const stdC = Math.sqrt(Math.max(1e-12, sumSq / count - meanC * meanC));
  const psr = (bestVal - meanC) / stdC;

  // Compute direct zero-mean normalized cross-correlation at integer shift for honest quality score
  let num = 0;
  let dA = 0;
  let dB = 0;
  const margin = Math.min(6, Math.floor(size * 0.05));
  for (let y = margin; y < size - margin; y++) {
    const my = y + bestSy;
    if (my < 0 || my >= size) continue;
    for (let x = margin; x < size - margin; x++) {
      const mx = x + bestSx;
      if (mx < 0 || mx >= size) continue;
      const va = reference[y * size + x] - meanA;
      const vb = moving[my * size + mx] - meanB;
      num += va * vb;
      dA += va * va;
      dB += vb * vb;
    }
  }
  const ncc = dA > 1e-9 && dB > 1e-9 ? Math.max(0, num / Math.sqrt(dA * dB)) : 0;
  const psrNorm = Math.max(0, Math.min(1, (psr - 1.5) / 8.0));
  const quality = Math.max(0, Math.min(1, 0.8 * ncc + 0.2 * psrNorm));

  return {
    dx: bestSx + clampedSubX,
    dy: bestSy + clampedSubY,
    quality,
  };
}

/** Bilinearly shift an image by (shiftX, shiftY) pixels.
 * Uses 'edge' replication for display frames (avoiding sharp fill cliffs) and
 * 'zero' for contrast envelopes so border-adjacent defects never smear during FFT correlation. */
export function shiftImageBilinear(
  src: Float32Array,
  size: number,
  shiftX: number,
  shiftY: number,
  fillMode: 'edge' | 'median' | 'zero' = 'edge'
): Float32Array {
  const out = new Float32Array(src.length);
  const last = size - 1;
  const fillVal = fillMode === 'median' ? medianOf(src) : 0;

  for (let y = 0; y < size; y++) {
    const rawSy = y - shiftY;
    if (fillMode !== 'edge' && (rawSy < 0 || rawSy >= last)) {
      out.fill(fillVal, y * size, (y + 1) * size);
      continue;
    }
    const sy = Math.max(0, Math.min(last, rawSy));
    const y0 = Math.min(last - 1, Math.floor(sy));
    const fy = sy - y0;
    for (let x = 0; x < size; x++) {
      const rawSx = x - shiftX;
      if (fillMode !== 'edge' && (rawSx < 0 || rawSx >= last)) {
        out[y * size + x] = fillVal;
        continue;
      }
      const sx = Math.max(0, Math.min(last, rawSx));
      const x0 = Math.min(last - 1, Math.floor(sx));
      const fx = sx - x0;
      const v00 = src[y0 * size + x0];
      const v10 = src[y0 * size + x0 + 1];
      const v01 = src[(y0 + 1) * size + x0];
      const v11 = src[(y0 + 1) * size + x0 + 1];
      const top = v00 * (1 - fx) + v10 * fx;
      const bot = v01 * (1 - fx) + v11 * fx;
      out[y * size + x] = top * (1 - fy) + bot * fy;
    }
  }
  return out;
}

/**
 * Compute polarity-invariant defect contrast envelope: |GaussianBlur(img) - bgMedian|.
 * Allows progressive registration to stay locked even when defects invert from dark
 * (positive bias) to bright (negative in-gap bias around -0.3V to -0.5V), and uses
 * lower-60% MAD so broad 10 nm defects don't artificially inflate noise sigma.
 */
function buildContrastEnvelope(
  img: Float32Array,
  size: number,
  blurSigma = 2.2
): {
  envelope: Float32Array;
  signalStrength: number;
} {
  const smooth = gaussianBlur2D(img, size, blurSigma);
  const med = medianOf(smooth);
  const env = new Float32Array(smooth.length);
  const absDevs = new Float32Array(smooth.length);
  for (let i = 0; i < smooth.length; i++) {
    const d = Math.abs(smooth[i] - med);
    env[i] = d;
    absDevs[i] = d;
  }
  absDevs.sort();
  // Use 35th percentile of |dev| scaled to Gaussian MAD so broad defects covering 40% of FOV
  // don't inflate the background noise estimate
  const q35 = absDevs[Math.floor(absDevs.length * 0.35)];
  const mad = Math.max(q35 * 2.1, absDevs[Math.floor(absDevs.length * 0.5)] * 1.15) + 1e-6;
  const p98 = absDevs[Math.floor(absDevs.length * 0.985)];
  const signalStrength = p98 / mad;
  return { envelope: env, signalStrength };
}

/**
 * Module 1: Intra-voltage pairing (Scan 1 vs Scan 2) + Chronological Inter-voltage
 * progressive registration with step-to-step pre-shifted tracking, topography fallback,
 * and smooth gap interpolation. Works for both descending (+2V->-2V, Datasets 1 & 3)
 * and ascending (-2V->+2V, Datasets 2 & 4) sweeps across 85 nm and 10 nm FOVs.
 */
export function registerVoltageStack(
  pairs: BiasPairInput[],
  fovNm: number,
  params: PipelineParams
): AlignedBiasFrame[] {
  if (pairs.length === 0) return [];
  const size = pairs[0].scan1.size;
  const nmPerPx = fovNm / size;
  const isHighMag = fovNm <= 20;
  const envSigma = isHighMag ? 3.8 : 2.2;
  const intraMaxShiftPx = isHighMag ? Math.round(size * 0.14) : 10;
  const interMaxCumShiftPx = Math.round(size * (isHighMag ? 0.68 : 0.22));
  const minSignalForIntra = isHighMag ? 2.5 : 3.2;
  const minSignalForInter = isHighMag ? 2.55 : 3.45;

  // Step 1: Condition (defect-aware destriping), repeat-scan noise, & Intra-voltage pairing
  const intraFrames: Array<{
    biasV: number;
    scanIndex: number;
    raw1: Float32Array;
    raw2: Float32Array;
    hasRepeat: boolean;
    intraAligned2?: Float32Array;
    averaged: Float32Array;
    phys1?: Float32Array;
    physIntraAligned2?: Float32Array;
    physAveraged?: Float32Array;
    topoAveraged?: Float32Array;
    topoEnvelope?: Float32Array;
    topoStrength: number;
    saturatedFraction: number;
    isSaturated: boolean;
    envelope: Float32Array;
    signalStrength: number;
    intraDxNm: number;
    intraDyNm: number;
    intraPeakQuality: number;
    repeatNoiseStd: number;
  }> = [];

  for (const pair of pairs) {
    const raw1 = params.destripe
      ? destripeHorizontal(pair.scan1.data, size, isHighMag)
      : new Float32Array(pair.scan1.data);
    const raw2 = pair.scan2
      ? params.destripe
        ? destripeHorizontal(pair.scan2.data, size, isHighMag)
        : new Float32Array(pair.scan2.data)
      : new Float32Array(raw1);

    const phys1 = pair.scan1.physicalDataNa;
    const phys2 = pair.scan2?.physicalDataNa;
    const topo1 = pair.scan1.topoDataNm;
    const topo2 = pair.scan2?.topoDataNm;

    let averaged: Float32Array;
    let intraAligned2: Float32Array | undefined;
    let physAveraged: Float32Array | undefined;
    let physIntraAligned2: Float32Array | undefined;
    let topoAveraged: Float32Array | undefined;
    let intraDxNm = 0;
    let intraDyNm = 0;
    let intraPeakQuality = 1;
    let repeatNoiseStd = 0;

    if (pair.scan2) {
      const env1 = buildContrastEnvelope(raw1, size, envSigma);
      const env2 = buildContrastEnvelope(raw2, size, envSigma);
      const corr = phaseCrossCorrelation2D(env1.envelope, env2.envelope, size, intraMaxShiftPx);
      intraPeakQuality = corr.quality;
      const useShift =
        corr.quality >= params.registrationMinQuality && env1.signalStrength > minSignalForIntra;
      const sx = useShift ? corr.dx : 0;
      const sy = useShift ? corr.dy : 0;
      intraDxNm = sx * nmPerPx;
      intraDyNm = sy * nmPerPx;
      const aligned2 = useShift ? shiftImageBilinear(raw2, size, -sx, -sy) : raw2;
      intraAligned2 = aligned2;
      averaged = new Float32Array(raw1.length);
      for (let i = 0; i < raw1.length; i++) {
        averaged[i] = 0.5 * (raw1[i] + aligned2[i]);
      }

      if (phys1 && phys2) {
        const physAligned2 = useShift ? shiftImageBilinear(phys2, size, -sx, -sy) : phys2;
        physIntraAligned2 = physAligned2;
        physAveraged = new Float32Array(phys1.length);
        let diffSq = 0;
        for (let i = 0; i < phys1.length; i++) {
          physAveraged[i] = 0.5 * (phys1[i] + physAligned2[i]);
          const d = phys1[i] - physAligned2[i];
          diffSq += d * d;
        }
        repeatNoiseStd = Math.sqrt(diffSq / Math.max(1, phys1.length)) / Math.SQRT2;
      } else {
        let diffSq = 0;
        for (let i = 0; i < raw1.length; i++) {
          const d = raw1[i] - aligned2[i];
          diffSq += d * d;
        }
        repeatNoiseStd = Math.sqrt(diffSq / Math.max(1, raw1.length)) / Math.SQRT2;
      }

      if (topo1 && topo2) {
        const topoAligned2 = useShift ? shiftImageBilinear(topo2, size, -sx, -sy) : topo2;
        topoAveraged = new Float32Array(topo1.length);
        for (let i = 0; i < topo1.length; i++) {
          topoAveraged[i] = 0.5 * (topo1[i] + topoAligned2[i]);
        }
      } else if (topo1) {
        topoAveraged = new Float32Array(topo1);
      }
    } else {
      averaged = new Float32Array(raw1);
      if (phys1) physAveraged = new Float32Array(phys1);
      if (topo1) topoAveraged = new Float32Array(topo1);
    }

    const { envelope, signalStrength } = buildContrastEnvelope(averaged, size, envSigma);
    let topoEnvelope: Float32Array | undefined;
    let topoStrength = 0;
    if (topoAveraged) {
      const leveledTopo = destripeHorizontal(topoAveraged, size, isHighMag, false);
      const tEnv = buildContrastEnvelope(leveledTopo, size, envSigma);
      topoEnvelope = tEnv.envelope;
      topoStrength = tEnv.signalStrength;
    }

    const satFrac = Math.max(
      pair.scan1.saturatedFraction ?? 0,
      pair.scan2?.saturatedFraction ?? 0
    );
    const isSat = Boolean(pair.scan1.isSaturated || pair.scan2?.isSaturated);

    intraFrames.push({
      biasV: pair.biasV,
      scanIndex: pair.scan1.meta.scanIndex,
      raw1,
      raw2,
      hasRepeat: Boolean(pair.scan2),
      intraAligned2,
      averaged,
      phys1,
      physIntraAligned2,
      physAveraged,
      topoAveraged,
      topoEnvelope,
      topoStrength,
      saturatedFraction: satFrac,
      isSaturated: isSat,
      envelope,
      signalStrength,
      intraDxNm,
      intraDyNm,
      intraPeakQuality,
      repeatNoiseStd,
    });
  }

  // Step 2: Determine chronological acquisition order (critical for Dataset 2 & 4 reverse sweeps!)
  const n = intraFrames.length;
  const chronoIndices = Array.from({ length: n }, (_, i) => i).sort((a, b) => {
    if (intraFrames[a].scanIndex !== intraFrames[b].scanIndex) {
      return intraFrames[a].scanIndex - intraFrames[b].scanIndex;
    }
    return a - b;
  });

  const cumDxPx = new Float64Array(n);
  const cumDyPx = new Float64Array(n);
  const confidence = new Float64Array(n);
  const isReliableReg = new Uint8Array(n);
  const regSources: Array<'current' | 'topography' | 'interpolated'> = new Array(n).fill('interpolated');

  // Choose anchor in chronological order: strongest contrast frame in the high-bias band edges,
  // favoring frames where the defect contrast is well-centered (prevents anchoring on a late drifted corner frame)
  let anchorPos = 0;
  let bestAnchorScore = -1;
  for (let p = 0; p < n; p++) {
    const f = intraFrames[chronoIndices[p]];
    const isBandEdge = Math.abs(f.biasV) >= 1.2;
    let centerWeight = 1.0;
    if (isHighMag) {
      // Compute intensity-weighted centroid of top contrast pixels to reward centered frames
      const env = f.envelope;
      let maxE = 0;
      for (let i = 0; i < env.length; i++) if (env[i] > maxE) maxE = env[i];
      const cut = maxE * 0.6;
      let wSum = 0;
      let wx = 0;
      let wy = 0;
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const v = env[y * size + x];
          if (v >= cut) {
            wSum += v;
            wx += x * v;
            wy += y * v;
          }
        }
      }
      if (wSum > 1e-6) {
        const distFromCenter = Math.hypot(wx / wSum - size * 0.5, wy / wSum - size * 0.5) / (size * 0.5);
        centerWeight = Math.max(0.65, 1.25 - 0.55 * distFromCenter);
      }
    }
    const score = f.signalStrength * (isBandEdge ? 1.2 : 0.85) * centerWeight;
    if (score > bestAnchorScore) {
      bestAnchorScore = score;
      anchorPos = p;
    }
  }
  const anchorIdx = chronoIndices[anchorPos];

  isReliableReg[anchorIdx] = 1;
  confidence[anchorIdx] = 1.0;
  regSources[anchorIdx] = 'current';

  // Running aligned reference envelope prevents cumulative random-walk error
  const refTemplate = new Float32Array(intraFrames[anchorIdx].envelope);
  const anchorTopoEnvelope = intraFrames[anchorIdx].topoEnvelope;
  const refTopoTemplate = anchorTopoEnvelope
    ? new Float32Array(anchorTopoEnvelope)
    : null;
  let refCount = 1;

  // Sweep outward from anchorPos along chronological acquisition order (backward then forward)
  const sweepBranches: number[][] = [];
  const backBranch: number[] = [];
  for (let p = anchorPos - 1; p >= 0; p--) backBranch.push(p);
  const fwdBranch: number[] = [];
  for (let p = anchorPos + 1; p < n; p++) fwdBranch.push(p);
  sweepBranches.push(backBranch, fwdBranch);

  for (const branch of sweepBranches) {
    let lastRelDx = 0;
    let lastRelDy = 0;
    let lastRelPos = anchorPos;

    for (const pos of branch) {
      const idx = chronoIndices[pos];
      const f = intraFrames[idx];
      const gapSteps = Math.max(1, Math.abs(pos - lastRelPos));
      // Allow wide jump across multi-frame low-contrast bandgap gaps (up to ~6.5 nm on 10 nm Dataset 4!)
      const localSearchPx = isHighMag
        ? Math.min(Math.round(size * 0.62), Math.round(16 + gapSteps * 3.8))
        : Math.min(Math.round(size * 0.3), Math.round(12 + gapSteps * 1.0));
      const maxJumpPx = isHighMag
        ? Math.min(interMaxCumShiftPx, 16.0 + (gapSteps - 1) * 3.8)
        : Math.min(interMaxCumShiftPx, 8.5 + (gapSteps - 1) * 0.8);

      // Pre-shift moving envelope by last locked drift with zero-fill so border defects never smear
      const preShiftedEnv =
        Math.abs(lastRelDx) > 0.25 || Math.abs(lastRelDy) > 0.25
          ? shiftImageBilinear(f.envelope, size, -lastRelDx, -lastRelDy, 'zero')
          : f.envelope;

      const hasContrast = f.signalStrength >= minSignalForInter && Math.abs(f.biasV) >= 0.15;
      const corr = phaseCrossCorrelation2D(refTemplate, preShiftedEnv, size, localSearchPx);
      const candDx = lastRelDx + corr.dx;
      const candDy = lastRelDy + corr.dy;
      const jumpDist = Math.hypot(corr.dx, corr.dy);
      const withinBounds = Math.hypot(candDx, candDy) <= interMaxCumShiftPx;
      const smoothEnough = jumpDist <= maxJumpPx && withinBounds;
      const effectiveMinQ =
        isHighMag && gapSteps >= 6 ? Math.max(0.14, params.registrationMinQuality * 0.72) : params.registrationMinQuality;

      if (hasContrast && corr.quality >= effectiveMinQ && smoothEnough) {
        cumDxPx[idx] = candDx;
        cumDyPx[idx] = candDy;
        confidence[idx] = corr.quality;
        isReliableReg[idx] = 1;
        regSources[idx] = 'current';
        lastRelDx = candDx;
        lastRelDy = candDy;
        lastRelPos = pos;

        // Blend high-confidence registered envelope gently into running template
        if (corr.quality > 0.35 && refCount < 12) {
          const shiftedEnv = shiftImageBilinear(f.envelope, size, -candDx, -candDy, 'zero');
          const w = 1 / (refCount + 1);
          for (let p = 0; p < refTemplate.length; p++) {
            refTemplate[p] = refTemplate[p] * (1 - w) + shiftedEnv[p] * w;
          }
          refCount++;
        }
      } else if (refTopoTemplate && f.topoEnvelope && f.topoStrength >= 2.6) {
        const preShiftedTopo =
          Math.abs(lastRelDx) > 0.25 || Math.abs(lastRelDy) > 0.25
            ? shiftImageBilinear(f.topoEnvelope, size, -lastRelDx, -lastRelDy, 'zero')
            : f.topoEnvelope;
        const topoCorr = phaseCrossCorrelation2D(
          refTopoTemplate,
          preShiftedTopo,
          size,
          localSearchPx
        );
        const topoDx = lastRelDx + topoCorr.dx;
        const topoDy = lastRelDy + topoCorr.dy;
        const topoJump = Math.hypot(topoCorr.dx, topoCorr.dy);
        if (
          topoCorr.quality >= params.registrationMinQuality &&
          topoJump <= maxJumpPx &&
          Math.hypot(topoDx, topoDy) <= interMaxCumShiftPx
        ) {
          cumDxPx[idx] = topoDx;
          cumDyPx[idx] = topoDy;
          confidence[idx] = topoCorr.quality;
          isReliableReg[idx] = 1;
          regSources[idx] = 'topography';
          lastRelDx = topoDx;
          lastRelDy = topoDy;
          lastRelPos = pos;
        } else {
          confidence[idx] = Math.max(corr.quality, topoCorr.quality);
          isReliableReg[idx] = 0;
          regSources[idx] = 'interpolated';
        }
      } else {
        confidence[idx] = corr.quality;
        isReliableReg[idx] = 0;
        regSources[idx] = 'interpolated';
      }
    }
  }

  // Step 3: Smooth chronological linear interpolation across remaining low-contrast gap frames
  for (let pos = 0; pos < n; pos++) {
    const idx = chronoIndices[pos];
    if (isReliableReg[idx]) continue;
    let prevPos = pos - 1;
    while (prevPos >= 0 && !isReliableReg[chronoIndices[prevPos]]) prevPos--;
    let nextPos = pos + 1;
    while (nextPos < n && !isReliableReg[chronoIndices[nextPos]]) nextPos++;

    if (prevPos >= 0 && nextPos < n) {
      const prevIdx = chronoIndices[prevPos];
      const nextIdx = chronoIndices[nextPos];
      const t = (pos - prevPos) / (nextPos - prevPos);
      cumDxPx[idx] = cumDxPx[prevIdx] * (1 - t) + cumDxPx[nextIdx] * t;
      cumDyPx[idx] = cumDyPx[prevIdx] * (1 - t) + cumDyPx[nextIdx] * t;
    } else if (prevPos >= 0) {
      const prevIdx = chronoIndices[prevPos];
      cumDxPx[idx] = cumDxPx[prevIdx];
      cumDyPx[idx] = cumDyPx[prevIdx];
    } else if (nextPos < n) {
      const nextIdx = chronoIndices[nextPos];
      cumDxPx[idx] = cumDxPx[nextIdx];
      cumDyPx[idx] = cumDyPx[nextIdx];
    }
  }

  // Step 4: Apply cumulative drift correction shift to every averaged frame (+ physical & topo planes)
  return intraFrames.map((f, i) => {
    const dxPx = cumDxPx[i];
    const dyPx = cumDyPx[i];
    const needsShift = Math.abs(dxPx) > 0.05 || Math.abs(dyPx) > 0.05;
    const aligned = needsShift
      ? shiftImageBilinear(f.averaged, size, -dxPx, -dyPx)
      : new Float32Array(f.averaged);

    const alignedScan1 = f.hasRepeat
      ? needsShift
        ? shiftImageBilinear(f.raw1, size, -dxPx, -dyPx)
        : new Float32Array(f.raw1)
      : undefined;
    const alignedScan2 =
      f.hasRepeat && f.intraAligned2
        ? needsShift
          ? shiftImageBilinear(f.intraAligned2, size, -dxPx, -dyPx)
          : new Float32Array(f.intraAligned2)
        : undefined;

    const physicalAlignedNa = f.physAveraged
      ? needsShift
        ? shiftImageBilinear(f.physAveraged, size, -dxPx, -dyPx)
        : new Float32Array(f.physAveraged)
      : undefined;

    const physicalAlignedScan1Na =
      f.hasRepeat && f.phys1
        ? needsShift
          ? shiftImageBilinear(f.phys1, size, -dxPx, -dyPx)
          : new Float32Array(f.phys1)
        : undefined;
    const physicalAlignedScan2Na =
      f.hasRepeat && f.physIntraAligned2
        ? needsShift
          ? shiftImageBilinear(f.physIntraAligned2, size, -dxPx, -dyPx)
          : new Float32Array(f.physIntraAligned2)
        : undefined;

    const topoAlignedNm = f.topoAveraged
      ? needsShift
        ? shiftImageBilinear(f.topoAveraged, size, -dxPx, -dyPx)
        : new Float32Array(f.topoAveraged)
      : undefined;

    const drift: DriftSample = {
      biasV: f.biasV,
      intraDxNm: Number(f.intraDxNm.toFixed(3)),
      intraDyNm: Number(f.intraDyNm.toFixed(3)),
      intraPeakQuality: Number(f.intraPeakQuality.toFixed(3)),
      repeatNoiseStd: Number(f.repeatNoiseStd.toFixed(4)),
      cumDxNm: Number((dxPx * nmPerPx).toFixed(3)),
      cumDyNm: Number((dyPx * nmPerPx).toFixed(3)),
      interConfidence: Number(confidence[i].toFixed(3)),
      interpolated: !isReliableReg[i],
      registrationSource: regSources[i],
    };

    return {
      biasV: f.biasV,
      size,
      raw1: f.raw1,
      raw2: f.raw2,
      aligned,
      alignedScan1,
      alignedScan2,
      physicalAlignedNa,
      physicalAlignedScan1Na,
      physicalAlignedScan2Na,
      topoAlignedNm,
      saturatedFraction: f.saturatedFraction,
      isSaturated: f.isSaturated,
      drift,
    };
  });
}

/**
 * Module 2A: Collapse the aligned 3D stack I(x, y, V) into Global Master Maps:
 * - Pixel-wise standard deviation across V (on denoised frames)
 * - Max-min contrast range across V
 * - PCA PC1 spatial loading via exact power iteration
 * - Multi-scale Difference-of-Gaussians (DoG) anomaly projection
 */
export function computeMasterMaps(frames: AlignedBiasFrame[], fovNm?: number): MasterMaps {
  const size = frames[0].size;
  const nPix = size * size;
  const nV = frames.length;

  // Mildly denoise each aligned frame before stack variance so single-pixel shot noise
  // doesn't dominate the master projection over true mesoscopic defects.
  const smoothedStack: Float32Array[] = frames.map((f) => gaussianBlur2D(f.aligned, size, 1.8));
  // Center each frame around its own median so global bias brightness offsets don't hide local defects
  const centeredStack: Float32Array[] = smoothedStack.map((img) => {
    const med = medianOf(img);
    const out = new Float32Array(nPix);
    for (let i = 0; i < nPix; i++) out[i] = img[i] - med;
    return out;
  });

  const stdMap = new Float32Array(nPix);
  const rangeMap = new Float32Array(nPix);

  // Compute exact per-frame valid-overlap bounds (excluding extrapolated border strips under drift)
  const validMasks: Uint8Array[] = frames.map((f) => {
    const mask = new Uint8Array(nPix);
    if (fovNm !== undefined && fovNm > 0) {
      const nmPerPx = fovNm / size;
      const shiftX = -f.drift.cumDxNm / nmPerPx;
      const shiftY = -f.drift.cumDyNm / nmPerPx;
      const x0 = Math.max(0, Math.ceil(shiftX));
      const x1 = Math.min(size - 1, Math.floor(size - 1 + shiftX));
      const y0 = Math.max(0, Math.ceil(shiftY));
      const y1 = Math.min(size - 1, Math.floor(size - 1 + shiftY));
      if (x0 <= x1 && y0 <= y1) {
        for (let y = y0; y <= y1; y++) {
          const row = y * size;
          for (let x = x0; x <= x1; x++) {
            mask[row + x] = 1;
          }
        }
      }
      return mask;
    }

    // Fallback when fovNm is omitted by a direct caller: detect clamped border plateaus
    const raw = f.aligned;
    const isShifted = Math.abs(f.drift.cumDxNm) > 0.05 || Math.abs(f.drift.cumDyNm) > 0.05;
    if (!isShifted) {
      mask.fill(1);
      return mask;
    }
    let leftCut = 0;
    while (leftCut < size - 4 && Math.abs(raw[Math.floor(size / 2) * size + leftCut] - raw[Math.floor(size / 2) * size + leftCut + 1]) < 1e-6) {
      leftCut++;
    }
    let rightCut = size - 1;
    while (rightCut > 4 && Math.abs(raw[Math.floor(size / 2) * size + rightCut] - raw[Math.floor(size / 2) * size + rightCut - 1]) < 1e-6) {
      rightCut--;
    }
    let topCut = 0;
    while (topCut < size - 4 && Math.abs(raw[topCut * size + Math.floor(size / 2)] - raw[(topCut + 1) * size + Math.floor(size / 2)]) < 1e-6) {
      topCut++;
    }
    let botCut = size - 1;
    while (botCut > 4 && Math.abs(raw[botCut * size + Math.floor(size / 2)] - raw[(botCut - 1) * size + Math.floor(size / 2)]) < 1e-6) {
      botCut--;
    }
    for (let y = topCut; y <= botCut; y++) {
      const row = y * size;
      for (let x = leftCut; x <= rightCut; x++) {
        mask[row + x] = 1;
      }
    }
    return mask;
  });

  const validCoverage = new Float32Array(nPix);
  for (let p = 0; p < nPix; p++) {
    let mean = 0;
    let minV = Infinity;
    let maxV = -Infinity;
    let cnt = 0;
    for (let v = 0; v < nV; v++) {
      if (!validMasks[v][p]) continue;
      const val = centeredStack[v][p];
      mean += val;
      if (val < minV) minV = val;
      if (val > maxV) maxV = val;
      cnt++;
    }
    const cov = cnt / Math.max(1, nV);
    validCoverage[p] = cov;
    if (cnt < 3) {
      stdMap[p] = 0;
      rangeMap[p] = 0;
      continue;
    }
    mean /= cnt;
    let sq = 0;
    for (let v = 0; v < nV; v++) {
      if (!validMasks[v][p]) continue;
      const d = centeredStack[v][p] - mean;
      sq += d * d;
    }
    // Preserve edge-adjacent defects observed across >= 25% of frames while suppressing tiny drifted corner slivers
    const covWeight = cov >= 0.25 ? 1 : Math.max(0, cov / 0.25);
    stdMap[p] = Math.sqrt(sq / cnt) * covWeight;
    rangeMap[p] = (maxV - minV) * covWeight;
  }

  // Exact PCA PC1 spatial loading on centered (nPix x nV) matrix via V x V Gram matrix power iteration
  const gram = new Float64Array(nV * nV);
  const colMeans = new Float64Array(nPix);
  for (let p = 0; p < nPix; p++) {
    let s = 0;
    let cnt = 0;
    for (let v = 0; v < nV; v++) {
      if (!validMasks[v][p]) continue;
      s += centeredStack[v][p];
      cnt++;
    }
    colMeans[p] = cnt > 0 ? s / cnt : 0;
  }

  let totalVar = 0;
  for (let a = 0; a < nV; a++) {
    const fa = centeredStack[a];
    const ma = validMasks[a];
    for (let b = a; b < nV; b++) {
      const fb = centeredStack[b];
      const mb = validMasks[b];
      let dot = 0;
      for (let p = 0; p < nPix; p++) {
        if (!ma[p] || !mb[p]) continue;
        dot += (fa[p] - colMeans[p]) * (fb[p] - colMeans[p]);
      }
      gram[a * nV + b] = dot;
      gram[b * nV + a] = dot;
    }
    totalVar += gram[a * nV + a];
  }

  // Power iteration for top eigenvector v1 of Gram matrix
  const vec = new Float64Array(nV);
  for (let i = 0; i < nV; i++) vec[i] = 1 / Math.sqrt(nV);
  let lambda1 = 0;
  for (let iter = 0; iter < 30; iter++) {
    const next = new Float64Array(nV);
    for (let a = 0; a < nV; a++) {
      let s = 0;
      const row = a * nV;
      for (let b = 0; b < nV; b++) s += gram[row + b] * vec[b];
      next[a] = s;
    }
    let norm = 0;
    for (let i = 0; i < nV; i++) norm += next[i] * next[i];
    norm = Math.sqrt(norm) + 1e-12;
    lambda1 = norm;
    for (let i = 0; i < nV; i++) vec[i] = next[i] / norm;
  }

  // Spatial loading u1 = |X * v1|
  const pcaMap = new Float32Array(nPix);
  for (let p = 0; p < nPix; p++) {
    let s = 0;
    for (let v = 0; v < nV; v++) {
      if (!validMasks[v][p]) continue;
      s += (centeredStack[v][p] - colMeans[p]) * vec[v];
    }
    const cov = validCoverage[p];
    const covWeight = cov >= 0.25 ? 1 : Math.max(0, cov / 0.25);
    pcaMap[p] = Math.abs(s) * covWeight;
  }

  // Difference-of-Gaussians anomaly map over the std projection
  const gSmall = gaussianBlur2D(stdMap, size, 2.2);
  const gLarge = gaussianBlur2D(stdMap, size, 9.0);
  const dogMap = new Float32Array(nPix);
  for (let i = 0; i < nPix; i++) {
    dogMap[i] = Math.max(0, gSmall[i] - gLarge[i]);
  }

  // Normalize all 4 maps to [0, 1] for consistent visualization & thresholding
  const normalize01 = (arr: Float32Array) => {
    let mn = Infinity;
    let mx = -Infinity;
    for (let i = 0; i < arr.length; i++) {
      if (arr[i] < mn) mn = arr[i];
      if (arr[i] > mx) mx = arr[i];
    }
    const span = mx - mn + 1e-9;
    const out = new Float32Array(arr.length);
    for (let i = 0; i < arr.length; i++) out[i] = (arr[i] - mn) / span;
    return out;
  };

  return {
    size,
    std: normalize01(stdMap),
    range: normalize01(rangeMap),
    pca: normalize01(pcaMap),
    dog: normalize01(dogMap),
    pcaExplainedVarianceRatio: totalVar > 1e-9 ? Math.min(1, lambda1 / totalVar) : 0,
  };
}

export interface DetectedCandidate {
  xPx: number;
  yPx: number;
  xNm: number;
  yNm: number;
  radiusNm: number;
  score: number;
}

/**
 * Module 2B: Multi-Scale DoG & Broad-Blob Anomaly Segmentation on the Master Map.
 * Automatically adapts between compact defects in wide-field 85 nm scans (Datasets 1 & 2)
 * and broad ~4 nm defects spanning 35–45% of high-magnification 10 nm scans (Datasets 3 & 4),
 * including border-adjacent defects near frame edges.
 */
export function detectDefectsDoG(
  masterMap: Float32Array,
  size: number,
  fovNm: number,
  thresholdSigma: number,
  minSeparationNm: number,
  maxDefects = 8
): DetectedCandidate[] {
  const nmPerPx = fovNm / size;
  const isHighMag = fovNm <= 20;

  const response = new Float32Array(masterMap.length);
  if (isHighMag) {
    // High-magnification 10 nm scans: combine broad-scale DoG + lower-quartile background prominence
    // so a 4–5 nm defect spanning 40–50% of the frame isn't suppressed by a narrow DoG kernel.
    const gBroadSmall = gaussianBlur2D(masterMap, size, Math.max(3.5, size * 0.038));
    const gBroadLarge = gaussianBlur2D(masterMap, size, Math.max(18.0, size * 0.22));
    const dogBroad = new Float32Array(masterMap.length);
    let maxDog = 0;
    for (let i = 0; i < masterMap.length; i++) {
      const v = Math.max(0, gBroadSmall[i] - gBroadLarge[i]);
      dogBroad[i] = v;
      if (v > maxDog) maxDog = v;
    }

    const sortedSmooth = new Float32Array(gBroadSmall);
    sortedSmooth.sort();
    const bgFloor = sortedSmooth[Math.floor(sortedSmooth.length * 0.25)];
    let maxProm = 0;
    const prom = new Float32Array(masterMap.length);
    for (let i = 0; i < masterMap.length; i++) {
      const v = Math.max(0, gBroadSmall[i] - bgFloor);
      prom[i] = v;
      if (v > maxProm) maxProm = v;
    }

    for (let i = 0; i < masterMap.length; i++) {
      const nDog = maxDog > 1e-6 ? dogBroad[i] / maxDog : 0;
      const nProm = maxProm > 1e-6 ? prom[i] / maxProm : 0;
      // Weight prominence higher on high-mag scans so border-adjacent defects (Dataset 4 at y≈9 nm)
      // aren't suppressed by Gaussian boundary reflection in gBroadLarge
      response[i] = 0.25 * nDog + 0.75 * nProm;
    }
  } else {
    const gSmall = gaussianBlur2D(masterMap, size, 2.2);
    const gLarge = gaussianBlur2D(masterMap, size, 10.0);
    for (let i = 0; i < masterMap.length; i++) {
      response[i] = Math.max(0, gSmall[i] - gLarge[i]);
    }
  }

  // On high-mag 10 nm scans, search all the way to the border (margin=0) so a defect touching
  // the bottom edge (like Dataset 4 at y≈9.5–10 nm) is detected as a true local maximum instead of
  // being suppressed by a higher pixel at y=size-1 outside the search loop.
  const margin = isHighMag ? 0 : Math.max(8, Math.round(size * 0.08));

  const interior: number[] = [];
  for (let y = margin; y < size - margin; y++) {
    for (let x = margin; x < size - margin; x++) {
      interior.push(response[y * size + x]);
    }
  }
  const sortedInt = [...interior].sort((a, b) => a - b);
  const bgSubset = isHighMag
    ? sortedInt.slice(0, Math.max(10, Math.floor(sortedInt.length * 0.65)))
    : sortedInt;
  const med = medianOf(bgSubset);
  const absDev = bgSubset.map((v) => Math.abs(v - med));
  const madSigma = medianOf(absDev) * 1.4826 + 1e-5;
  let mean = 0;
  for (const v of bgSubset) mean += v;
  mean /= Math.max(1, bgSubset.length);
  let sq = 0;
  for (const v of bgSubset) sq += (v - mean) * (v - mean);
  const stdSigma = Math.sqrt(sq / Math.max(1, bgSubset.length));
  const effectiveSigma = Math.max(madSigma, stdSigma * (isHighMag ? 0.65 : 0.75));
  const threshold = med + thresholdSigma * effectiveSigma;

  // Find strict local maxima above threshold (wider neighborhood on broad high-mag blobs)
  const rawPeaks: Array<{ x: number; y: number; val: number }> = [];
  const win = isHighMag ? 5 : 3;
  for (let y = margin; y < size - margin; y++) {
    for (let x = margin; x < size - margin; x++) {
      const val = response[y * size + x];
      if (val < threshold) continue;
      let isMax = true;
      for (let dy = -win; dy <= win && isMax; dy++) {
        for (let dx = -win; dx <= win; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = x + dx;
          const ny = y + dy;
          if (nx < 0 || nx >= size || ny < 0 || ny >= size) continue;
          if (response[ny * size + nx] > val) {
            isMax = false;
            break;
          }
        }
      }
      if (isMax) {
        rawPeaks.push({ x, y, val });
      }
    }
  }

  rawPeaks.sort((a, b) => b.val - a.val);

  const minSepPx = minSeparationNm / nmPerPx;
  const accepted: DetectedCandidate[] = [];
  const topPeakVal = rawPeaks.length > 0 ? rawPeaks[0].val : 0;

  for (const peak of rawPeaks) {
    if (accepted.length >= maxDefects) break;
    // On high-mag 10 nm scans, reject faint terrace ripples < 55% of primary defect prominence
    if (isHighMag && accepted.length >= 1 && peak.val < med + (topPeakVal - med) * 0.55) {
      continue;
    }
    const tooClose = accepted.some(
      (a) => Math.hypot(a.xPx - peak.x, a.yPx - peak.y) < minSepPx
    );
    if (tooClose) continue;

    // Sub-pixel centroid refinement weighted by response above half-max
    const halfMax = med + 0.5 * (peak.val - med);
    const refineR = isHighMag ? 6 : 3;
    let wSum = 0;
    let wx = 0;
    let wy = 0;
    for (let dy = -refineR; dy <= refineR; dy++) {
      for (let dx = -refineR; dx <= refineR; dx++) {
        const px = peak.x + dx;
        const py = peak.y + dy;
        if (px < 0 || px >= size || py < 0 || py >= size) continue;
        const w = Math.max(0, response[py * size + px] - halfMax);
        wSum += w;
        wx += px * w;
        wy += py * w;
      }
    }
    const cx = wSum > 1e-9 ? wx / wSum : peak.x;
    const cy = wSum > 1e-9 ? wy / wSum : peak.y;

    // Estimate FWHM radius in pixels by radial scan (bounded cleanly for both 85 nm and 10 nm scans)
    let areaPx = 0;
    const scanR = Math.min(
      Math.round(size * 0.42),
      Math.max(8, Math.round((isHighMag ? 4.2 : 12.0) / nmPerPx))
    );
    for (let dy = -scanR; dy <= scanR; dy++) {
      for (let dx = -scanR; dx <= scanR; dx++) {
        if (dx * dx + dy * dy > scanR * scanR) continue;
        const px = Math.round(cx) + dx;
        const py = Math.round(cy) + dy;
        if (px < 0 || px >= size || py < 0 || py >= size) continue;
        if (response[py * size + px] >= halfMax) areaPx++;
      }
    }
    const radiusPx = Math.max(2.5, Math.sqrt(areaPx / Math.PI));

    accepted.push({
      xPx: Number(cx.toFixed(2)),
      yPx: Number(cy.toFixed(2)),
      xNm: Number((cx * nmPerPx).toFixed(2)),
      yNm: Number((cy * nmPerPx).toFixed(2)),
      radiusNm: Number((radiusPx * nmPerPx).toFixed(2)),
      score: Number(((peak.val - med) / effectiveSigma).toFixed(2)),
    });
  }

  // Deterministic ordering so D1/D2 labels stay stable
  accepted.sort((a, b) => a.yNm - b.yNm || a.xNm - b.xNm);
  return accepted;
}

/**
 * Module 2C & 3: Track defect centroid across all aligned frames, extract concentric
 * annulus I-V spectra (with border-safe outer terrace fallback for edge-adjacent 10 nm defects),
 * compute Contrast-to-Noise Ratio (CNR), and flag unreliable intervals.
 */
export function extractAnnulusIVAndCNR(
  frames: AlignedBiasFrame[],
  masterXPx: number,
  masterYPx: number,
  allDefectCentersPx: Array<{ id: string; xPx: number; yPx: number }>,
  selfId: string,
  fovNm: number,
  params: PipelineParams
): {
  track: TrackPoint[];
  rawSpectrum: Array<{
    biasV: number;
    iDefect: number;
    iBg: number;
    sigmaBg: number;
    iDiff: number;
    iDiffScan1?: number;
    iDiffScan2?: number;
    repeatErr?: number;
    cnr: number;
    reliable: boolean;
    isSaturated?: boolean;
    coreSaturatedFraction?: number;
    bgSaturatedFraction?: number;
    localSaturated?: boolean;
  }>;
  overlappingNeighborIds: string[];
} {
  const size = frames[0].size;
  const nmPerPx = fovNm / size;
  const isHighMag = fovNm <= 20;
  const r1Px = params.r1CoreNm / nmPerPx;
  const r2Px = params.r2InnerNm / nmPerPx;
  const r3Px = params.r3OuterNm / nmPerPx;

  // Flag neighboring defects whose local annuli overlap
  const overlappingNeighborIds: string[] = [];
  for (const other of allDefectCentersPx) {
    if (other.id === selfId) continue;
    const distNm = Math.hypot(other.xPx - masterXPx, other.yPx - masterYPx) * nmPerPx;
    if (distNm < params.r3OuterNm + params.r2InnerNm) {
      overlappingNeighborIds.push(other.id);
    }
  }

  const searchRadiusPx = isHighMag
    ? Math.max(5, Math.round(size * 0.09))
    : Math.max(3, Math.round((fovNm * 0.048) / nmPerPx));
  const track: TrackPoint[] = [];
  const rawSpectrum: Array<{
    biasV: number;
    iDefect: number;
    iBg: number;
    sigmaBg: number;
    iDiff: number;
    iDiffScan1?: number;
    iDiffScan2?: number;
    repeatErr?: number;
    cnr: number;
    reliable: boolean;
    isSaturated?: boolean;
    coreSaturatedFraction?: number;
    bgSaturatedFraction?: number;
    localSaturated?: boolean;
  }> = [];

  for (const frame of frames) {
    // Use physical nA plane when available (IBW mode), otherwise normalized [0,1] plane (PNG mode)
    const img = frame.physicalAlignedNa ?? frame.aligned;
    const smooth = gaussianBlur2D(img, size, isHighMag ? 2.2 : 1.5);

    // Measure local background around master coordinate first to judge local contrast
    const bgFirst: number[] = [];
    const ir3 = Math.ceil(r3Px);
    for (let dy = -ir3; dy <= ir3; dy++) {
      for (let dx = -ir3; dx <= ir3; dx++) {
        const r = Math.hypot(dx, dy);
        if (r < r2Px || r > r3Px) continue;
        const px = Math.round(masterXPx + dx);
        const py = Math.round(masterYPx + dy);
        if (px < 0 || px >= size || py < 0 || py >= size) continue;
        bgFirst.push(smooth[py * size + px]);
      }
    }
    const localMed = bgFirst.length >= 20 ? medianOf(bgFirst) : medianOf(smooth);

    // Search tight window around master coordinate for peak |I - localMed|
    let bestX = masterXPx;
    let bestY = masterYPx;
    let bestDev = 0;
    for (let dy = -searchRadiusPx; dy <= searchRadiusPx; dy++) {
      for (let dx = -searchRadiusPx; dx <= searchRadiusPx; dx++) {
        if (dx * dx + dy * dy > searchRadiusPx * searchRadiusPx) continue;
        const px = Math.round(masterXPx) + dx;
        const py = Math.round(masterYPx) + dy;
        if (px < 2 || px >= size - 2 || py < 2 || py >= size - 2) continue;
        const dev = Math.abs(smooth[py * size + px] - localMed);
        if (dev > bestDev) {
          bestDev = dev;
          bestX = px;
          bestY = py;
        }
      }
    }

    // Sub-pixel local centroid around best peak
    let wSum = 0;
    let wx = 0;
    let wy = 0;
    for (let dy = -2; dy <= 2; dy++) {
      for (let dx = -2; dx <= 2; dx++) {
        const px = bestX + dx;
        const py = bestY + dy;
        if (px < 0 || px >= size || py < 0 || py >= size) continue;
        const w = Math.abs(smooth[py * size + px] - localMed);
        wSum += w;
        wx += px * w;
        wy += py * w;
      }
    }
    const candX = wSum > 1e-9 ? wx / wSum : masterXPx;
    const candY = wSum > 1e-9 ? wy / wSum : masterYPx;

    // Exact in-bounds pixel window after cumulative drift shift (-dxPx, -dyPx)
    const shiftX = -frame.drift.cumDxNm / nmPerPx;
    const shiftY = -frame.drift.cumDyNm / nmPerPx;
    const minValidX = Math.max(0, Math.ceil(shiftX));
    const maxValidX = Math.min(size - 1, Math.floor(size - 1 + shiftX));
    const minValidY = Math.max(0, Math.ceil(shiftY));
    const maxValidY = Math.min(size - 1, Math.floor(size - 1 + shiftY));
    const isInBounds = (px: number, py: number) =>
      px >= minValidX && px <= maxValidX && py >= minValidY && py <= maxValidY;

    const samplePlane = (plane: Float32Array, cx: number, cy: number) => {
      let coreSum = 0;
      let coreN = 0;
      let coreSatN = 0;
      const bgVals: number[] = [];
      let bgSatN = 0;
      const SAT_LIMIT_NA = 19.5;
      const isPhysicalPlane = Boolean(frame.physicalAlignedNa);

      const collectAnnulus = (minR: number, maxR: number, strictBounds: boolean) => {
        const iMax = Math.ceil(maxR);
        for (let dy = -iMax; dy <= iMax; dy++) {
          for (let dx = -iMax; dx <= iMax; dx++) {
            const px = Math.round(cx) + dx;
            const py = Math.round(cy) + dy;
            if (px < 0 || px >= size || py < 0 || py >= size) continue;
            if (strictBounds && !isInBounds(px, py)) continue;
            const r = Math.hypot(px - cx, py - cy);
            if (r >= minR && r <= maxR) {
              let insideOther = false;
              for (const other of allDefectCentersPx) {
                if (other.id === selfId) continue;
                if (Math.hypot(px - other.xPx, py - other.yPx) < r2Px) {
                  insideOther = true;
                  break;
                }
              }
              if (!insideOther) {
                const v = plane[py * size + px];
                bgVals.push(v);
                if (isPhysicalPlane && Math.abs(v) >= SAT_LIMIT_NA) bgSatN++;
              }
            }
          }
        }
      };

      const iCore = Math.ceil(r1Px);
      for (let dy = -iCore; dy <= iCore; dy++) {
        for (let dx = -iCore; dx <= iCore; dx++) {
          const px = Math.round(cx) + dx;
          const py = Math.round(cy) + dy;
          if (px < 0 || px >= size || py < 0 || py >= size) continue;
          if (!isInBounds(px, py)) continue;
          if (Math.hypot(px - cx, py - cy) <= r1Px) {
            const v = plane[py * size + px];
            coreSum += v;
            coreN++;
            if (isPhysicalPlane && Math.abs(v) >= SAT_LIMIT_NA) coreSatN++;
          }
        }
      }
      // Fallback if core fell completely outside shifted overlap
      if (coreN === 0) {
        for (let dy = -iCore; dy <= iCore; dy++) {
          for (let dx = -iCore; dx <= iCore; dx++) {
            const px = Math.round(cx) + dx;
            const py = Math.round(cy) + dy;
            if (px < 0 || px >= size || py < 0 || py >= size) continue;
            if (Math.hypot(px - cx, py - cy) <= r1Px) {
              const v = plane[py * size + px];
              coreSum += v;
              coreN++;
              if (isPhysicalPlane && Math.abs(v) >= SAT_LIMIT_NA) coreSatN++;
            }
          }
        }
      }

      collectAnnulus(r2Px, r3Px, true);

      // Border-safe terrace fallback when an edge-adjacent or heavily drifted defect clips the r2–r3 annulus
      if (bgVals.length < 36) {
        const expandedMax = Math.max(r3Px * 1.8, size * 0.72);
        collectAnnulus(r2Px, expandedMax, true);
      }
      if (bgVals.length < 20) {
        collectAnnulus(r2Px, Math.max(r3Px * 1.65, size * 0.65), false);
      }

      const iDefect = coreN > 0 ? coreSum / coreN : 0;
      let bgMean = 0;
      for (const v of bgVals) bgMean += v;
      bgMean = bgVals.length > 0 ? bgMean / bgVals.length : iDefect;
      let bgSq = 0;
      for (const v of bgVals) bgSq += (v - bgMean) * (v - bgMean);
      const sigmaBg = Math.max(Math.sqrt(bgSq / Math.max(1, bgVals.length)), 1e-4);
      const iDiff = iDefect - bgMean;
      const cnr = Math.abs(iDiff) / sigmaBg;
      const coreSatFrac = coreN > 0 ? coreSatN / coreN : 0;
      const bgSatFrac = bgVals.length > 0 ? bgSatN / bgVals.length : 0;
      return { iDefect, iBg: bgMean, sigmaBg, iDiff, cnr, coreSatFrac, bgSatFrac };
    };

    const evalImg = gaussianBlur2D(img, size, isHighMag ? 1.5 : 1.0);
    const masterEval = samplePlane(evalImg, masterXPx, masterYPx);
    const refined = masterEval.cnr >= params.cnrThreshold;

    const finalX = refined ? 0.65 * masterXPx + 0.35 * candX : masterXPx;
    const finalY = refined ? 0.65 * masterYPx + 0.35 * candY : masterYPx;
    const finalSample = refined ? samplePlane(evalImg, finalX, finalY) : masterEval;
    const rawUnfiltered = samplePlane(img, finalX, finalY);

    // Per-bias repeat-scan uncertainty from individual registered Scan 1 and Scan 2
    const scan1Plane = frame.physicalAlignedScan1Na ?? frame.alignedScan1;
    const scan2Plane = frame.physicalAlignedScan2Na ?? frame.alignedScan2;
    let iDiffScan1: number | undefined;
    let iDiffScan2: number | undefined;
    let repeatErr: number | undefined;
    if (scan1Plane && scan2Plane) {
      const s1 = samplePlane(scan1Plane, finalX, finalY).iDiff;
      const s2 = samplePlane(scan2Plane, finalX, finalY).iDiff;
      iDiffScan1 = Number(s1.toFixed(4));
      iDiffScan2 = Number(s2.toFixed(4));
      repeatErr = Number((0.5 * Math.abs(s1 - s2)).toFixed(4));
    }

    const coreSaturatedFraction = frame.physicalAlignedNa
      ? Number(rawUnfiltered.coreSatFrac.toFixed(4))
      : undefined;
    const bgSaturatedFraction = frame.physicalAlignedNa
      ? Number(rawUnfiltered.bgSatFrac.toFixed(4))
      : undefined;
    const localSaturated = Boolean(
      frame.physicalAlignedNa &&
        (rawUnfiltered.coreSatFrac >= 0.01 || rawUnfiltered.bgSatFrac >= 0.01)
    );

    track.push({
      biasV: frame.biasV,
      xPx: Number(finalX.toFixed(2)),
      yPx: Number(finalY.toFixed(2)),
      xNm: Number((finalX * nmPerPx).toFixed(2)),
      yNm: Number((finalY * nmPerPx).toFixed(2)),
      refined,
      localPeakContrast: Number(bestDev.toFixed(4)),
    });

    rawSpectrum.push({
      biasV: frame.biasV,
      iDefect: Number(rawUnfiltered.iDefect.toFixed(4)),
      iBg: Number(rawUnfiltered.iBg.toFixed(4)),
      sigmaBg: Number(finalSample.sigmaBg.toFixed(4)),
      iDiff: Number(rawUnfiltered.iDiff.toFixed(4)),
      iDiffScan1,
      iDiffScan2,
      repeatErr,
      cnr: Number(finalSample.cnr.toFixed(3)),
      reliable: finalSample.cnr >= params.cnrThreshold && !localSaturated,
      isSaturated: frame.isSaturated,
      coreSaturatedFraction,
      bgSaturatedFraction,
      localSaturated,
    });
  }

  return { track, rawSpectrum, overlappingNeighborIds };
}

/** Solve a small m x m linear system A x = b via Gaussian elimination with partial pivoting. */
function solveSmallLinearSystem(A: number[][], b: number[]): number[] | null {
  const m = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < m; col++) {
    let pivot = col;
    for (let r = col + 1; r < m; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < 1e-12) return null;
    if (pivot !== col) {
      const tmp = M[col];
      M[col] = M[pivot];
      M[pivot] = tmp;
    }
    const div = M[col][col];
    for (let c = col; c <= m; c++) M[col][c] /= div;
    for (let r = 0; r < m; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let c = col; c <= m; c++) M[r][c] -= factor * M[col][c];
    }
  }
  return M.map((row) => row[m]);
}

/**
 * Module 4A: Savitzky-Golay polynomial smoothing and first derivative dI/dV.
 * Uses exact quadratic Savitzky-Golay kernels on uniform, unmasked voltage grids;
 * automatically switches to tricube-weighted local polynomial regression (degree 2,
 * falling back to degree 1 when sparse) for non-uniform grids, missing biases, or
 * masked/saturated points so dI/dV stays exact and artifact-free.
 */
export function computeSavGolDerivative(
  voltages: number[],
  values: number[],
  windowSize: 5 | 7 | 9 = 5,
  validMask?: boolean[]
): { smoothed: number[]; derivative: number[] } {
  const n = values.length;
  if (n < 3) {
    if (n === 2 && Math.abs(voltages[1] - voltages[0]) > 1e-9) {
      const slope = Number(((values[1] - values[0]) / (voltages[1] - voltages[0])).toFixed(5));
      return { smoothed: [...values], derivative: [slope, slope] };
    }
    return { smoothed: [...values], derivative: values.map(() => 0) };
  }

  const w: 5 | 7 | 9 = n >= windowSize ? windowSize : 5;
  const hasMasked = Boolean(validMask && validMask.some((ok) => !ok));
  const avgDv = (voltages[n - 1] - voltages[0]) / (n - 1);
  const dvTol = Math.max(1e-4, Math.abs(avgDv) * 1e-3);
  let isUniform = Math.abs(avgDv) > 1e-6 && !hasMasked && n >= w;
  if (isUniform) {
    for (let i = 1; i < n; i++) {
      if (Math.abs(voltages[i] - voltages[i - 1] - avgDv) > dvTol) {
        isUniform = false;
        break;
      }
    }
  }

  if (isUniform) {
    // Exact quadratic Savitzky-Golay smoothing and 1st-derivative kernels
    const smoothKernels: Record<5 | 7 | 9, { c: number[]; norm: number }> = {
      5: { c: [-3, 12, 17, 12, -3], norm: 35 },
      7: { c: [-2, 3, 6, 7, 6, 3, -2], norm: 21 },
      9: { c: [-21, 14, 39, 54, 59, 54, 39, 14, -21], norm: 231 },
    };
    const derivKernels: Record<5 | 7 | 9, { c: number[]; norm: number }> = {
      5: { c: [-2, -1, 0, 1, 2], norm: 10 },
      7: { c: [-3, -2, -1, 0, 1, 2, 3], norm: 28 },
      9: { c: [-4, -3, -2, -1, 0, 1, 2, 3, 4], norm: 60 },
    };

    const half = (w - 1) >> 1;
    const sk = smoothKernels[w];
    const dk = derivKernels[w];
    const smoothed = new Array<number>(n);
    const derivative = new Array<number>(n);

    for (let i = 0; i < n; i++) {
      let sAcc = 0;
      let dAcc = 0;
      for (let k = -half; k <= half; k++) {
        const idx = i + k;
        let val: number;
        if (idx < 0) {
          val = 2 * values[0] - values[Math.min(n - 1, -idx)];
        } else if (idx >= n) {
          val = 2 * values[n - 1] - values[Math.max(0, 2 * (n - 1) - idx)];
        } else {
          val = values[idx];
        }
        sAcc += val * sk.c[k + half];
        dAcc += val * dk.c[k + half];
      }
      smoothed[i] = Number((sAcc / sk.norm).toFixed(5));
      derivative[i] = Number((dAcc / (dk.norm * avgDv)).toFixed(5));
    }

    return { smoothed, derivative };
  }

  // Non-uniform grid / missing bias / masked-point fallback: local tricube-weighted polynomial fit
  const validIndices: number[] = [];
  for (let i = 0; i < n; i++) {
    if (!validMask || validMask[i]) validIndices.push(i);
  }
  const sourceIndices = validIndices.length > 0 ? validIndices : Array.from({ length: n }, (_, i) => i);
  const kNeighbors = Math.min(sourceIndices.length, Math.max(windowSize, 3));
  const smoothed = new Array<number>(n);
  const derivative = new Array<number>(n);

  for (let i = 0; i < n; i++) {
    const v0 = voltages[i];
    const ranked = sourceIndices
      .map((j) => ({ j, dist: Math.abs(voltages[j] - v0) }))
      .sort((a, b) => a.dist - b.dist)
      .slice(0, kNeighbors);

    const h = Math.max(ranked[ranked.length - 1].dist * 1.05, 1e-6);
    const tryFit = (deg: number): number[] | null => {
      const m = deg + 1;
      const A = Array.from({ length: m }, () => new Array<number>(m).fill(0));
      const b = new Array<number>(m).fill(0);
      for (const { j, dist } of ranked) {
        const t = Math.min(1, dist / h);
        const wt = Math.pow(1 - t * t * t, 3);
        const u = voltages[j] - v0;
        const y = values[j];
        const powers = [1];
        for (let p = 1; p < m; p++) powers.push(powers[p - 1] * u);
        for (let r = 0; r < m; r++) {
          b[r] += wt * powers[r] * y;
          for (let c = 0; c < m; c++) {
            A[r][c] += wt * powers[r] * powers[c];
          }
        }
      }
      return solveSmallLinearSystem(A, b);
    };

    const coeffs =
      (ranked.length >= 3 ? tryFit(2) : null) ??
      (ranked.length >= 2 ? tryFit(1) : null);

    if (coeffs) {
      smoothed[i] = Number(coeffs[0].toFixed(5));
      derivative[i] = Number((coeffs[1] ?? 0).toFixed(5));
    } else {
      smoothed[i] = Number(values[ranked[0].j].toFixed(5));
      derivative[i] = 0;
    }
  }

  return { smoothed, derivative };
}

/** Detect prominent mid-gap state onset/peaks in |dI/dV| within |V| <= 1.85 V. */
export function detectInGapPeaks(
  spectrum: SpectrumPoint[],
  currentUnit: 'nA' | 'norm' = 'norm'
): InGapPeak[] {
  if (spectrum.length < 3) return [];
  const absFloor = currentUnit === 'nA' ? 0.35 : 0.22;
  const mags = spectrum.map((s) => Math.abs(s.dIdV));
  const medMag = medianOf(mags);
  const threshold = Math.max(absFloor, medMag * 1.5);

  const peaks: InGapPeak[] = [];
  for (let i = 1; i < spectrum.length - 1; i++) {
    const pt = spectrum[i];
    if (Math.abs(pt.biasV) > 1.85) continue;
    // Must be near a reliable bias point
    const nearReliable =
      pt.reliable || spectrum[i - 1].reliable || spectrum[i + 1].reliable;
    if (!nearReliable) continue;

    const mag = Math.abs(pt.dIdV);
    const prevMag = Math.abs(spectrum[i - 1].dIdV);
    const nextMag = Math.abs(spectrum[i + 1].dIdV);

    if (mag > prevMag && mag >= nextMag && mag > threshold) {
      const polarity: 'positive' | 'negative' = pt.biasV >= 0 ? 'positive' : 'negative';
      peaks.push({
        biasV: pt.biasV,
        magnitude: Number(mag.toFixed(3)),
        polarity,
        label:
          polarity === 'negative'
            ? `In-gap valence resonance (${pt.biasV.toFixed(2)} V)`
            : `Band-edge / conduction onset (+${pt.biasV.toFixed(2)} V)`,
      });
    }
  }
  peaks.sort((a, b) => b.magnitude - a.magnitude);
  return peaks.slice(0, 3);
}

/** Group contiguous unreliable bias voltages into readable intervals. */
function computeUnreliableRanges(
  spectrum: Array<{ biasV: number; reliable: boolean }>
): Array<{ startV: number; endV: number }> {
  // Sort ascending by biasV for clean intervals
  const sorted = [...spectrum].sort((a, b) => a.biasV - b.biasV);
  const ranges: Array<{ startV: number; endV: number }> = [];
  let start: number | null = null;
  let prev = 0;

  for (const pt of sorted) {
    if (!pt.reliable) {
      if (start === null) start = pt.biasV;
      prev = pt.biasV;
    } else if (start !== null) {
      ranges.push({ startV: start, endV: prev });
      start = null;
    }
  }
  if (start !== null) {
    ranges.push({ startV: start, endV: prev });
  }
  return ranges;
}

/**
 * Module 4B: 2D PCA + Deterministic K-Means++ clustering over defect + pristine terrace
 * spectral feature vectors [I_diff(V), 0.5 * dI/dV(V)].
 */
export function clusterSpectralEntities(
  featureMatrix: number[][],
  k: number
): {
  assignments: number[];
  coords2D: Array<[number, number]>;
  varianceExplained: [number, number];
  silhouetteScore: number | null;
} {
  const n = featureMatrix.length;
  if (n === 0) {
    return { assignments: [], coords2D: [], varianceExplained: [0, 0], silhouetteScore: null };
  }
  const d = featureMatrix[0].length;
  const effK = Math.max(1, Math.min(k, n));

  // Center features
  const mean = new Float64Array(d);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) mean[j] += featureMatrix[i][j];
  }
  for (let j = 0; j < d; j++) mean[j] /= n;

  const X: Float64Array[] = featureMatrix.map((row) => {
    const out = new Float64Array(d);
    for (let j = 0; j < d; j++) out[j] = row[j] - mean[j];
    return out;
  });

  // Compute N x N Gram matrix for fast exact 2D PCA
  const G = new Float64Array(n * n);
  let totalVar = 0;
  for (let a = 0; a < n; a++) {
    for (let b = a; b < n; b++) {
      let dot = 0;
      for (let j = 0; j < d; j++) dot += X[a][j] * X[b][j];
      G[a * n + b] = dot;
      G[b * n + a] = dot;
    }
    totalVar += G[a * n + a];
  }

  const powerEig = (mat: Float64Array, initSeed: number) => {
    const v = new Float64Array(n);
    for (let i = 0; i < n; i++) v[i] = Math.sin((i + 1) * initSeed + 0.37);
    let norm = Math.hypot(...Array.from(v)) + 1e-12;
    for (let i = 0; i < n; i++) v[i] /= norm;

    let eigVal = 0;
    for (let it = 0; it < 40; it++) {
      const next = new Float64Array(n);
      for (let a = 0; a < n; a++) {
        let s = 0;
        for (let b = 0; b < n; b++) s += mat[a * n + b] * v[b];
        next[a] = s;
      }
      norm = Math.hypot(...Array.from(next)) + 1e-12;
      eigVal = norm;
      for (let i = 0; i < n; i++) v[i] = next[i] / norm;
    }
    return { v, eigVal };
  };

  const e1 = powerEig(G, 1.13);
  // Deflate G by rank-1 e1
  const G2 = new Float64Array(G);
  for (let a = 0; a < n; a++) {
    for (let b = 0; b < n; b++) {
      G2[a * n + b] -= e1.eigVal * e1.v[a] * e1.v[b];
    }
  }
  const e2 = powerEig(G2, 2.71);

  const coords2D: Array<[number, number]> = [];
  const s1 = Math.sqrt(Math.max(0, e1.eigVal));
  const s2 = Math.sqrt(Math.max(0, e2.eigVal));
  for (let i = 0; i < n; i++) {
    coords2D.push([
      Number((e1.v[i] * s1).toFixed(4)),
      Number((e2.v[i] * s2).toFixed(4)),
    ]);
  }

  const var1 = totalVar > 1e-12 ? Math.min(1, e1.eigVal / totalVar) : 0;
  const var2 = totalVar > 1e-12 ? Math.min(1 - var1, e2.eigVal / totalVar) : 0;

  // Deterministic K-Means++ initialization (farthest-point seeding) on standardized full features
  const centroids: Float64Array[] = [];
  // Seed 0 = point with largest norm from mean
  let firstIdx = 0;
  let maxNorm = -1;
  for (let i = 0; i < n; i++) {
    let nm = 0;
    for (let j = 0; j < d; j++) nm += X[i][j] * X[i][j];
    if (nm > maxNorm) {
      maxNorm = nm;
      firstIdx = i;
    }
  }
  centroids.push(new Float64Array(X[firstIdx]));

  const distSq = (a: Float64Array, b: Float64Array) => {
    let s = 0;
    for (let j = 0; j < a.length; j++) {
      const diff = a[j] - b[j];
      s += diff * diff;
    }
    return s;
  };

  while (centroids.length < effK) {
    let farIdx = 0;
    let farDist = -1;
    for (let i = 0; i < n; i++) {
      let minD = Infinity;
      for (const c of centroids) {
        const dd = distSq(X[i], c);
        if (dd < minD) minD = dd;
      }
      if (minD > farDist) {
        farDist = minD;
        farIdx = i;
      }
    }
    centroids.push(new Float64Array(X[farIdx]));
  }

  const assignments = new Array<number>(n).fill(0);
  for (let iter = 0; iter < 25; iter++) {
    let changed = false;
    for (let i = 0; i < n; i++) {
      let bestC = 0;
      let bestD = Infinity;
      for (let c = 0; c < effK; c++) {
        const dd = distSq(X[i], centroids[c]);
        if (dd < bestD) {
          bestD = dd;
          bestC = c;
        }
      }
      if (assignments[i] !== bestC) {
        assignments[i] = bestC;
        changed = true;
      }
    }
    if (!changed && iter > 0) break;

    for (let c = 0; c < effK; c++) {
      const sum = new Float64Array(d);
      let cnt = 0;
      for (let i = 0; i < n; i++) {
        if (assignments[i] === c) {
          for (let j = 0; j < d; j++) sum[j] += X[i][j];
          cnt++;
        }
      }
      if (cnt > 0) {
        for (let j = 0; j < d; j++) centroids[c][j] = sum[j] / cnt;
      }
    }
  }

  // Compute mean silhouette score in [-1, 1] when there are >= 2 non-empty clusters and n > effK
  const activeClusters = new Set(assignments);
  let silhouetteScore: number | null = null;
  if (activeClusters.size >= 2 && n > activeClusters.size) {
    let silSum = 0;
    let validN = 0;
    for (let i = 0; i < n; i++) {
      const ci = assignments[i];
      let intraSum = 0;
      let intraCnt = 0;
      const interSums = new Map<number, { sum: number; cnt: number }>();
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        const dIJ = Math.sqrt(distSq(X[i], X[j]));
        const cj = assignments[j];
        if (cj === ci) {
          intraSum += dIJ;
          intraCnt++;
        } else {
          const entry = interSums.get(cj) ?? { sum: 0, cnt: 0 };
          entry.sum += dIJ;
          entry.cnt++;
          interSums.set(cj, entry);
        }
      }
      if (intraCnt === 0) {
        // Singleton cluster has silhouette 0 by convention
        validN++;
        continue;
      }
      const aI = intraSum / intraCnt;
      let bI = Infinity;
      for (const entry of interSums.values()) {
        const avg = entry.sum / entry.cnt;
        if (avg < bI) bI = avg;
      }
      const denom = Math.max(aI, bI);
      silSum += denom > 1e-12 ? (bI - aI) / denom : 0;
      validN++;
    }
    silhouetteScore = validN > 0 ? Number((silSum / validN).toFixed(3)) : null;
  }

  return {
    assignments,
    coords2D,
    varianceExplained: [Number(var1.toFixed(4)), Number(var2.toFixed(4))],
    silhouetteScore,
  };
}

/**
 * Estimate the semiconductor sub-gap bias window [vbmV, cbmV] from pristine terrace
 * background current I_bg(V) by locating where |I_bg(V)| rises above a fraction of the
 * band-edge current on the negative and positive bias sides. Falls back cleanly to
 * [fallbackMinV, fallbackMaxV] when running on per-frame normalized PNGs or flat curves.
 */
export function estimateSubGapWindowFromTerrace(
  voltages: number[],
  terraceCurrentNa: number[],
  fallbackMinV = -1.75,
  fallbackMaxV = 0.90,
  onsetFraction = 0.15
): [number, number] {
  if (voltages.length < 5 || voltages.length !== terraceCurrentNa.length) {
    return [fallbackMinV, fallbackMaxV];
  }
  const pts = voltages
    .map((v, i) => ({ v, absI: Math.abs(terraceCurrentNa[i]) }))
    .sort((a, b) => a.v - b.v);

  const negPts = pts.filter((p) => p.v < 0);
  const posPts = pts.filter((p) => p.v > 0);
  const maxNeg = negPts.reduce((m, p) => Math.max(m, p.absI), 0);
  const maxPos = posPts.reduce((m, p) => Math.max(m, p.absI), 0);

  if (maxNeg < 0.15 && maxPos < 0.15) {
    return [fallbackMinV, fallbackMaxV];
  }

  // Walk outward from 0 V toward negative and positive bias until |I_bg| exceeds onsetFraction * peak
  let vMin = fallbackMinV;
  if (maxNeg >= 0.15) {
    const negThresh = maxNeg * onsetFraction;
    const negOut = [...negPts].sort((a, b) => b.v - a.v); // 0 -> -max
    let found = false;
    for (const p of negOut) {
      if (p.absI >= negThresh) {
        vMin = p.v;
        found = true;
        break;
      }
    }
    if (!found) vMin = negPts[0].v;
  }

  let vMax = fallbackMaxV;
  if (maxPos >= 0.15) {
    const posThresh = maxPos * onsetFraction;
    const posOut = [...posPts].sort((a, b) => a.v - b.v); // 0 -> +max
    let found = false;
    for (const p of posOut) {
      if (p.absI >= posThresh) {
        vMax = p.v;
        found = true;
        break;
      }
    }
    if (!found) vMax = posPts[posPts.length - 1].v;
  }

  if (vMax - vMin < 0.4) {
    return [fallbackMinV, fallbackMaxV];
  }
  return [Number(vMin.toFixed(2)), Number(vMax.toFixed(2))];
}

/**
 * Identify contiguous bias intervals consistent with electronic in-gap / mid-gap states
 * inside the MoS2 sub-gap window [-1.75 V, +0.90 V], combining CNR reliability,
 * polarity inversion against positive-bias baseline, and |dI/dV| local conductance features.
 */
export function detectInGapWindows(
  spectrum: SpectrumPoint[],
  currentUnit: 'nA' | 'norm',
  subGapMinV = -1.75,
  subGapMaxV = 0.90
): InGapWindow[] {
  const sorted = [...spectrum].sort((a, b) => a.biasV - b.biasV);
  const gapMin = Math.min(subGapMinV, subGapMaxV);
  const gapMax = Math.max(subGapMinV, subGapMaxV);
  const gapSpan = Math.max(0.2, gapMax - gapMin);
  const posRefCutoff = Math.max(0.2, gapMax - 0.1);
  const posRefPts = sorted.filter((p) => p.biasV >= posRefCutoff && p.reliable);
  const posRefMean =
    posRefPts.length > 0
      ? posRefPts.reduce((s, p) => s + p.iDiff, 0) / posRefPts.length
      : 0;

  const minDiff = currentUnit === 'nA' ? 0.15 : 0.025;
  const minDidV = currentUnit === 'nA' ? 0.45 : 0.18;

  // Identify indices inside [gapMin, gapMax] that show reliable in-gap contrast or dI/dV resonance
  const activeFlags = sorted.map((pt, idx) => {
    if (pt.biasV < gapMin || pt.biasV > gapMax) return false;
    const mag = Math.abs(pt.iDiff);
    const inverted =
      posRefMean !== 0 &&
      pt.iDiff * posRefMean < -(currentUnit === 'nA' ? 0.08 : 0.0012);
    const hasDidV = Math.abs(pt.dIdV) >= minDidV;
    if (pt.reliable && (inverted || (mag >= minDiff && (hasDidV || pt.cnr >= 2.2)))) {
      return true;
    }
    // Include adjacent shoulder points where dI/dV peaks strongly next to a reliable point
    const prevRel = idx > 0 && sorted[idx - 1].reliable;
    const nextRel = idx < sorted.length - 1 && sorted[idx + 1].reliable;
    if ((prevRel || nextRel) && hasDidV && pt.cnr >= 1.35 && mag >= minDiff * 0.7) {
      return true;
    }
    return false;
  });

  // Bridge isolated 1-step dips inside a wider in-gap resonance
  for (let i = 1; i < sorted.length - 1; i++) {
    if (
      !activeFlags[i] &&
      activeFlags[i - 1] &&
      activeFlags[i + 1] &&
      sorted[i].biasV >= gapMin &&
      sorted[i].biasV <= gapMax &&
      sorted[i].cnr >= 1.15
    ) {
      activeFlags[i] = true;
    }
  }

  const windows: InGapWindow[] = [];
  let startIdx: number | null = null;

  const flushWindow = (sIdx: number, eIdx: number) => {
    const slice = sorted.slice(sIdx, eIdx + 1);
    if (slice.length === 0) return;

    let peakPt = slice[0];
    let peakDidV = 0;
    let sumIDiff = 0;
    let invCount = 0;
    for (const pt of slice) {
      if (pt.cnr > peakPt.cnr) peakPt = pt;
      if (Math.abs(pt.dIdV) > Math.abs(peakDidV)) peakDidV = pt.dIdV;
      sumIDiff += pt.iDiff;
      if (
        posRefMean !== 0 &&
        pt.iDiff * posRefMean < -(currentUnit === 'nA' ? 0.08 : 0.0012)
      ) {
        invCount++;
      }
    }

    const meanIDiff = sumIDiff / slice.length;
    const polarityInverted = invCount > 0;
    const centerV = 0.5 * (slice[0].biasV + slice[slice.length - 1].biasV);
    const confidence: InGapWindow['confidence'] =
      peakPt.cnr >= 3.0 || (polarityInverted && peakPt.cnr >= 2.0)
        ? 'high'
        : peakPt.cnr >= 2.0
          ? 'moderate'
          : 'tentative';

    const relPos = (centerV - gapMin) / gapSpan;
    let mechanism: string;
    if (polarityInverted && relPos >= 0.25 && relPos <= 0.72) {
      mechanism = 'Polarity-inverted mid-gap impurity state (enhanced local tunneling)';
    } else if (relPos < 0.25) {
      mechanism = 'Valence-band-edge / shallow acceptor resonance';
    } else if (relPos > 0.72) {
      mechanism = 'Conduction-side sub-gap state / local barrier modulation';
    } else {
      mechanism = 'Localized mid-gap electronic state near Fermi level';
    }

    windows.push({
      startV: Number(slice[0].biasV.toFixed(2)),
      endV: Number(slice[slice.length - 1].biasV.toFixed(2)),
      peakV: Number(peakPt.biasV.toFixed(2)),
      peakCnr: Number(peakPt.cnr.toFixed(2)),
      peakDidV: Number(peakDidV.toFixed(3)),
      meanIDiff: Number(meanIDiff.toFixed(4)),
      polarityInverted,
      confidence,
      mechanism,
    });
  };

  for (let i = 0; i < sorted.length; i++) {
    if (activeFlags[i]) {
      if (startIdx === null) startIdx = i;
    } else if (startIdx !== null) {
      flushWindow(startIdx, i - 1);
      startIdx = null;
    }
  }
  if (startIdx !== null) flushWindow(startIdx, sorted.length - 1);

  windows.sort((a, b) => b.peakCnr - a.peakCnr);
  return windows.slice(0, 4);
}

/**
 * Quantify current-map spatial morphology (FWHM, aspect ratio, eccentricity, radial decay,
 * edge proximity) and fuse with local spectroscopy & in-gap windows for joint defect classification.
 */
export function computeDefectMorphology(
  masterMap: Float32Array,
  size: number,
  seed: { xPx: number; yPx: number; xNm: number; yNm: number; radiusNm: number },
  spectrum: SpectrumPoint[],
  inGapWindows: InGapWindow[],
  fovNm: number,
  currentUnit: 'nA' | 'norm',
  topoSignature: DefectTrack['topoSignature']
): DefectMorphology {
  const nmPerPx = fovNm / size;
  const fwhmNm = Number(Math.max(0.4, seed.radiusNm * 2).toFixed(2));
  const fovFraction = Number(Math.min(1, fwhmNm / Math.max(0.1, fovNm)).toFixed(3));

  const winPx = Math.max(
    6,
    Math.min(Math.round(size * 0.34), Math.round((seed.radiusNm * 2.1) / nmPerPx))
  );
  const cx = seed.xPx;
  const cy = seed.yPx;

  // Estimate local baseline from ring around winPx
  const ringVals: number[] = [];
  for (let dy = -winPx; dy <= winPx; dy++) {
    for (let dx = -winPx; dx <= winPx; dx++) {
      const r = Math.hypot(dx, dy);
      if (r < winPx * 0.72 || r > winPx) continue;
      const px = Math.round(cx + dx);
      const py = Math.round(cy + dy);
      if (px < 0 || px >= size || py < 0 || py >= size) continue;
      ringVals.push(masterMap[py * size + px]);
    }
  }
  const bgBase = ringVals.length >= 12 ? medianOf(ringVals) : medianOf(masterMap);

  // 2nd central moments weighted by contrast above local baseline
  let wSum = 0;
  let mxx = 0;
  let myy = 0;
  let mxy = 0;
  let innerSum = 0;
  let innerN = 0;
  let haloSum = 0;
  let haloN = 0;
  const rPx = Math.max(2, seed.radiusNm / nmPerPx);

  for (let dy = -winPx; dy <= winPx; dy++) {
    for (let dx = -winPx; dx <= winPx; dx++) {
      const r = Math.hypot(dx, dy);
      if (r > winPx) continue;
      const px = Math.round(cx + dx);
      const py = Math.round(cy + dy);
      if (px < 0 || px >= size || py < 0 || py >= size) continue;
      const val = Math.max(0, masterMap[py * size + px] - bgBase);
      if (r <= rPx * 0.6) {
        innerSum += val;
        innerN++;
      } else if (r >= rPx * 0.8 && r <= rPx * 1.65) {
        haloSum += val;
        haloN++;
      }
      if (r <= rPx * 1.5 && val > 0) {
        wSum += val;
        mxx += val * dx * dx;
        myy += val * dy * dy;
        mxy += val * dx * dy;
      }
    }
  }

  let aspectRatio = 1.0;
  let eccentricity = 0.0;
  if (wSum > 1e-9) {
    const cxx = mxx / wSum;
    const cyy = myy / wSum;
    const cxy = mxy / wSum;
    const tr = cxx + cyy;
    const disc = Math.sqrt(Math.max(0, (cxx - cyy) * (cxx - cyy) + 4 * cxy * cxy));
    const l1 = Math.max(1e-4, 0.5 * (tr + disc));
    const l2 = Math.max(1e-4, 0.5 * (tr - disc));
    aspectRatio = Math.min(4.0, Math.sqrt(l1 / l2));
    eccentricity = Math.sqrt(Math.max(0, 1 - l2 / l1));
  }

  const innerMean = innerN > 0 ? innerSum / innerN : 0;
  const haloMean = haloN > 0 ? haloSum / haloN : 0;
  const radialDecayPerNm =
    innerMean > 1e-6 && seed.radiusNm > 0.1
      ? Math.max(0, (innerMean - haloMean) / (innerMean * seed.radiusNm))
      : 0;

  // Polarity & rectification from spectroscopy curve
  const polCutoff = currentUnit === 'nA' ? 0.18 : 0.03;
  const posPts = spectrum.filter((s) => s.biasV >= 0.5 && s.reliable);
  const negPts = spectrum.filter((s) => s.biasV <= -0.25 && s.reliable);
  const posMean =
    posPts.length > 0 ? posPts.reduce((a, b) => a + b.iDiff, 0) / posPts.length : 0;
  const negMean =
    negPts.length > 0 ? negPts.reduce((a, b) => a + b.iDiff, 0) / negPts.length : 0;

  const classifyPol = (v: number): 'dark_suppressed' | 'bright_enhanced' | 'neutral' =>
    v <= -polCutoff ? 'dark_suppressed' : v >= polCutoff ? 'bright_enhanced' : 'neutral';

  const posBiasPolarity = classifyPol(posMean);
  const negBiasPolarity = classifyPol(negMean);
  const epsRect = currentUnit === 'nA' ? 0.08 : 0.015;
  const rectificationRatio = Math.min(
    99.9,
    Math.max(0.01, Math.abs(posMean) / Math.max(Math.abs(negMean), epsRect))
  );

  const borderDistNm = Math.min(
    seed.xNm,
    fovNm - seed.xNm,
    seed.yNm,
    fovNm - seed.yNm
  );
  const edgeProximity: 'interior' | 'near_border' =
    borderDistNm < fovNm * 0.18 ? 'near_border' : 'interior';

  // Spatial morphology class
  let morphologyClass: string;
  if (edgeProximity === 'near_border' && fovFraction >= 0.25) {
    morphologyClass = 'Border-adjacent extended screening halo';
  } else if (aspectRatio >= 1.48) {
    morphologyClass = 'Elongated / anisotropic defect complex';
  } else if (fovFraction >= 0.28 || fwhmNm >= 4.0 && fovNm <= 20) {
    morphologyClass = 'Broad isotropic electrostatic halo';
  } else if (fwhmNm <= 9.0) {
    morphologyClass = 'Compact circular point defect';
  } else {
    morphologyClass = 'Extended mesoscopic defect domain';
  }

  // Joint morphology + spectroscopy classification
  const hasInvertedMidGap = inGapWindows.some((w) => w.polarityInverted);
  const hasDeepNeg = spectrum.some(
    (s) => s.biasV <= -1.7 && s.reliable && Math.abs(s.iDiff) > polCutoff * 1.5
  );
  const topoTag =
    topoSignature === 'protrusion'
      ? ' (adatom/protrusion)'
      : topoSignature === 'depression'
        ? ' (vacancy/pit)'
        : '';

  let specTag: string;
  if (hasInvertedMidGap) {
    specTag = 'Mid-Gap Polarity-Inverting Impurity';
  } else if (hasDeepNeg && posBiasPolarity === 'dark_suppressed') {
    specTag = 'Valence-Edge Trap / Band-Bending Suppressor';
  } else if (posBiasPolarity === 'dark_suppressed' && negBiasPolarity === 'dark_suppressed') {
    specTag = 'Bipolar Current-Suppressing Barrier Defect';
  } else if (rectificationRatio >= 2.5 || rectificationRatio <= 0.4) {
    specTag = 'Asymmetric Rectifying Defect State';
  } else {
    specTag = 'Localized Sub-Gap Perturbation';
  }

  const morphShort =
    aspectRatio >= 1.48
      ? 'Anisotropic Complex'
      : fovFraction >= 0.28
        ? 'Broad Screening Halo'
        : 'Compact Point Site';

  return {
    fwhmNm,
    fovFraction,
    aspectRatio: Number(aspectRatio.toFixed(2)),
    eccentricity: Number(eccentricity.toFixed(3)),
    radialDecayPerNm: Number(radialDecayPerNm.toFixed(3)),
    posBiasPolarity,
    negBiasPolarity,
    rectificationRatio: Number(rectificationRatio.toFixed(2)),
    edgeProximity,
    morphologyClass,
    jointClassification: `${morphShort} · ${specTag}${topoTag}`,
  };
}

/**
 * Execute the complete 4-module pipeline purely in TypeScript on decoded bias scan pairs.
 * Deterministic and fast (<150 ms for 82 128x128 frames).
 */
export function runCompletePipeline(
  pairs: BiasPairInput[],
  fovNm: number,
  params: PipelineParams,
  manualProbes: Array<{ id: string; label: string; xNm: number; yNm: number }> = []
): PipelineOutput {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const size = pairs[0].scan1.size;
  const nmPerPx = fovNm / size;

  // Determine chronological sweep direction from scanIndex ordering
  const chronoPairs = [...pairs].sort(
    (a, b) => a.scan1.meta.scanIndex - b.scan1.meta.scanIndex
  );
  const sweepOrder: PipelineOutput['sweepOrder'] =
    chronoPairs.length <= 1
      ? 'single'
      : chronoPairs[0].biasV >= chronoPairs[chronoPairs.length - 1].biasV
        ? 'descending'
        : 'ascending';

  // MODULE 1: Drift Correction & Scan Registration
  const frames = registerVoltageStack(pairs, fovNm, params);

  // MODULE 2: Master Maps & Unsupervised Defect Detection
  const masterMaps = computeMasterMaps(frames, fovNm);
  const activeMaster = masterMaps[params.masterProjection];
  const autoCandidates = detectDefectsDoG(
    activeMaster,
    size,
    fovNm,
    params.detectionThresholdSigma,
    params.minDefectSeparationNm
  );

  // Combine auto-detected defects + user-placed manual probes
  const allSeeds: Array<{
    id: string;
    label: string;
    isManualProbe: boolean;
    xPx: number;
    yPx: number;
    xNm: number;
    yNm: number;
    radiusNm: number;
    score: number;
  }> = [
    ...autoCandidates.map((c, idx) => ({
      id: `D${idx + 1}`,
      label: `Defect D${idx + 1}`,
      isManualProbe: false,
      xPx: c.xPx,
      yPx: c.yPx,
      xNm: c.xNm,
      yNm: c.yNm,
      radiusNm: c.radiusNm,
      score: c.score,
    })),
    ...manualProbes.map((p) => ({
      id: p.id,
      label: p.label,
      isManualProbe: true,
      xPx: p.xNm / nmPerPx,
      yPx: p.yNm / nmPerPx,
      xNm: p.xNm,
      yNm: p.yNm,
      radiusNm: params.r1CoreNm,
      score: 0,
    })),
  ];

  const centersList = allSeeds.map((s) => ({ id: s.id, xPx: s.xPx, yPx: s.yPx }));

  const currentUnit: 'nA' | 'norm' = frames.some((f) => Boolean(f.physicalAlignedNa)) ? 'nA' : 'norm';
  const hasTopography = frames.some((f) => Boolean(f.topoAlignedNm));
  const saturatedFrameCount = frames.filter((f) => f.isSaturated).length;
  const meanRepeatNoise =
    frames.reduce((s, f) => s + f.drift.repeatNoiseStd, 0) / Math.max(1, frames.length);

  // Resolve sub-gap window [minV, maxV]: auto-estimate from terrace median I(V) on physical nA stacks if enabled
  const activeSubGapWindow: [number, number] =
    params.autoSubGapWindow && currentUnit === 'nA'
      ? estimateSubGapWindowFromTerrace(
          frames.map((f) => f.biasV),
          frames.map((f) => (f.physicalAlignedNa ? medianOf(f.physicalAlignedNa) : 0)),
          params.subGapMinV,
          params.subGapMaxV
        )
      : [
          Number(Math.min(params.subGapMinV, params.subGapMaxV).toFixed(2)),
          Number(Math.max(params.subGapMinV, params.subGapMaxV).toFixed(2)),
        ];

  // Stack-averaged topography plane (when raw IBW ZSensor/Height is present)
  let meanTopoPlane: Float32Array | null = null;
  if (hasTopography) {
    meanTopoPlane = new Float32Array(size * size);
    let topoFrames = 0;
    for (const f of frames) {
      if (!f.topoAlignedNm) continue;
      for (let i = 0; i < meanTopoPlane.length; i++) meanTopoPlane[i] += f.topoAlignedNm[i];
      topoFrames++;
    }
    if (topoFrames > 0) {
      for (let i = 0; i < meanTopoPlane.length; i++) meanTopoPlane[i] /= topoFrames;
    }
  }

  const sampleTopoDeltaNm = (cx: number, cy: number): number | undefined => {
    if (!meanTopoPlane) return undefined;
    const r1Px = params.r1CoreNm / nmPerPx;
    const r2Px = params.r2InnerNm / nmPerPx;
    const r3Px = params.r3OuterNm / nmPerPx;
    const ir3 = Math.ceil(r3Px);
    let coreSum = 0;
    let coreN = 0;
    let bgSum = 0;
    let bgN = 0;
    for (let dy = -ir3; dy <= ir3; dy++) {
      for (let dx = -ir3; dx <= ir3; dx++) {
        const px = Math.round(cx) + dx;
        const py = Math.round(cy) + dy;
        if (px < 0 || px >= size || py < 0 || py >= size) continue;
        const r = Math.hypot(px - cx, py - cy);
        if (r <= r1Px) {
          coreSum += meanTopoPlane[py * size + px];
          coreN++;
        } else if (r >= r2Px && r <= r3Px) {
          bgSum += meanTopoPlane[py * size + px];
          bgN++;
        }
      }
    }
    if (coreN === 0 || bgN === 0) return 0;
    return Number((coreSum / coreN - bgSum / bgN).toFixed(3));
  };

  // MODULE 3 & 4A: Concentric Annulus I-V, CNR Flagging, SavGol dI/dV LDOS, In-Gap Windows & Morphology
  const defects: DefectTrack[] = allSeeds.map((seed, idx) => {
    const { track, rawSpectrum, overlappingNeighborIds } = extractAnnulusIVAndCNR(
      frames,
      seed.xPx,
      seed.yPx,
      centersList,
      seed.id,
      fovNm,
      params
    );

    const voltages = rawSpectrum.map((s) => s.biasV);
    const iDiffs = rawSpectrum.map((s) => s.iDiff);
    const validMask = rawSpectrum.map((s) => !s.localSaturated);
    const { smoothed, derivative } = computeSavGolDerivative(
      voltages,
      iDiffs,
      params.savgolWindow,
      validMask
    );

    const epsDenom = currentUnit === 'nA' ? 0.5 : 0.15;
    const spectrum: SpectrumPoint[] = rawSpectrum.map((pt, i) => {
      const denom =
        Math.abs(pt.biasV) > 0.08 ? Math.abs(smoothed[i] / pt.biasV) + epsDenom : epsDenom * 2.2;
      const normConductance = Number((derivative[i] / denom).toFixed(4));
      return {
        ...pt,
        iDiffSmooth: smoothed[i],
        dIdV: derivative[i],
        normConductance,
      };
    });

    const reliableCount = spectrum.filter((s) => s.reliable).length;
    const maxCnr = spectrum.reduce((m, s) => Math.max(m, s.cnr), 0);
    const meanCnr =
      spectrum.reduce((sum, s) => sum + s.cnr, 0) / Math.max(1, spectrum.length);

    // Detect contrast sign inversion between positive bias (>0.4V) and negative in-gap bias (-0.9V..-0.2V)
    const posPts = spectrum.filter((s) => s.biasV >= 0.5 && s.reliable);
    const negInGapPts = spectrum.filter((s) => s.biasV <= -0.2 && s.biasV >= -0.9 && s.reliable);
    const posMean =
      posPts.length > 0 ? posPts.reduce((a, b) => a + b.iDiff, 0) / posPts.length : 0;
    const negMean =
      negInGapPts.length > 0
        ? negInGapPts.reduce((a, b) => a + b.iDiff, 0) / negInGapPts.length
        : 0;
    const invProductCutoff = currentUnit === 'nA' ? -0.15 : -0.0018;
    const contrastInversion = posMean * negMean < invProductCutoff;

    const topoDeltaNm = sampleTopoDeltaNm(seed.xPx, seed.yPx);
    const topoSignature: DefectTrack['topoSignature'] =
      topoDeltaNm === undefined
        ? 'unavailable'
        : topoDeltaNm > 0.08
          ? 'protrusion'
          : topoDeltaNm < -0.08
            ? 'depression'
            : 'flat';

    const inGapWindows = detectInGapWindows(
      spectrum,
      currentUnit,
      activeSubGapWindow[0],
      activeSubGapWindow[1]
    );
    const morphology = computeDefectMorphology(
      activeMaster,
      size,
      seed,
      spectrum,
      inGapWindows,
      fovNm,
      currentUnit,
      topoSignature
    );

    return {
      id: seed.id,
      label: seed.label,
      isManualProbe: seed.isManualProbe,
      masterXNm: seed.xNm,
      masterYNm: seed.yNm,
      masterXPx: seed.xPx,
      masterYPx: seed.yPx,
      estimatedRadiusNm: seed.radiusNm,
      masterScore: seed.score,
      color: DEFECT_PALETTE[idx % DEFECT_PALETTE.length],
      overlappingNeighborIds,
      track,
      spectrum,
      reliableCount,
      unreliableRanges: computeUnreliableRanges(spectrum),
      inGapPeaks: detectInGapPeaks(spectrum, currentUnit),
      inGapWindows,
      morphology,
      maxCnr: Number(maxCnr.toFixed(2)),
      meanCnr: Number(meanCnr.toFixed(2)),
      contrastInversion,
      topoDeltaNm,
      topoSignature,
      clusterId: 0,
      clusterLabel: 'Unassigned',
      pcaCoords: [0, 0],
    };
  });

  // Sample 4 pristine MoS2 terrace reference regions proportionally scaled to fovNm (works for 85 nm & 10 nm!)
  const candidateTerraceFractions: Array<[number, number]> = [
    [0.14, 0.14],
    [0.86, 0.14],
    [0.86, 0.86],
    [0.14, 0.86],
    [0.50, 0.14],
    [0.50, 0.86],
    [0.14, 0.50],
  ];
  const candidateTerraceCoords: Array<[number, number]> = candidateTerraceFractions.map(([fx, fy]) => [
    Number((fx * fovNm).toFixed(2)),
    Number((fy * fovNm).toFixed(2)),
  ]);
  const terraceCoords: Array<[number, number]> = [];
  for (const [tx, ty] of candidateTerraceCoords) {
    if (terraceCoords.length >= 4) break;
    const farFromAll = defects.every(
      (d) => Math.hypot(d.masterXNm - tx, d.masterYNm - ty) > params.r2InnerNm + fovNm * 0.05
    );
    if (farFromAll) terraceCoords.push([tx, ty]);
  }
  while (terraceCoords.length < 3) {
    terraceCoords.push(candidateTerraceCoords[terraceCoords.length]);
  }

  const terraceSamples: TerraceSample[] = terraceCoords.map(([tx, ty], i) => {
    const { rawSpectrum } = extractAnnulusIVAndCNR(
      frames,
      tx / nmPerPx,
      ty / nmPerPx,
      centersList,
      `T${i + 1}`,
      fovNm,
      params
    );
    return {
      id: `T${i + 1}`,
      label: `Pristine Terrace T${i + 1}`,
      xNm: tx,
      yNm: ty,
      clusterId: 0,
      clusterLabel: 'Pristine MoS2 Terrace',
      pcaCoords: [0, 0],
      spectrum: rawSpectrum.map((s) => s.iDiff),
    };
  });

  // MODULE 4B: Unsupervised Defect Taxonomy via Joint (Topography + Morphology + I-V + dI/dV) PCA + K-Means++
  // Each feature column is z-score normalized and each modality group is balanced by sqrt(weight / dim)
  // so high-bias currents or vector length cannot drown out subtle mid-gap states, morphology, or topography.
  const nBias = frames.length;
  const rawGroups: Array<{
    iDiff: number[];
    dIdV: number[];
    morph: number[];
    topo: number[];
  }> = [
    ...defects.map((d) => ({
      iDiff: d.spectrum.map((s) => (s.localSaturated ? 0 : s.iDiffSmooth * (s.reliable ? 1.0 : 0.35))),
      dIdV: d.spectrum.map((s) => (s.localSaturated ? 0 : s.dIdV * (s.reliable ? 1.0 : 0.35))),
      morph: [
        d.morphology.fwhmNm,
        d.morphology.aspectRatio,
        d.morphology.eccentricity,
        Math.log10(Math.max(0.01, d.morphology.rectificationRatio)),
      ],
      topo: hasTopography ? [d.topoDeltaNm ?? 0] : [],
    })),
    ...terraceSamples.map((t) => {
      const voltages = frames.map((f) => f.biasV);
      const { smoothed, derivative } = computeSavGolDerivative(
        voltages,
        t.spectrum,
        params.savgolWindow
      );
      return {
        iDiff: smoothed,
        dIdV: derivative,
        morph: [0, 1.0, 0.0, 0.0],
        topo: hasTopography ? [0] : [],
      };
    }),
  ];

  const zScoreGroup = (rows: number[][], groupWeight: number): number[][] => {
    const dim = rows[0]?.length ?? 0;
    if (dim === 0) return rows.map(() => []);
    const scale = Math.sqrt(groupWeight / dim);
    const out = rows.map(() => new Array<number>(dim).fill(0));
    for (let j = 0; j < dim; j++) {
      let mean = 0;
      for (let i = 0; i < rows.length; i++) mean += rows[i][j];
      mean /= Math.max(1, rows.length);
      let sq = 0;
      for (let i = 0; i < rows.length; i++) {
        const diff = rows[i][j] - mean;
        sq += diff * diff;
      }
      const std = Math.sqrt(sq / Math.max(1, rows.length));
      for (let i = 0; i < rows.length; i++) {
        out[i][j] = std > 1e-6 ? ((rows[i][j] - mean) / std) * scale : 0;
      }
    }
    return out;
  };

  const zIDiff = zScoreGroup(rawGroups.map((g) => g.iDiff), nBias > 0 ? 1.0 : 0);
  const zDidV = zScoreGroup(rawGroups.map((g) => g.dIdV), nBias > 0 ? 0.7 : 0);
  const zMorph = zScoreGroup(rawGroups.map((g) => g.morph), 0.6);
  const zTopo = zScoreGroup(rawGroups.map((g) => g.topo), hasTopography ? 0.5 : 0);

  const featureMatrix: number[][] = rawGroups.map((_, i) => [
    ...zIDiff[i],
    ...zDidV[i],
    ...zMorph[i],
    ...zTopo[i],
  ]);

  // For single-defect high-mag scans (Datasets 3 & 4), cap K=2 (Defect vs. Pristine Terrace)
  const totalEntities = defects.length + terraceSamples.length;
  const effectiveK =
    defects.length <= 1
      ? Math.min(params.clusterK, 2)
      : Math.max(2, Math.min(params.clusterK, Math.max(2, totalEntities)));

  const { assignments, coords2D, varianceExplained, silhouetteScore } = clusterSpectralEntities(
    featureMatrix,
    effectiveK
  );

  // Assign cluster coordinates & physical species labels based on joint topography + electronic signatures
  const clusterColors = ['#1D4E89', '#0F766E', '#C4452B', '#B4690E', '#6D3B8E'];
  const clusterGroups = new Map<
    number,
    {
      defectIds: string[];
      activeDefectCount: number;
      terraceCount: number;
      peakBiases: number[];
      invPeak: number;
      negDeepEnergy: number;
      topoSumNm: number;
      topoCount: number;
    }
  >();

  for (let i = 0; i < defects.length; i++) {
    const cid = assignments[i];
    defects[i].clusterId = cid;
    defects[i].pcaCoords = coords2D[i];
    const g = clusterGroups.get(cid) ?? {
      defectIds: [],
      activeDefectCount: 0,
      terraceCount: 0,
      peakBiases: [],
      invPeak: 0,
      negDeepEnergy: 0,
      topoSumNm: 0,
      topoCount: 0,
    };
    g.defectIds.push(defects[i].id);
    if (defects[i].reliableCount > 0) g.activeDefectCount++;
    if (defects[i].inGapPeaks.length > 0) g.peakBiases.push(defects[i].inGapPeaks[0].biasV);
    const midGapPts = defects[i].spectrum.filter((s) => s.biasV <= -0.2 && s.biasV >= -0.85);
    const maxMidGapPos = midGapPts.reduce((m, s) => Math.max(m, s.iDiff), 0);
    g.invPeak += maxMidGapPos;
    const deepNegPts = defects[i].spectrum.filter((s) => s.biasV <= -1.85);
    const maxDeepNeg = deepNegPts.reduce((m, s) => Math.max(m, Math.abs(s.iDiff)), 0);
    g.negDeepEnergy += maxDeepNeg;
    if (defects[i].topoDeltaNm !== undefined) {
      g.topoSumNm += defects[i].topoDeltaNm!;
      g.topoCount++;
    }
    clusterGroups.set(cid, g);
  }

  for (let i = 0; i < terraceSamples.length; i++) {
    const idx = defects.length + i;
    const cid = assignments[idx];
    terraceSamples[i].clusterId = cid;
    terraceSamples[i].pcaCoords = coords2D[idx];
    const g = clusterGroups.get(cid) ?? {
      defectIds: [],
      activeDefectCount: 0,
      terraceCount: 0,
      peakBiases: [],
      invPeak: 0,
      negDeepEnergy: 0,
      topoSumNm: 0,
      topoCount: 0,
    };
    g.terraceCount++;
    clusterGroups.set(cid, g);
  }

  const unitSuffix = currentUnit === 'nA' ? ' nA' : '';
  const invThresh = currentUnit === 'nA' ? 0.5 : 0.06;
  const clusters: ClusterSummary[] = [];
  let defectSpeciesCounter = 1;

  for (const [cid, g] of Array.from(clusterGroups.entries()).sort((a, b) => a[0] - b[0])) {
    let label: string;
    let description: string;
    const nDef = Math.max(1, g.defectIds.length);
    const avgInv = g.invPeak / nDef;
    const avgDeep = g.negDeepEnergy / nDef;
    const avgTopo = g.topoCount > 0 ? g.topoSumNm / g.topoCount : null;
    const topoNote =
      avgTopo === null
        ? ''
        : avgTopo > 0.08
          ? ` Topographic protrusion (+${(avgTopo * 1000).toFixed(0)} pm).`
          : avgTopo < -0.08
            ? ` Topographic depression (${(avgTopo * 1000).toFixed(0)} pm).`
            : ` Topographically flat (${(avgTopo * 1000).toFixed(0)} pm).`;

    if (g.activeDefectCount === 0) {
      label = 'Pristine MoS2 Terrace';
      description = 'Flat background I-V baseline with near-zero differential contrast across bias.';
    } else if (avgDeep > avgInv * 1.45) {
      label = `Deep Valence-Edge Defect (Type ${defectSpeciesCounter++})`;
      description = `Strong re-emergence near -1.9 V to -2.0 V (|ΔI| ≈ ${avgDeep.toFixed(2)}${unitSuffix}) with weaker mid-gap inversion (+${avgInv.toFixed(2)}${unitSuffix}).${topoNote}`;
    } else if (avgInv > invThresh) {
      label = `Mid-Gap Inversion-Dominant Defect (Type ${defectSpeciesCounter++})`;
      description = `Pronounced bright in-gap resonance near -0.4 V (+${avgInv.toFixed(2)}${unitSuffix}) with positive-bias suppression.${topoNote}`;
    } else {
      label = `Defect Species (Type ${defectSpeciesCounter++})`;
      description = `Distinct local electronic state separated in PCA spectral space.${topoNote}`;
    }

    const avgPeak =
      g.peakBiases.length > 0
        ? g.peakBiases.reduce((a, b) => a + b, 0) / g.peakBiases.length
        : 0;

    for (const d of defects) {
      if (d.clusterId === cid) d.clusterLabel = label;
    }
    for (const t of terraceSamples) {
      if (t.clusterId === cid) t.clusterLabel = label;
    }

    clusters.push({
      clusterId: cid,
      label,
      color: g.activeDefectCount === 0 ? '#64748b' : clusterColors[cid % clusterColors.length],
      memberCount: g.defectIds.length + g.terraceCount,
      centroidPeakBiasV: Number(avgPeak.toFixed(2)),
      description,
    });
  }

  const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const totalRawFrames = pairs.reduce((acc, p) => acc + (p.scan2 ? 2 : 1), 0);

  return {
    size,
    fovNm,
    frameCount: totalRawFrames,
    biasCount: pairs.length,
    currentUnit,
    hasTopography,
    saturatedFrameCount,
    meanRepeatNoise: Number(meanRepeatNoise.toFixed(4)),
    sweepOrder,
    activeSubGapWindow,
    frames,
    masterMaps,
    defects,
    terraceSamples,
    clusters,
    pcaVarianceExplained: varianceExplained,
    clusterSilhouette: silhouetteScore,
    computeTimeMs: Math.max(1, Math.round(t1 - t0)),
  };
}
