import type { AlignedBiasFrame, DefectTrack } from './types';

export interface RadialProfileOptions {
  /** Other defects whose cores should be excluded from radial averaging */
  otherDefects?: Array<Pick<DefectTrack, 'id' | 'masterXPx' | 'masterYPx'>>;
  /** Exclusion radius (nm) around each neighboring defect (defaults to 0 = disabled) */
  excludeRadiusNm?: number;
  /** Subtract the per-bias outer background annulus mean so halo changes stand out as ΔI(r, V) */
  subtractBg?: boolean;
  /** Inner radius (nm) of the per-bias background annulus used when subtractBg is true */
  bgInnerNm?: number;
  /** Outer radius (nm) of the per-bias background annulus used when subtractBg is true */
  bgOuterNm?: number;
}

export interface RadialProfileMap {
  /** Bias voltages sorted ascending (V) */
  biasesV: number[];
  /** Original index in the input `frames` array for each sorted column */
  frameIndices: number[];
  /** Bin-center radii in nm, length = numRadialBins */
  radiiNm: number[];
  /**
   * Row-major matrix of shape [biasesV.length * numRadialBins]:
   * index = biasIdx * numRadialBins + radialIdx.
   * Bins with zero valid in-bounds samples are stored as NaN.
   */
  matrix: Float32Array;
  minVal: number;
  maxVal: number;
  unit: 'nA' | 'norm';
}

/**
 * Computes an azimuthally averaged 2D radial profile heatmap I(r, V) (or background-subtracted
 * ΔI(r, V)) around a selected defect across all bias frames sorted ascending by biasV.
 * Respects exact shifted overlap bounds from `frame.drift.cumDxNm / cumDyNm` and optionally
 * excludes neighboring defect cores.
 */
export function computeRadialProfileMap(
  frames: AlignedBiasFrame[],
  defect: Pick<DefectTrack, 'id' | 'masterXPx' | 'masterYPx'>,
  fovNm: number,
  maxRadiusNm: number,
  numRadialBins = 32,
  options?: RadialProfileOptions
): RadialProfileMap {
  const bins = Math.max(1, Math.floor(numRadialBins));
  const safeMaxR = Math.max(maxRadiusNm, 1e-3);
  const binWidthNm = safeMaxR / bins;

  const radiiNm = new Array<number>(bins);
  for (let b = 0; b < bins; b++) {
    radiiNm[b] = (b + 0.5) * binWidthNm;
  }

  if (frames.length === 0) {
    return {
      biasesV: [],
      frameIndices: [],
      radiiNm,
      matrix: new Float32Array(0),
      minVal: 0,
      maxVal: 1,
      unit: 'norm',
    };
  }

  const order = frames
    .map((f, idx) => ({ f, idx }))
    .sort((a, b) => a.f.biasV - b.f.biasV);

  const unit: 'nA' | 'norm' = frames.some((f) => Boolean(f.physicalAlignedNa)) ? 'nA' : 'norm';
  const biasesV = order.map((o) => o.f.biasV);
  const frameIndices = order.map((o) => o.idx);
  const matrix = new Float32Array(order.length * bins);
  matrix.fill(Number.NaN);

  const neighbors = (options?.otherDefects ?? []).filter((d) => d.id !== defect.id);
  const excludeRNm = Math.max(0, options?.excludeRadiusNm ?? 0);
  const subtractBg = Boolean(options?.subtractBg);
  const bgInnerNm = options?.bgInnerNm ?? safeMaxR * 0.6;
  const bgOuterNm = options?.bgOuterNm ?? safeMaxR * 0.9;

  const sums = new Float64Array(bins);
  const counts = new Uint32Array(bins);

  let minVal = Infinity;
  let maxVal = -Infinity;

  for (let vi = 0; vi < order.length; vi++) {
    const frame = order[vi].f;
    const size = frame.size;
    if (size <= 0) continue;

    const plane = frame.physicalAlignedNa ?? frame.aligned;
    const nmPerPx = fovNm / size;
    const excludeRPx2 = excludeRNm > 0 ? (excludeRNm / nmPerPx) ** 2 : 0;

    // Exact in-bounds pixel window after cumulative drift shift (-dxPx, -dyPx)
    const shiftX = -frame.drift.cumDxNm / nmPerPx;
    const shiftY = -frame.drift.cumDyNm / nmPerPx;
    const minValidX = Math.max(0, Math.ceil(shiftX));
    const maxValidX = Math.min(size - 1, Math.floor(size - 1 + shiftX));
    const minValidY = Math.max(0, Math.ceil(shiftY));
    const maxValidY = Math.min(size - 1, Math.floor(size - 1 + shiftY));

    const cx = defect.masterXPx;
    const cy = defect.masterYPx;
    const maxRPx = Math.ceil(Math.max(safeMaxR, subtractBg ? bgOuterNm : 0) / nmPerPx);

    const xStart = Math.max(minValidX, Math.floor(cx - maxRPx));
    const xEnd = Math.min(maxValidX, Math.ceil(cx + maxRPx));
    const yStart = Math.max(minValidY, Math.floor(cy - maxRPx));
    const yEnd = Math.min(maxValidY, Math.ceil(cy + maxRPx));

    sums.fill(0);
    counts.fill(0);
    let bgSum = 0;
    let bgCount = 0;

    for (let py = yStart; py <= yEnd; py++) {
      const dy = py - cy;
      const dy2 = dy * dy;
      const rowOffset = py * size;
      for (let px = xStart; px <= xEnd; px++) {
        const dx = px - cx;
        const rPx = Math.sqrt(dx * dx + dy2);
        const rNm = rPx * nmPerPx;

        const inProfile = rNm <= safeMaxR;
        const inBg = subtractBg && rNm >= bgInnerNm && rNm <= bgOuterNm;
        if (!inProfile && !inBg) continue;

        if (excludeRPx2 > 0 && neighbors.length > 0) {
          let insideOther = false;
          for (let n = 0; n < neighbors.length; n++) {
            const ndx = px - neighbors[n].masterXPx;
            const ndy = py - neighbors[n].masterYPx;
            if (ndx * ndx + ndy * ndy < excludeRPx2) {
              insideOther = true;
              break;
            }
          }
          if (insideOther) continue;
        }

        const val = plane[rowOffset + px];
        if (!Number.isFinite(val)) continue;

        if (inProfile) {
          const b = Math.min(bins - 1, Math.floor(rNm / binWidthNm));
          sums[b] += val;
          counts[b] += 1;
        }
        if (inBg) {
          bgSum += val;
          bgCount += 1;
        }
      }
    }

    let bgOffset = 0;
    if (subtractBg) {
      if (bgCount > 0) {
        bgOffset = bgSum / bgCount;
      } else {
        // Fallback to outermost non-empty radial bin if bg annulus clipped completely
        for (let b = bins - 1; b >= 0; b--) {
          if (counts[b] > 0) {
            bgOffset = sums[b] / counts[b];
            break;
          }
        }
      }
    }

    const rowOut = vi * bins;
    for (let b = 0; b < bins; b++) {
      if (counts[b] === 0) continue;
      const v = sums[b] / counts[b] - bgOffset;
      matrix[rowOut + b] = v;
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
    }
  }

  if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) {
    minVal = 0;
    maxVal = 1;
  } else if (Math.abs(maxVal - minVal) < 1e-9) {
    minVal -= 0.5;
    maxVal += 0.5;
  }

  return {
    biasesV,
    frameIndices,
    radiiNm,
    matrix,
    minVal,
    maxVal,
    unit,
  };
}
