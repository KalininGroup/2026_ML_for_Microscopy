import { phaseCrossCorrelation2D } from './dsp';
import type { DefectTrack, PipelineOutput } from './types';

export interface HysteresisPoint {
  biasV: number;
  iDiffA: number;
  iDiffB: number;
  deltaHyst: number; // iDiffA - iDiffB
  reliableA: boolean;
  reliableB: boolean;
  saturated: boolean;
}

export interface HysteresisDefectPair {
  id: string;
  defectA: DefectTrack;
  defectB: DefectTrack;
  matchDistanceNm: number;
  points: HysteresisPoint[];
  rmsHysteresis: number;
  maxAbsHysteresis: number;
  maxHysteresisBiasV: number;
  pearsonR: number | null;
  overlapCount: number;
}

export interface SweepHysteresisResult {
  compatible: boolean;
  incompatibilityReason?: string;
  shiftDxNm: number;
  shiftDyNm: number;
  alignmentQuality: number;
  pairs: HysteresisDefectPair[];
  unitMismatch: boolean;
}

function buildHysteresisPair(
  a: DefectTrack,
  b: DefectTrack,
  dist: number
): HysteresisDefectPair {
  const mapB = new Map<string, DefectTrack['spectrum'][number]>();
  for (const pt of b.spectrum) {
    mapB.set(pt.biasV.toFixed(2), pt);
  }

  const points: HysteresisPoint[] = [];
  const sortedA = [...a.spectrum].sort((u, v) => u.biasV - v.biasV);
  for (const ptA of sortedA) {
    const ptB = mapB.get(ptA.biasV.toFixed(2));
    if (!ptB) continue;
    points.push({
      biasV: ptA.biasV,
      iDiffA: ptA.iDiff,
      iDiffB: ptB.iDiff,
      deltaHyst: Number((ptA.iDiff - ptB.iDiff).toFixed(4)),
      reliableA: ptA.reliable,
      reliableB: ptB.reliable,
      saturated: Boolean(ptA.localSaturated || ptB.localSaturated),
    });
  }

  const evalPts = points.filter((p) => !p.saturated && (p.reliableA || p.reliableB));
  const metricPts = evalPts.length >= 2 ? evalPts : points.filter((p) => !p.saturated);

  let sqSum = 0;
  let maxAbs = 0;
  let maxBias = 0;
  for (const p of metricPts) {
    const ad = Math.abs(p.deltaHyst);
    sqSum += ad * ad;
    if (ad > maxAbs) {
      maxAbs = ad;
      maxBias = p.biasV;
    }
  }
  const rmsHysteresis = metricPts.length > 0 ? Math.sqrt(sqSum / metricPts.length) : 0;

  let pearsonR: number | null = null;
  if (metricPts.length >= 3) {
    const n = metricPts.length;
    const meanA = metricPts.reduce((s, p) => s + p.iDiffA, 0) / n;
    const meanB = metricPts.reduce((s, p) => s + p.iDiffB, 0) / n;
    let num = 0;
    let denA = 0;
    let denB = 0;
    for (const p of metricPts) {
      const da = p.iDiffA - meanA;
      const db = p.iDiffB - meanB;
      num += da * db;
      denA += da * da;
      denB += db * db;
    }
    if (denA > 1e-12 && denB > 1e-12) {
      pearsonR = Number((num / Math.sqrt(denA * denB)).toFixed(3));
    }
  }

  return {
    id: `${a.id}_${b.id}`,
    defectA: a,
    defectB: b,
    matchDistanceNm: Number(dist.toFixed(2)),
    points,
    rmsHysteresis: Number(rmsHysteresis.toFixed(4)),
    maxAbsHysteresis: Number(maxAbs.toFixed(4)),
    maxHysteresisBiasV: Number(maxBias.toFixed(2)),
    pearsonR,
    overlapCount: points.length,
  };
}

/**
 * Align the global master map of sweep B onto sweep A, match corresponding defects
 * greedily (1-to-1) after drift compensation, and compute bias-aligned hysteresis
 * ΔI_hyst(V) = I_diff,A(V) − I_diff,B(V).
 */
export function compareSweepHysteresis(
  sweepA: PipelineOutput,
  sweepB: PipelineOutput
): SweepHysteresisResult {
  const fovRatio = Math.max(sweepA.fovNm, sweepB.fovNm) / Math.max(0.1, Math.min(sweepA.fovNm, sweepB.fovNm));
  if (fovRatio > 1.25) {
    return {
      compatible: false,
      incompatibilityReason: `Field of view mismatch (${sweepA.fovNm.toFixed(1)} nm vs. ${sweepB.fovNm.toFixed(1)} nm). Compare matching FOV pairs (e.g. Dataset 1 ↔ 2 or Dataset 3 ↔ 4).`,
      shiftDxNm: 0,
      shiftDyNm: 0,
      alignmentQuality: 0,
      pairs: [],
      unitMismatch: sweepA.currentUnit !== sweepB.currentUnit,
    };
  }
  if (sweepA.size !== sweepB.size) {
    return {
      compatible: false,
      incompatibilityReason: `Grid resolution mismatch (${sweepA.size}×${sweepA.size} vs. ${sweepB.size}×${sweepB.size}).`,
      shiftDxNm: 0,
      shiftDyNm: 0,
      alignmentQuality: 0,
      pairs: [],
      unitMismatch: sweepA.currentUnit !== sweepB.currentUnit,
    };
  }

  const size = sweepA.size;
  const nmPerPx = sweepA.fovNm / size;
  const maxShiftPx = Math.max(8, Math.round(size * 0.45));
  const corr = phaseCrossCorrelation2D(
    sweepA.masterMaps.std,
    sweepB.masterMaps.std,
    size,
    maxShiftPx
  );

  // corr.dx, corr.dy is the shift of B relative to A; subtracting it maps B's coordinates onto A's frame
  const useShift = corr.quality >= 0.15;
  const shiftDxNm = useShift ? corr.dx * nmPerPx : 0;
  const shiftDyNm = useShift ? corr.dy * nmPerPx : 0;

  // Build candidate 1-to-1 defect matches sorted by distance
  const maxMatchDistNm = Math.max(sweepA.fovNm * 0.35, 4.0);
  const candidates: Array<{ a: DefectTrack; b: DefectTrack; dist: number }> = [];
  for (const a of sweepA.defects) {
    for (const b of sweepB.defects) {
      const bxAligned = b.masterXNm - shiftDxNm;
      const byAligned = b.masterYNm - shiftDyNm;
      const dist = Math.hypot(a.masterXNm - bxAligned, a.masterYNm - byAligned);
      if (dist <= maxMatchDistNm) {
        candidates.push({ a, b, dist });
      }
    }
  }
  candidates.sort((u, v) => u.dist - v.dist);

  const usedA = new Set<string>();
  const usedB = new Set<string>();
  const pairs: HysteresisDefectPair[] = [];

  for (const cand of candidates) {
    if (usedA.has(cand.a.id) || usedB.has(cand.b.id)) continue;
    usedA.add(cand.a.id);
    usedB.add(cand.b.id);
    pairs.push(buildHysteresisPair(cand.a, cand.b, cand.dist));
  }

  // Fallback when both single-defect high-mag scans drifted further than maxMatchDistNm
  if (pairs.length === 0 && sweepA.defects.length === 1 && sweepB.defects.length === 1) {
    const a = sweepA.defects[0];
    const b = sweepB.defects[0];
    const dist = Math.hypot(a.masterXNm - (b.masterXNm - shiftDxNm), a.masterYNm - (b.masterYNm - shiftDyNm));
    pairs.push(buildHysteresisPair(a, b, dist));
  }

  return {
    compatible: true,
    shiftDxNm: Number(shiftDxNm.toFixed(2)),
    shiftDyNm: Number(shiftDyNm.toFixed(2)),
    alignmentQuality: Number(corr.quality.toFixed(3)),
    pairs,
    unitMismatch: sweepA.currentUnit !== sweepB.currentUnit,
  };
}
