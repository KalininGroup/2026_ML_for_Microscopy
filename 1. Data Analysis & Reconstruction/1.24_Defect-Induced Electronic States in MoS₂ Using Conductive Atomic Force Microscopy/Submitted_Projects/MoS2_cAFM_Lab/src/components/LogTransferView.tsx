import React, { useMemo, useState } from 'react';
import { BUNDLED_DATASETS } from '../data/manifest';
import { runCompletePipeline } from '../pipeline/dsp';
import {
  getParamsForFov,
  type BiasPairInput,
  type BundledDatasetId,
  type DefectTrack,
  type PipelineOutput,
  type PipelineParams,
} from '../pipeline/types';

export interface DatasetBenchmarkSnapshot {
  key: string;
  label: string;
  fovNm: number;
  sweepOrder: PipelineOutput['sweepOrder'];
  defectCount: number;
  maxDriftNm: number;
  maxCnr: number;
  inGapSummary: string;
  jointClass: string;
  computeTimeMs: number;
}

interface LogTransferViewProps {
  output: PipelineOutput;
  params: PipelineParams;
  selectedDefectId: string | null;
  onSelectDefect: (id: string) => void;
  biasIndex: number;
  onChangeBiasIndex: (idx: number) => void;
  activeSource: 'ibw' | 'png';
  activeBundledId: BundledDatasetId;
  onSelectBundledDataset: (id: BundledDatasetId) => void;
  isLoadingPng: boolean;
  benchmarks: Record<string, DatasetBenchmarkSnapshot>;
  onOpenIbwStudio: () => void;
}

type LogPlotMode = 'idiff' | 'raw_pair' | 'didv';
type SpmModalityId = 'stm_sts' | 'kpfm_efm' | 'cafm_high_drift';

interface TransferTestResult {
  modalityId: SpmModalityId;
  title: string;
  fovNm: number;
  biasRangeLabel: string;
  gtXNm: number;
  gtYNm: number;
  gtWindow: [number, number];
  detectedCount: number;
  centroidErrorNm: number | null;
  peakDriftRecoveredNm: number;
  peakDriftInjectedNm: number;
  recoveredWindows: string;
  recoveredJointClass: string;
  maxCnr: number;
  passed: boolean;
  computeMs: number;
}

function fmtV(v: number): string {
  return `${v > 0 ? '+' : ''}${v.toFixed(2)} V`;
}

function fmtPolarity(p: 'dark_suppressed' | 'bright_enhanced' | 'neutral'): string {
  if (p === 'dark_suppressed') return 'Dark (suppressed)';
  if (p === 'bright_enhanced') return 'Bright (enhanced)';
  return 'Neutral';
}

function supExp(exp: number): string {
  const map: Record<string, string> = {
    '-': '⁻',
    '0': '⁰',
    '1': '¹',
    '2': '²',
    '3': '³',
    '4': '⁴',
    '5': '⁵',
  };
  return String(exp)
    .split('')
    .map((c) => map[c] ?? c)
    .join('');
}

/**
 * Generate a controlled physical SPM bias-stack benchmark for cross-modality
 * transferability verification (STM/STS, KPFM/EFM, or high-drift reverse-sweep cAFM)
 * and execute the unmodified core 4-module pipeline directly against it.
 */
function runSpmTransferBenchmark(modalityId: SpmModalityId): TransferTestResult {
  const size = 96;
  const spec =
    modalityId === 'stm_sts'
      ? {
          title: 'STM / STS Local Tunneling Conductance',
          fovNm: 15.0,
          biases: Array.from({ length: 31 }, (_, i) => Number((-1.5 + i * 0.1).toFixed(2))),
          gtXNm: 6.8,
          gtYNm: 8.2,
          sigmaNm: 1.35,
          driftTotalNm: 1.6,
          gtWindow: [-0.6, -0.1] as [number, number],
          inGapCenter: -0.35,
          inGapWidth: 0.24,
        }
      : modalityId === 'kpfm_efm'
        ? {
            title: 'KPFM / EFM Surface Potential Trap',
            fovNm: 50.0,
            biases: Array.from({ length: 31 }, (_, i) => Number((3.0 - i * 0.2).toFixed(2))),
            gtXNm: 22.0,
            gtYNm: 28.0,
            sigmaNm: 4.2,
            driftTotalNm: 3.0,
            gtWindow: [-1.2, -0.4] as [number, number],
            inGapCenter: -0.8,
            inGapWidth: 0.42,
          }
        : {
            title: 'Reverse-Sweep High-Drift cAFM (10 nm)',
            fovNm: 10.0,
            biases: Array.from({ length: 31 }, (_, i) => Number((-2.0 + i * (4.0 / 30)).toFixed(2))),
            gtXNm: 5.2,
            gtYNm: 7.4,
            sigmaNm: 1.8,
            driftTotalNm: 2.8,
            gtWindow: [-0.8, -0.3] as [number, number],
            inGapCenter: -0.55,
            inGapWidth: 0.25,
          };

  const nmPerPx = spec.fovNm / size;
  const sigPx = spec.sigmaNm / nmPerPx;
  const pairs: BiasPairInput[] = [];

  // Deterministic LCG noise generator
  let seed = modalityId === 'stm_sts' ? 104729 : modalityId === 'kpfm_efm' ? 221933 : 334917;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 0xffffffff - 0.5;
  };

  spec.biases.forEach((biasV, idx) => {
    const frac = idx / Math.max(1, spec.biases.length - 1);
    const driftDxNm = spec.driftTotalNm * 0.65 * frac;
    const driftDyNm = -spec.driftTotalNm * 0.75 * frac;

    const makePlane = (intraDxNm: number, intraDyNm: number) => {
      const plane = new Float32Array(size * size);
      // Physical response: positive-bias suppression + mid-gap polarity-inverted resonance + deep valence edge
      const posSupp = biasV > 0.35 ? -0.34 * Math.min(1, (biasV - 0.2) / 1.2) : 0;
      const inGapRes =
        0.38 *
        Math.exp(
          -0.5 * Math.pow((biasV - spec.inGapCenter) / Math.max(0.12, spec.inGapWidth), 2)
        );
      const deepVal = biasV < -1.35 ? -0.22 * Math.min(1, (-biasV - 1.2) / 0.8) : 0;
      const amp = posSupp + inGapRes + deepVal;

      const cx = (spec.gtXNm + driftDxNm + intraDxNm) / nmPerPx;
      const cy = (spec.gtYNm + driftDyNm + intraDyNm) / nmPerPx;

      for (let y = 0; y < size; y++) {
        const lineJitter = rand() * 0.025;
        for (let x = 0; x < size; x++) {
          const d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
          const g = Math.exp(-d2 / (2 * sigPx * sigPx));
          const val = 0.52 + lineJitter + amp * g + rand() * 0.03;
          plane[y * size + x] = Math.max(0, Math.min(1, val));
        }
      }
      return plane;
    };

    const s1 = makePlane(0, 0);
    const s2 = makePlane(0.12 * (spec.fovNm / 20), -0.08 * (spec.fovNm / 20));
    pairs.push({
      biasV,
      scan1: {
        meta: {
          filename: `${modalityId}_${idx * 2}.png`,
          url: '',
          scanIndex: idx * 2,
          biasV,
          scanOrderInBias: 1,
        },
        size,
        data: s1,
      },
      scan2: {
        meta: {
          filename: `${modalityId}_${idx * 2 + 1}.png`,
          url: '',
          scanIndex: idx * 2 + 1,
          biasV,
          scanOrderInBias: 2,
        },
        size,
        data: s2,
      },
    });
  });

  const testParams = getParamsForFov(spec.fovNm);
  const res = runCompletePipeline(pairs, spec.fovNm, testParams);

  // Measure recovered drift amplitude & centroid consistency
  let maxDrift = 0;
  for (const f of res.frames) {
    maxDrift = Math.max(maxDrift, Math.hypot(f.drift.cumDxNm, f.drift.cumDyNm));
  }

  // Note: anchor frame may sit at an arbitrary bias index, so compare against anchor-shifted GT
  const anchorFrame = res.frames.reduce((best, f) =>
    Math.hypot(f.drift.cumDxNm, f.drift.cumDyNm) < Math.hypot(best.drift.cumDxNm, best.drift.cumDyNm)
      ? f
      : best
  );
  const anchorOrderIdx = spec.biases.findIndex((b) => Math.abs(b - anchorFrame.biasV) < 1e-3);
  const anchorFrac = Math.max(0, anchorOrderIdx) / Math.max(1, spec.biases.length - 1);
  const expectedX = spec.gtXNm + spec.driftTotalNm * 0.65 * anchorFrac;
  const expectedY = spec.gtYNm - spec.driftTotalNm * 0.75 * anchorFrac;

  let bestErr: number | null = null;
  let primaryDefect: DefectTrack | null = null;
  for (const d of res.defects) {
    const err = Math.hypot(d.masterXNm - expectedX, d.masterYNm - expectedY);
    if (bestErr === null || err < bestErr) {
      bestErr = err;
      primaryDefect = d;
    }
  }

  const recoveredWindows =
    primaryDefect && primaryDefect.inGapWindows.length > 0
      ? primaryDefect.inGapWindows
          .map((w) => `${fmtV(w.startV)} to ${fmtV(w.endV)}`)
          .join(', ')
      : 'None detected';

  const hasWindowOverlap =
    primaryDefect?.inGapWindows.some(
      (w) => w.endV >= spec.gtWindow[0] - 0.15 && w.startV <= spec.gtWindow[1] + 0.15
    ) ?? false;

  const passed =
    res.defects.length >= 1 &&
    bestErr !== null &&
    bestErr <= spec.fovNm * 0.12 &&
    hasWindowOverlap &&
    (primaryDefect?.maxCnr ?? 0) >= 2.0;

  return {
    modalityId,
    title: spec.title,
    fovNm: spec.fovNm,
    biasRangeLabel: `${fmtV(spec.biases[0])} → ${fmtV(spec.biases[spec.biases.length - 1])}`,
    gtXNm: spec.gtXNm,
    gtYNm: spec.gtYNm,
    gtWindow: spec.gtWindow,
    detectedCount: res.defects.length,
    centroidErrorNm: bestErr !== null ? Number(bestErr.toFixed(2)) : null,
    peakDriftRecoveredNm: Number(maxDrift.toFixed(2)),
    peakDriftInjectedNm: Number(spec.driftTotalNm.toFixed(2)),
    recoveredWindows,
    recoveredJointClass: primaryDefect?.morphology.jointClassification ?? 'Unclassified',
    maxCnr: primaryDefect?.maxCnr ?? 0,
    passed,
    computeMs: res.computeTimeMs,
  };
}

export function LogTransferView({
  output,
  params,
  selectedDefectId,
  onSelectDefect,
  biasIndex,
  onChangeBiasIndex,
  activeSource,
  activeBundledId,
  onSelectBundledDataset,
  isLoadingPng,
  benchmarks,
  onOpenIbwStudio,
}: LogTransferViewProps) {
  const [logMode, setLogMode] = useState<LogPlotMode>('idiff');
  const [selectedModality, setSelectedModality] = useState<SpmModalityId>('stm_sts');
  const [transferResults, setTransferResults] = useState<
    Partial<Record<SpmModalityId, TransferTestResult>>
  >(() => ({
    stm_sts: runSpmTransferBenchmark('stm_sts'),
  }));

  const activeFrame = output.frames[biasIndex] ?? output.frames[0];
  const activeDefect =
    output.defects.find((d) => d.id === selectedDefectId) ?? output.defects[0] ?? null;
  const unitLabel = output.currentUnit === 'nA' ? 'nA' : 'norm';

  // Semi-log SVG chart geometry & scaling
  const width = 760;
  const height = 290;
  const padL = 62;
  const padR = 20;
  const padT = 20;
  const padB = 38;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const sortedSpec = useMemo(() => {
    if (!activeDefect) return [];
    return [...activeDefect.spectrum].sort((a, b) => a.biasV - b.biasV);
  }, [activeDefect]);

  const minV = sortedSpec.length > 0 ? sortedSpec[0].biasV : -2.0;
  const maxV = sortedSpec.length > 0 ? sortedSpec[sortedSpec.length - 1].biasV : 2.0;
  const spanV = Math.max(maxV - minV, 0.2);

  // Noise floor in log space
  const noiseFloorVal = useMemo(() => {
    if (sortedSpec.length === 0) return 0.01;
    const sigmas = sortedSpec.map((p) => p.sigmaBg).sort((a, b) => a - b);
    const med = sigmas[Math.floor(sigmas.length / 2)] ?? 0.01;
    return Math.max(1e-4, med);
  }, [sortedSpec]);

  const { minExp, maxExp, floorEps } = useMemo(() => {
    const vals: number[] = [noiseFloorVal];
    for (const d of output.defects) {
      for (const p of d.spectrum) {
        if (logMode === 'idiff') vals.push(Math.abs(p.iDiff));
        else if (logMode === 'didv') vals.push(Math.abs(p.dIdV));
        else {
          vals.push(Math.abs(p.iDefect), Math.abs(p.iBg));
        }
      }
    }
    const positive = vals.filter((v) => v > 1e-4);
    const mx = Math.max(positive.length > 0 ? Math.max(...positive) : 1.0, noiseFloorVal);
    const mn = positive.length > 0 ? Math.min(...positive) : 1e-3;
    const topExp = Math.ceil(Math.log10(mx * 2.2));
    const botExp = Math.max(topExp - 4, Math.floor(Math.log10(Math.max(mn * 0.7, 1e-4))));
    const effBot = Math.min(botExp, topExp - 2);
    return {
      minExp: effBot,
      maxExp: topExp,
      floorEps: Math.pow(10, effBot),
    };
  }, [output.defects, logMode, noiseFloorVal]);

  const xScale = (v: number) => padL + ((v - minV) / spanV) * plotW;
  const yScaleLog = (rawAbs: number) => {
    const clamped = Math.max(floorEps, Math.abs(rawAbs));
    const lg = Math.log10(clamped);
    const frac = (lg - minExp) / Math.max(1, maxExp - minExp);
    return padT + plotH - Math.max(0, Math.min(1, frac)) * plotH;
  };

  const decadeTicks: number[] = [];
  for (let e = minExp; e <= maxExp; e++) decadeTicks.push(e);
  const xTicks = [minV, minV + spanV * 0.25, minV + spanV * 0.5, minV + spanV * 0.75, maxV];

  const handleSelectBiasV = (v: number) => {
    const idx = output.frames.findIndex((f) => Math.abs(f.biasV - v) < 1e-4);
    if (idx >= 0) onChangeBiasIndex(idx);
  };

  const handleRunTransferTest = (modId: SpmModalityId) => {
    setSelectedModality(modId);
    const result = runSpmTransferBenchmark(modId);
    setTransferResults((prev) => ({ ...prev, [modId]: result }));
  };

  const handleRunAllTransferTests = () => {
    const mods: SpmModalityId[] = ['stm_sts', 'kpfm_efm', 'cafm_high_drift'];
    const next: Partial<Record<SpmModalityId, TransferTestResult>> = {};
    for (const m of mods) next[m] = runSpmTransferBenchmark(m);
    setTransferResults(next);
  };

  const benchmarkList = Object.values(benchmarks);
  const activeTransferResult = transferResults[selectedModality];

  return (
    <div className="max-w-[1360px] mx-auto px-5 sm:px-8 pt-8 pb-8 space-y-10">
      {/* Page Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 pb-6 border-b border-[#E5E5E5]">
        <div>
          <p className="kicker">Sub-Gap &amp; Transfer Analysis</p>
          <h1 className="text-2xl sm:text-3xl font-medium tracking-[-0.01em] text-[#1A1A1A] mt-1">
            Semi-Log Spectroscopy, In-Gap Bounds &amp; SPM Transferability
          </h1>
          <p className="font-serif text-[15px] text-[#525252] mt-1.5 prose-measure">
            Log₁₀ magnitude spectroscopy for low-current sub-gap regimes, joint current-map
            morphology and dI/dV defect classification, and cross-dataset transfer verification.
          </p>
        </div>
        <div className="inline-flex items-center border border-[#C9C6BE] divide-x divide-[#C9C6BE]">
          {BUNDLED_DATASETS.map((ds) => {
            const isAct = activeSource === 'png' && activeBundledId === ds.id;
            return (
              <button
                key={ds.id}
                type="button"
                disabled={isLoadingPng}
                onClick={() => onSelectBundledDataset(ds.id)}
                className={`px-2.5 py-1 text-xs transition-colors whitespace-nowrap disabled:opacity-40 ${
                  isAct
                    ? 'bg-[#1E3A5F] text-white font-medium'
                    : 'text-[#525252] hover:text-[#1A1A1A]'
                }`}
              >
                {ds.shortLabel} ({ds.fovNm} nm)
              </button>
            );
          })}
        </div>
      </div>

      {/* PANEL 1: Interactive Semi-Log Plot + Active Defect Joint Morphology */}
      <div className="grid grid-cols-1 xl:grid-cols-[1.35fr_0.65fr] gap-12 items-start pb-10 border-b border-[#E5E5E5]">
        <figure className="m-0 space-y-4">
          <div className="flex flex-wrap items-baseline justify-between gap-3">
            <div>
              <h3 className="text-[13px] font-medium text-[#1A1A1A]">
                {logMode === 'idiff'
                  ? `Semi-Log Differential Current · log₁₀ |I_diff(V)| (${unitLabel})`
                  : logMode === 'didv'
                    ? `Semi-Log Differential Conductance · log₁₀ |dI/dV(V)| (${unitLabel}/V)`
                    : `Semi-Log Core vs. Background · log₁₀ |I_defect| vs |I_bg| (${unitLabel})`}
              </h3>
            </div>

            <div className="inline-flex items-center border border-[#C9C6BE] divide-x divide-[#C9C6BE]">
              {(
                [
                  { id: 'idiff', label: 'log₁₀ |I_diff|' },
                  { id: 'didv', label: 'log₁₀ |dI/dV|' },
                  { id: 'raw_pair', label: 'log₁₀ |I_def| / |I_bg|' },
                ] as Array<{ id: LogPlotMode; label: string }>
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setLogMode(tab.id)}
                  className={`px-2.5 py-1 text-xs transition-colors whitespace-nowrap ${
                    logMode === tab.id
                      ? 'bg-[#1E3A5F] text-white font-medium'
                      : 'text-[#525252] hover:text-[#1A1A1A]'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          {activeDefect && sortedSpec.length > 0 ? (
            <>
              {output.defects.length > 1 && (
                <div className="flex flex-wrap items-center gap-3 text-xs">
                  <span className="kicker text-[10px]">Inspect:</span>
                  {output.defects.map((d) => (
                    <button
                      key={d.id}
                      type="button"
                      onClick={() => onSelectDefect(d.id)}
                      className={`inline-flex items-center gap-1.5 pb-0.5 font-mono border-b transition-colors ${
                        d.id === activeDefect.id
                          ? 'text-[#1A1A1A] border-[#1A1A1A] font-medium'
                          : 'text-[#525252] border-transparent hover:text-[#1A1A1A]'
                      }`}
                    >
                      <span
                        className="w-2 h-2 inline-block shrink-0"
                        style={{ backgroundColor: d.color }}
                      />
                      {d.id}
                    </button>
                  ))}
                </div>
              )}

              <svg
                viewBox={`0 0 ${width} ${height}`}
                className="w-full h-auto bg-transparent select-none overflow-visible"
                data-testid="semilog-chart"
              >
                <defs>
                  <clipPath id="semilog-plot-clip">
                    <rect x={padL} y={padT} width={plotW} height={plotH} />
                  </clipPath>
                </defs>

                {/* Highlighted In-Gap State Bias Windows */}
                {activeDefect.inGapWindows.map((win, idx) => {
                  const x1 = xScale(Math.max(minV, win.startV - 0.05));
                  const x2 = xScale(Math.min(maxV, win.endV + 0.05));
                  return (
                    <g key={idx}>
                      <rect
                        x={x1}
                        y={padT}
                        width={Math.max(4, x2 - x1)}
                        height={plotH}
                        fill={win.polarityInverted ? '#DCE8F5' : '#DFF2EF'}
                        opacity={0.85}
                      />
                      <line
                        x1={xScale(win.peakV)}
                        y1={padT}
                        x2={xScale(win.peakV)}
                        y2={padT + plotH}
                        stroke={win.polarityInverted ? '#1D4E89' : '#0F766E'}
                        strokeWidth={1.0}
                        strokeDasharray="2.5 2.5"
                      />
                    </g>
                  );
                })}

                {/* Logarithmic decade horizontal gridlines */}
                {decadeTicks.map((exp) => {
                  const y = yScaleLog(Math.pow(10, exp));
                  return (
                    <g key={exp}>
                      <line
                        x1={padL}
                        y1={y}
                        x2={width - padR}
                        y2={y}
                        stroke="#E5E5E5"
                        strokeWidth={0.75}
                      />
                      <text
                        x={padL - 8}
                        y={y + 3.5}
                        textAnchor="end"
                        fontSize="10"
                        fontFamily="IBM Plex Mono, monospace"
                        fill="#525252"
                      >
                        10{supExp(exp)}
                      </text>
                    </g>
                  );
                })}

                {/* Open axes */}
                <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#1A1A1A" strokeWidth={0.9} />
                <line x1={padL} y1={padT + plotH} x2={width - padR} y2={padT + plotH} stroke="#1A1A1A" strokeWidth={0.9} />

                {/* Noise floor line */}
                {logMode !== 'didv' && (() => {
                  const floorY = yScaleLog(noiseFloorVal);
                  const labelY = floorY < padT + 18 ? floorY + 12 : floorY - 4;
                  return (
                    <g>
                      <line
                        x1={padL}
                        y1={floorY}
                        x2={width - padR}
                        y2={floorY}
                        stroke="#B4690E"
                        strokeWidth={1.15}
                        strokeDasharray="4 3"
                      />
                      <text
                        x={width - padR - 4}
                        y={labelY}
                        textAnchor="end"
                        fontSize="9.5"
                        fontFamily="IBM Plex Mono, monospace"
                        fill="#8A510B"
                      >
                        σ_bg floor ({noiseFloorVal.toExponential(1)})
                      </text>
                    </g>
                  );
                })()}

                {/* Vertical 0 V Fermi reference */}
                {minV < 0 && maxV > 0 && (
                  <line
                    x1={xScale(0)}
                    y1={padT}
                    x2={xScale(0)}
                    y2={padT + plotH}
                    stroke="#D4D0C8"
                    strokeWidth={0.75}
                    strokeDasharray="3 3"
                  />
                )}

                {/* Semi-log data curves */}
                <g clipPath="url(#semilog-plot-clip)">
                {logMode === 'raw_pair' ? (
                  <>
                    <path
                      d={sortedSpec
                        .map(
                          (p, i) =>
                            `${i === 0 ? 'M' : 'L'} ${xScale(p.biasV)} ${yScaleLog(p.iBg)}`
                        )
                        .join(' ')}
                      fill="none"
                      stroke="#525252"
                      strokeWidth={1.3}
                      strokeDasharray="3.5 2.5"
                    />
                    <path
                      d={sortedSpec
                        .map(
                          (p, i) =>
                            `${i === 0 ? 'M' : 'L'} ${xScale(p.biasV)} ${yScaleLog(p.iDefect)}`
                        )
                        .join(' ')}
                      fill="none"
                      stroke={activeDefect.color}
                      strokeWidth={1.85}
                    />
                    {sortedSpec.map((p) => (
                      <circle
                        key={p.biasV}
                        cx={xScale(p.biasV)}
                        cy={yScaleLog(p.iDefect)}
                        r={p.reliable ? 2.8 : 2.0}
                        fill={p.reliable ? activeDefect.color : '#FAF9F6'}
                        stroke={p.reliable ? activeDefect.color : '#B4690E'}
                        strokeWidth={1.2}
                        className="cursor-pointer"
                        onClick={() => handleSelectBiasV(p.biasV)}
                      />
                    ))}
                  </>
                ) : (
                  <>
                    {output.defects
                      .filter((d) => d.id !== activeDefect.id)
                      .map((d) => {
                        const pts = [...d.spectrum].sort((a, b) => a.biasV - b.biasV);
                        const dPath = pts
                          .map((p, i) => {
                            const val = logMode === 'idiff' ? p.iDiff : p.dIdV;
                            return `${i === 0 ? 'M' : 'L'} ${xScale(p.biasV)} ${yScaleLog(val)}`;
                          })
                          .join(' ');
                        return (
                          <path
                            key={d.id}
                            d={dPath}
                            fill="none"
                            stroke={d.color}
                            strokeWidth={1.2}
                            opacity={0.52}
                          />
                        );
                      })}

                    <path
                      d={sortedSpec
                        .map((p, i) => {
                          const val = logMode === 'idiff' ? p.iDiff : p.dIdV;
                          return `${i === 0 ? 'M' : 'L'} ${xScale(p.biasV)} ${yScaleLog(val)}`;
                        })
                        .join(' ')}
                      fill="none"
                      stroke={activeDefect.color}
                      strokeWidth={1.9}
                    />

                    {sortedSpec.map((p) => {
                      const raw = logMode === 'idiff' ? p.iDiff : p.dIdV;
                      const isPos = raw >= 0;
                      return (
                        <circle
                          key={p.biasV}
                          cx={xScale(p.biasV)}
                          cy={yScaleLog(raw)}
                          r={p.reliable ? 3.0 : 2.1}
                          fill={isPos ? activeDefect.color : '#FAF9F6'}
                          stroke={p.reliable ? activeDefect.color : '#B4690E'}
                          strokeWidth={p.reliable ? 1.35 : 1.0}
                          opacity={p.reliable ? 1 : 0.65}
                          className="cursor-pointer"
                          onClick={() => handleSelectBiasV(p.biasV)}
                        />
                      );
                    })}
                  </>
                )}
                </g>

                {/* Active bias cursor */}
                <line
                  x1={xScale(activeFrame.biasV)}
                  y1={padT}
                  x2={xScale(activeFrame.biasV)}
                  y2={padT + plotH}
                  stroke="#1A1A1A"
                  strokeWidth={0.95}
                />

                {/* X-axis ticks */}
                {xTicks.map((v, i) => (
                  <text
                    key={i}
                    x={xScale(v)}
                    y={padT + plotH + 17}
                    textAnchor="middle"
                    fontSize="10"
                    fontFamily="IBM Plex Mono, monospace"
                    fill="#525252"
                  >
                    {v > 0 ? `+${v.toFixed(1)}` : v.toFixed(1)} V
                  </text>
                ))}
                <text
                  x={padL + plotW / 2}
                  y={height - 4}
                  textAnchor="middle"
                  fontSize="10"
                  fontFamily="IBM Plex Sans, sans-serif"
                  fill="#525252"
                >
                  Sample Bias V_bias (V)
                </text>
                <text
                  x={15}
                  y={padT + plotH / 2}
                  textAnchor="middle"
                  fontSize="10"
                  fontFamily="IBM Plex Sans, sans-serif"
                  fill="#525252"
                  transform={`rotate(-90 15 ${padT + plotH / 2})`}
                >
                  {logMode === 'idiff'
                    ? `|I_diff| (${unitLabel}, log₁₀)`
                    : logMode === 'didv'
                      ? `|dI/dV| (${unitLabel}/V, log₁₀)`
                      : `|I| (${unitLabel}, log₁₀)`}
                </text>
              </svg>

              {/* Quiet inline key */}
              <div className="flex flex-wrap items-center justify-between gap-3 text-[11px] text-[#525252]">
                <div className="flex flex-wrap items-center gap-4">
                  {logMode === 'raw_pair' ? (
                    <>
                      <span className="inline-flex items-center gap-1.5">
                        <span
                          className="w-3 h-[1.5px] inline-block"
                          style={{ backgroundColor: activeDefect.color }}
                        />
                        |I_defect(V)|
                      </span>
                      <span className="inline-flex items-center gap-1.5">
                        <span className="w-3 h-0 border-t border-dashed border-[#525252] inline-block" />
                        |I_bg(V)| terrace
                      </span>
                    </>
                  ) : (
                    <>
                      <span className="inline-flex items-center gap-1.5">
                        <span
                          className="w-2 h-2 rounded-full inline-block"
                          style={{ backgroundColor: activeDefect.color }}
                        />
                        Positive (+)
                      </span>
                      <span className="inline-flex items-center gap-1.5">
                        <span
                          className="w-2 h-2 rounded-full bg-[#FAF9F6] border inline-block"
                          style={{ borderColor: activeDefect.color }}
                        />
                        Negative (−)
                      </span>
                    </>
                  )}
                  <span className="inline-flex items-center gap-1.5 text-[#1D4E89]">
                    <span className="w-3 h-2 inline-block bg-[#DCE8F5] border border-[#A5C2E0]" />
                    Inverted in-gap
                  </span>
                  <span className="inline-flex items-center gap-1.5 text-[#0F766E]">
                    <span className="w-3 h-2 inline-block bg-[#DFF2EF] border border-[#99D5CC]" />
                    Enhanced in-gap
                  </span>
                </div>
                <span className="font-mono tabular-nums">
                  Active V = {fmtV(activeFrame.biasV)}
                </span>
              </div>

              <figcaption className="fig-caption">
                <strong>Figure 1.</strong> Semi-logarithmic magnitude curve for {activeDefect.label}.
                Shaded bands denote contiguous bias windows consistent with candidate in-gap
                electronic states; click any marker to move the active bias cursor.
              </figcaption>
            </>
          ) : (
            <div className="py-8 border-t border-b border-[#E5E5E5] text-sm font-serif text-[#525252]">
              No tracked defects available in the current stack.
            </div>
          )}
        </figure>

        {/* Right: Active Defect Joint Morphology Summary */}
        <aside className="xl:pl-10 xl:border-l border-[#E5E5E5] divide-y divide-[#E5E5E5]">
          {activeDefect ? (
            <>
              <div className="pb-5">
                <div className="kicker text-[10px]">
                  Joint Classification · {activeDefect.id}
                </div>
                <div className="font-serif text-xl font-medium text-[#1A1A1A] mt-1 leading-snug">
                  {activeDefect.morphology.jointClassification}
                </div>
                <p className="text-xs text-[#525252] mt-1">
                  {activeDefect.morphology.morphologyClass} · {activeDefect.clusterLabel}
                </p>
              </div>

              <div className="py-5 grid grid-cols-2 gap-4 text-xs">
                <div>
                  <div className="text-[#525252]">FWHM / FOV share</div>
                  <div className="font-mono font-medium tabular-nums text-[#1A1A1A] mt-0.5">
                    {activeDefect.morphology.fwhmNm.toFixed(1)} nm ({(activeDefect.morphology.fovFraction * 100).toFixed(0)}%)
                  </div>
                </div>
                <div>
                  <div className="text-[#525252]">Aspect / eccentricity</div>
                  <div className="font-mono font-medium tabular-nums text-[#1A1A1A] mt-0.5">
                    {activeDefect.morphology.aspectRatio.toFixed(2)} · e={activeDefect.morphology.eccentricity.toFixed(2)}
                  </div>
                </div>
                <div>
                  <div className="text-[#525252]">+V / −V polarity</div>
                  <div className="font-mono text-[#1A1A1A] mt-0.5">
                    {activeDefect.morphology.posBiasPolarity === 'dark_suppressed' ? 'Dark' : activeDefect.morphology.posBiasPolarity === 'bright_enhanced' ? 'Bright' : 'Flat'} /{' '}
                    {activeDefect.morphology.negBiasPolarity === 'dark_suppressed' ? 'Dark' : activeDefect.morphology.negBiasPolarity === 'bright_enhanced' ? 'Bright' : 'Flat'}
                  </div>
                </div>
                <div>
                  <div className="text-[#525252]">Rectification ratio</div>
                  <div className="font-mono font-medium tabular-nums text-[#1A1A1A] mt-0.5">
                    {activeDefect.morphology.rectificationRatio.toFixed(2)}× · {activeDefect.morphology.edgeProximity === 'near_border' ? 'Edge' : 'Interior'}
                  </div>
                </div>
              </div>

              {/* Identified In-Gap Bias Ranges */}
              <div className="pt-5 space-y-3">
                <div className="flex items-baseline justify-between">
                  <h3 className="kicker text-[10px]">Candidate In-Gap Ranges</h3>
                  <span className="text-[11px] font-mono tabular-nums text-[#525252]">
                    {activeDefect.inGapWindows.length} detected
                  </span>
                </div>

                {activeDefect.inGapWindows.length > 0 ? (
                  <div className="divide-y divide-[#E5E5E5] border-t border-b border-[#E5E5E5]">
                    {activeDefect.inGapWindows.map((win, idx) => (
                      <button
                        key={idx}
                        type="button"
                        onClick={() => handleSelectBiasV(win.peakV)}
                        className="w-full text-left py-2.5 px-1 hover:bg-[#EDF1F6]/60 transition-colors"
                      >
                        <div className="flex items-baseline justify-between gap-2">
                          <span className="text-xs font-mono font-medium tabular-nums text-[#1A1A1A]">
                            {fmtV(win.startV)} → {fmtV(win.endV)}
                          </span>
                          <span
                            className={`text-[11px] font-mono ${
                              win.confidence === 'high'
                                ? 'text-[#0F766E] font-medium'
                                : win.confidence === 'moderate'
                                  ? 'text-[#1D4E89] font-medium'
                                  : 'text-[#B4690E]'
                            }`}
                          >
                            Peak {fmtV(win.peakV)} · CNR {win.peakCnr.toFixed(1)}
                          </span>
                        </div>
                        <div className="text-[11px] text-[#525252] mt-0.5">
                          {win.mechanism} · dI/dV {win.peakDidV >= 0 ? '+' : ''}
                          {win.peakDidV.toFixed(2)} {unitLabel}/V
                        </div>
                      </button>
                    ))}
                  </div>
                ) : (
                  <p className="text-xs font-serif italic text-[#525252]">
                    No contiguous sub-gap bias interval exceeded the reliability threshold (CNR ≥ {params.cnrThreshold.toFixed(1)}).
                  </p>
                )}
              </div>
            </>
          ) : (
            <div className="py-5 text-xs text-[#525252]">Select a defect to view joint classification.</div>
          )}
        </aside>
      </div>

      {/* PANEL 2: Joint Current-Map Morphology & Spectroscopy Classification Table */}
      <section className="pb-10 border-b border-[#E5E5E5]">
        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
          <div>
            <p className="kicker text-[10.5px]">Table 1</p>
            <h2 className="font-serif text-xl font-medium text-[#1A1A1A] mt-0.5">
              Defect Classification Matrix · Morphology &amp; Spectroscopy
            </h2>
          </div>
          <span className="text-xs font-mono tabular-nums text-[#525252]">
            {output.defects.length} tracked {output.defects.length === 1 ? 'defect' : 'defects'} · {output.fovNm.toFixed(0)} nm FOV
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="booktabs">
            <thead>
              <tr>
                <th>ID</th>
                <th>Joint Classification</th>
                <th className="num">FWHM (nm)</th>
                <th className="num">Aspect</th>
                <th>+V / −V Contrast</th>
                <th className="num">Peak dI/dV ({unitLabel}/V)</th>
                <th>In-Gap Bias Ranges</th>
              </tr>
            </thead>
            <tbody>
              {output.defects.map((d) => {
                const maxDidV = d.spectrum.reduce(
                  (m, s) => (Math.abs(s.dIdV) > Math.abs(m) ? s.dIdV : m),
                  0
                );
                const isSel = d.id === activeDefect?.id;
                return (
                  <tr
                    key={d.id}
                    onClick={() => onSelectDefect(d.id)}
                    className={`cursor-pointer transition-colors ${
                      isSel ? 'bg-[#EDF1F6]/80' : 'hover:bg-[#F3F1EC]/60'
                    }`}
                  >
                    <td className="font-mono font-medium whitespace-nowrap text-[#1A1A1A]">
                      <span
                        className="w-2.5 h-2.5 inline-block mr-2 align-middle"
                        style={{ backgroundColor: d.color }}
                      />
                      {d.id}
                    </td>
                    <td className="font-medium text-[#1A1A1A]">
                      {d.morphology.jointClassification}
                    </td>
                    <td className="num">{d.morphology.fwhmNm.toFixed(1)}</td>
                    <td className="num text-[#525252]">{d.morphology.aspectRatio.toFixed(2)}</td>
                    <td className="text-[#525252] whitespace-nowrap">
                      {fmtPolarity(d.morphology.posBiasPolarity)} / {fmtPolarity(d.morphology.negBiasPolarity)}
                    </td>
                    <td className="num whitespace-nowrap">
                      {maxDidV >= 0 ? '+' : ''}
                      {maxDidV.toFixed(2)}
                    </td>
                    <td className="font-mono tabular-nums text-[#1E3A5F]">
                      {d.inGapWindows.length > 0
                        ? d.inGapWindows
                            .map((w) => `[${w.startV.toFixed(1)}, ${w.endV.toFixed(1)} V]`)
                            .join(', ')
                        : '—'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* PANEL 3: Cross-Dataset & Bias-Dependent SPM Transferability Testing */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-12 items-start">
        {/* Left: Real MoS2 Multi-Scale Transfer Matrix */}
        <section className="space-y-4">
          <div>
            <p className="kicker text-[10.5px]">Table 2</p>
            <h2 className="font-serif text-xl font-medium text-[#1A1A1A] mt-0.5">
              Cross-Dataset Transfer Matrix
            </h2>
            <p className="font-serif text-[13.5px] text-[#525252] mt-1">
              Evaluates FOV scale transfer (85 nm ↔ 10 nm) and forward/reverse sweep repeatability
              across Datasets 1, 3, and 4.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3 text-xs pt-1">
            <span className="kicker text-[10px]">Benchmark:</span>
            {BUNDLED_DATASETS.map((ds) => {
              const isAct = activeSource === 'png' && activeBundledId === ds.id;
              const evaluated = Boolean(benchmarks[ds.id]);
              return (
                <button
                  key={ds.id}
                  type="button"
                  disabled={isLoadingPng}
                  onClick={() => onSelectBundledDataset(ds.id)}
                  className={`pb-0.5 font-mono border-b transition-colors whitespace-nowrap disabled:opacity-40 ${
                    isAct
                      ? 'text-[#1E3A5F] border-[#1E3A5F] font-medium'
                      : evaluated
                        ? 'text-[#1A1A1A] border-[#C9C6BE] hover:border-[#1E3A5F]'
                        : 'text-[#525252] border-transparent hover:text-[#1A1A1A]'
                  }`}
                >
                  {ds.shortLabel} ({ds.fovNm} nm{ds.sweepDirection === 'ascending' ? ' rev' : ''})
                  {evaluated ? ' ✓' : ''}
                </button>
              );
            })}
          </div>

          <div className="overflow-x-auto">
            <table className="booktabs">
              <thead>
                <tr>
                  <th>Dataset</th>
                  <th>FOV / Sweep</th>
                  <th className="num">Defects</th>
                  <th className="num">Drift (nm)</th>
                  <th className="num">Max CNR</th>
                  <th>In-Gap</th>
                </tr>
              </thead>
              <tbody>
                {benchmarkList.length > 0 ? (
                  benchmarkList.map((b) => (
                    <tr key={b.key}>
                      <td className="font-medium text-[#1A1A1A]">{b.label}</td>
                      <td className="font-mono text-[#525252] whitespace-nowrap">
                        {b.fovNm.toFixed(0)} nm · {b.sweepOrder === 'ascending' ? '−V→+V' : '+V→−V'}
                      </td>
                      <td className="num">{b.defectCount}</td>
                      <td className="num">{b.maxDriftNm.toFixed(2)}</td>
                      <td className="num text-[#1E3A5F] font-medium">
                        {b.maxCnr.toFixed(2)}
                      </td>
                      <td className="font-mono text-[#525252]">{b.inGapSummary}</td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={6} className="py-4 text-[#525252] italic font-serif">
                      Switch between Datasets 1, 3, and 4 above to record side-by-side metrics.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>

        {/* Right: Cross-Modality SPM Transferability Tester */}
        <section className="space-y-4">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <p className="kicker text-[10.5px]">Generalization</p>
              <h2 className="font-serif text-xl font-medium text-[#1A1A1A] mt-0.5">
                SPM Modality Transferability Stress Test
              </h2>
              <p className="font-serif text-[13.5px] text-[#525252] mt-1">
                Executes the unmodified registration, DoG detection, annulus, and semi-log/dI/dV
                pipeline on controlled STM/STS, KPFM/EFM, and high-drift reverse-sweep cAFM stacks.
              </p>
            </div>
            <button
              type="button"
              onClick={handleRunAllTransferTests}
              className="px-3 py-1.5 text-xs font-medium text-white bg-[#1E3A5F] hover:bg-[#152B47] transition-colors whitespace-nowrap shrink-0"
            >
              Run all 3 modalities
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 border-t border-l border-[#C9C6BE]">
            {(
              [
                { id: 'stm_sts', label: 'STM / STS dI/dV', meta: '15 nm · ±1.5 V' },
                { id: 'kpfm_efm', label: 'KPFM / EFM', meta: '50 nm · ±3.0 V' },
                { id: 'cafm_high_drift', label: 'High-Drift cAFM', meta: '10 nm · −2→+2 V' },
              ] as Array<{ id: SpmModalityId; label: string; meta: string }>
            ).map((m) => {
              const res = transferResults[m.id];
              const isSel = selectedModality === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => handleRunTransferTest(m.id)}
                  className={`text-left p-3 border-r border-b border-[#C9C6BE] transition-colors ${
                    isSel
                      ? 'bg-[#EDF1F6]'
                      : 'bg-transparent hover:bg-[#F3F1EC]/60'
                  }`}
                >
                  <div className="flex items-baseline justify-between gap-1">
                    <span className={`text-xs font-medium ${isSel ? 'text-[#1E3A5F]' : 'text-[#1A1A1A]'}`}>
                      {m.label}
                    </span>
                    {res && (
                      <span className={`text-[10.5px] font-mono font-medium ${res.passed ? 'text-[#0F766E]' : 'text-[#B4690E]'}`}>
                        {res.passed ? 'Pass' : 'Partial'}
                      </span>
                    )}
                  </div>
                  <div className="text-[11px] font-mono text-[#525252] mt-0.5">{m.meta}</div>
                </button>
              );
            })}
          </div>

          {activeTransferResult && (
            <div className="border-t border-[#1A1A1A] border-b border-b-[#1A1A1A] py-4 space-y-4">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <div className="text-xs font-medium text-[#1A1A1A]">
                  {activeTransferResult.title} · <span className="font-mono text-[#525252]">{activeTransferResult.biasRangeLabel}</span>
                </div>
                <span
                  className={`text-xs font-mono font-medium ${
                    activeTransferResult.passed ? 'text-[#0F766E]' : 'text-[#B4690E]'
                  }`}
                >
                  {activeTransferResult.passed ? 'Transfer verified' : 'Partial transfer'} (
                  {activeTransferResult.computeMs} ms)
                </span>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs font-mono tabular-nums">
                <div>
                  <div className="font-sans text-[11px] text-[#525252]">Centroid error</div>
                  <div className="font-medium text-[#1A1A1A] mt-0.5">
                    {activeTransferResult.centroidErrorNm !== null
                      ? `${activeTransferResult.centroidErrorNm.toFixed(2)} nm`
                      : 'Missed'}
                  </div>
                </div>
                <div>
                  <div className="font-sans text-[11px] text-[#525252]">Drift tracked</div>
                  <div className="font-medium text-[#1A1A1A] mt-0.5">
                    {activeTransferResult.peakDriftRecoveredNm.toFixed(2)} /{' '}
                    {activeTransferResult.peakDriftInjectedNm.toFixed(1)} nm
                  </div>
                </div>
                <div>
                  <div className="font-sans text-[11px] text-[#525252]">Peak CNR</div>
                  <div className="font-medium text-[#1E3A5F] mt-0.5">
                    {activeTransferResult.maxCnr.toFixed(2)}
                  </div>
                </div>
                <div>
                  <div className="font-sans text-[11px] text-[#525252]">Recovered in-gap</div>
                  <div className="font-medium text-[#1A1A1A] mt-0.5 truncate" title={activeTransferResult.recoveredWindows}>
                    {activeTransferResult.recoveredWindows}
                  </div>
                </div>
              </div>

              <div className="text-xs text-[#525252] pt-3 border-t border-[#E5E5E5] flex flex-wrap items-center justify-between gap-2">
                <span>
                  Joint label: <strong className="text-[#1A1A1A] font-medium">{activeTransferResult.recoveredJointClass}</strong>
                </span>
                <button
                  type="button"
                  onClick={onOpenIbwStudio}
                  className="text-[#1E3A5F] hover:underline underline-offset-4 font-medium whitespace-nowrap"
                >
                  Upload custom SPM .ibw →
                </button>
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
