import React, { useEffect, useMemo, useRef, useState } from 'react';
import type { ColormapName, PipelineOutput, PipelineParams } from '../pipeline/types';
import { getColormapLUT } from '../utils/colormaps';
import { buildDriftCsv, triggerFileDownload } from '../utils/export';
import { CafmCanvas } from './CafmCanvas';

type CompareMode = 'side-by-side' | 'blink' | 'difference' | 'swipe';

function lerpColorHex(t: number): string {
  const x = Math.max(0, Math.min(1, t));
  // Sequential editorial ramp: cobalt (#1D4E89) -> deep teal (#0F766E) -> vermilion (#C4452B)
  const stops: Array<[number, number, number, number]> = [
    [0.0, 29, 78, 137],
    [0.5, 15, 118, 110],
    [1.0, 196, 69, 43],
  ];
  for (let i = 0; i < stops.length - 1; i++) {
    const [p0, r0, g0, b0] = stops[i];
    const [p1, r1, g1, b1] = stops[i + 1];
    if (x >= p0 && x <= p1) {
      const f = (x - p0) / (p1 - p0);
      const r = Math.round(r0 + (r1 - r0) * f);
      const g = Math.round(g0 + (g1 - g0) * f);
      const b = Math.round(b0 + (b1 - b0) * f);
      return `rgb(${r}, ${g}, ${b})`;
    }
  }
  return 'rgb(196, 69, 43)';
}

function renderNormalizedToCanvas(
  canvas: HTMLCanvasElement,
  data: Float32Array,
  size: number,
  colormap: ColormapName
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx || data.length === 0) return;
  const lut = getColormapLUT(colormap);
  const imgData = ctx.createImageData(size, size);
  const px = imgData.data;
  let mn = Infinity;
  let mx = -Infinity;
  for (let i = 0; i < data.length; i++) {
    if (data[i] < mn) mn = data[i];
    if (data[i] > mx) mx = data[i];
  }
  const span = mx - mn > 1e-6 ? mx - mn : 1;
  for (let i = 0; i < data.length; i++) {
    const norm = Math.max(0, Math.min(1, (data[i] - mn) / span));
    const cIdx = Math.round(norm * 255) * 3;
    const o = i * 4;
    px[o] = lut[cIdx];
    px[o + 1] = lut[cIdx + 1];
    px[o + 2] = lut[cIdx + 2];
    px[o + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
}

interface SwipeCompareProps {
  raw1: Float32Array;
  aligned: Float32Array;
  size: number;
  colormap: ColormapName;
  splitPct: number;
  onChangeSplitPct: (pct: number) => void;
}

function SwipeCompare({
  raw1,
  aligned,
  size,
  colormap,
  splitPct,
  onChangeSplitPct,
}: SwipeCompareProps) {
  const rawRef = useRef<HTMLCanvasElement | null>(null);
  const alignedRef = useRef<HTMLCanvasElement | null>(null);
  const [dragging, setDragging] = useState(false);

  useEffect(() => {
    if (rawRef.current) renderNormalizedToCanvas(rawRef.current, raw1, size, colormap);
  }, [raw1, size, colormap]);

  useEffect(() => {
    if (alignedRef.current) renderNormalizedToCanvas(alignedRef.current, aligned, size, colormap);
  }, [aligned, size, colormap]);

  const updateFromPointer = (e: React.PointerEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const pct = Math.max(2, Math.min(98, ((e.clientX - rect.left) / Math.max(1, rect.width)) * 100));
    onChangeSplitPct(Math.round(pct));
  };

  return (
    <div className="space-y-2.5 max-w-[420px]">
      <div
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          setDragging(true);
          updateFromPointer(e);
        }}
        onPointerMove={(e) => {
          if (dragging) updateFromPointer(e);
        }}
        onPointerUp={() => setDragging(false)}
        onPointerCancel={() => setDragging(false)}
        className="relative w-full aspect-square border border-[#1A1A1A]/75 bg-[#141414] overflow-hidden select-none cursor-ew-resize touch-none"
      >
        <canvas
          ref={alignedRef}
          width={size}
          height={size}
          className="absolute inset-0 w-full h-full block [image-rendering:pixelated]"
        />
        <div
          className="absolute inset-0 overflow-hidden"
          style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
        >
          <canvas
            ref={rawRef}
            width={size}
            height={size}
            className="w-full h-full block [image-rendering:pixelated]"
          />
        </div>
        <div
          style={{ left: `${splitPct}%` }}
          className="absolute inset-y-0 w-[1.5px] -translate-x-1/2 bg-[#FAF9F6] shadow-[0_0_0_1px_rgba(26,26,26,0.85)] pointer-events-none"
        >
          <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-5 h-5 rounded-full bg-[#FAF9F6] border border-[#1A1A1A] flex items-center justify-center text-[9px] font-mono text-[#1A1A1A]">
            ↔
          </div>
        </div>
        <span className="absolute top-2 left-2 bg-[#1A1A1A]/85 text-[#FAF9F6] font-mono text-[10px] px-1.5 py-0.5 pointer-events-none">
          Raw Scan 1
        </span>
        <span className="absolute top-2 right-2 bg-[#1E3A5F]/90 text-[#FAF9F6] font-mono text-[10px] px-1.5 py-0.5 pointer-events-none">
          Aligned
        </span>
      </div>
      <div className="flex items-center gap-3">
        <label htmlFor="reg-swipe-slider" className="text-[11px] font-mono text-[#525252] whitespace-nowrap">
          Split {splitPct}%
        </label>
        <input
          id="reg-swipe-slider"
          type="range"
          min={2}
          max={98}
          value={splitPct}
          onChange={(e) => onChangeSplitPct(Number(e.target.value))}
          className="flex-1"
        />
      </div>
    </div>
  );
}

interface RegistrationViewProps {
  output: PipelineOutput;
  params: PipelineParams;
  biasIndex: number;
  onChangeBiasIndex: (idx: number) => void;
  colormap: ColormapName;
}

export function RegistrationView({
  output,
  params,
  biasIndex,
  onChangeBiasIndex,
  colormap,
}: RegistrationViewProps) {
  const activeFrame = output.frames[biasIndex] ?? output.frames[0];
  const [compareMode, setCompareMode] = useState<CompareMode>('side-by-side');
  const [blinkShowAligned, setBlinkShowAligned] = useState(true);
  const [blinkHeld, setBlinkHeld] = useState(false);
  const [swipePct, setSwipePct] = useState(50);

  useEffect(() => {
    if (compareMode !== 'blink' || blinkHeld) return;
    const timer = window.setInterval(() => {
      setBlinkShowAligned((prev) => !prev);
    }, 650);
    return () => window.clearInterval(timer);
  }, [compareMode, blinkHeld]);

  const diffData = useMemo(() => {
    const a = activeFrame.raw1;
    const b = activeFrame.aligned;
    const n = Math.min(a.length, b.length);
    const abs = new Float32Array(n);
    let sqSum = 0;
    for (let i = 0; i < n; i++) {
      const d = a[i] - b[i];
      sqSum += d * d;
      abs[i] = Math.abs(d);
    }
    const rms = n > 0 ? Math.sqrt(sqSum / n) : 0;
    const sorted = new Float32Array(abs);
    sorted.sort();
    const lo = sorted[Math.floor(n * 0.01)] ?? 0;
    const hi = sorted[Math.floor(n * 0.99)] ?? 1;
    const span = hi - lo > 1e-6 ? hi - lo : Math.max(sorted[n - 1] ?? 1, 1e-6);
    const norm = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const v = (abs[i] - lo) / span;
      norm[i] = v < 0 ? 0 : v > 1 ? 1 : v;
    }
    return { norm, rms };
  }, [activeFrame.raw1, activeFrame.aligned]);

  const stats = useMemo(() => {
    let maxDx = 0;
    let maxDy = 0;
    let interpolatedCount = 0;
    let intraSum = 0;
    for (const f of output.frames) {
      maxDx = Math.max(maxDx, Math.abs(f.drift.cumDxNm));
      maxDy = Math.max(maxDy, Math.abs(f.drift.cumDyNm));
      if (f.drift.interpolated) interpolatedCount++;
      intraSum += Math.hypot(f.drift.intraDxNm, f.drift.intraDyNm);
    }
    return {
      maxDx,
      maxDy,
      interpolatedCount,
      anchoredCount: output.frames.length - interpolatedCount,
      meanIntraNm: intraSum / Math.max(1, output.frames.length),
    };
  }, [output]);

  const width = 640;
  const height = 240;
  const padL = 48;
  const padR = 38;
  const padT = 18;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const sortedFrames = useMemo(
    () => [...output.frames].sort((a, b) => a.biasV - b.biasV),
    [output.frames]
  );

  // Chronological acquisition order (matching sweepOrder)
  const chronoFrames = useMemo(() => {
    const indexed = output.frames.map((frame, origIdx) => ({ frame, origIdx }));
    if (output.sweepOrder === 'descending') {
      indexed.sort((a, b) => b.frame.biasV - a.frame.biasV);
    } else {
      indexed.sort((a, b) => a.frame.biasV - b.frame.biasV);
    }
    return indexed;
  }, [output.frames, output.sweepOrder]);

  const minV = sortedFrames.length > 0 ? sortedFrames[0].biasV : -2.0;
  const maxV = sortedFrames.length > 0 ? sortedFrames[sortedFrames.length - 1].biasV : 2.0;
  const spanV = Math.max(maxV - minV, 0.2);

  const maxAbsDrift = useMemo(() => {
    let m = output.fovNm <= 20 ? 1.5 : 2.0;
    for (const f of sortedFrames) {
      m = Math.max(m, Math.abs(f.drift.cumDxNm), Math.abs(f.drift.cumDyNm));
    }
    return Number((m * 1.15).toFixed(1));
  }, [sortedFrames, output.fovNm]);

  const xScale = (v: number) => padL + ((v - minV) / spanV) * plotW;
  const yScale = (nm: number) => padT + plotH - ((nm + maxAbsDrift) / (2 * maxAbsDrift)) * plotH;
  const xTicks = [minV, minV + spanV * 0.25, minV + spanV * 0.5, minV + spanV * 0.75, maxV];

  const dxPath = sortedFrames
    .map((f, i) => `${i === 0 ? 'M' : 'L'} ${xScale(f.biasV)} ${yScale(f.drift.cumDxNm)}`)
    .join(' ');
  const dyPath = sortedFrames
    .map((f, i) => `${i === 0 ? 'M' : 'L'} ${xScale(f.biasV)} ${yScale(f.drift.cumDyNm)}`)
    .join(' ');

  const lastFrame = sortedFrames[sortedFrames.length - 1];
  const dxEndY = lastFrame ? yScale(lastFrame.drift.cumDxNm) : padT;
  const dyEndY = lastFrame ? yScale(lastFrame.drift.cumDyNm) : padT + 14;
  const labelsClose = Math.abs(dxEndY - dyEndY) < 11;

  return (
    <div className="max-w-[1360px] mx-auto px-5 sm:px-8 pt-8 pb-8 space-y-10">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 pb-6 border-b border-[#E5E5E5]">
        <div>
          <p className="kicker">Module 1</p>
          <h1 className="text-2xl sm:text-3xl font-medium tracking-[-0.01em] text-[#1A1A1A] mt-1">
            Drift Correction &amp; Scan Registration
          </h1>
          <p className="font-serif text-[15px] text-[#525252] mt-1.5 prose-measure">
            Intra-voltage Scan 1 / Scan 2 phase cross-correlation followed by polarity-invariant
            progressive registration with linear bandgap interpolation.
          </p>
        </div>
        <button
          type="button"
          onClick={() => triggerFileDownload('mos2_drift_trajectory.csv', buildDriftCsv(output), 'text/csv')}
          className="px-3.5 py-1.5 text-xs text-[#1A1A1A] border border-[#1A1A1A] hover:bg-[#1E3A5F] hover:text-white hover:border-[#1E3A5F] transition-colors whitespace-nowrap"
        >
          Download Drift CSV
        </button>
      </div>

      {/* 4-Column Quantitative KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-8 pb-8 border-b border-[#E5E5E5]">
        <div>
          <div className="kicker text-[10.5px]">Anchored High-Contrast</div>
          <div className="text-2xl font-mono font-medium tabular-nums text-[#1A1A1A] mt-1.5">
            {stats.anchoredCount}
            <span className="text-xs font-normal text-[#525252]"> / {output.biasCount}</span>
          </div>
        </div>
        <div>
          <div className="kicker text-[10.5px]">Interpolated Gap Biases</div>
          <div className="text-2xl font-mono font-medium tabular-nums text-[#1A1A1A] mt-1.5">
            {stats.interpolatedCount}
            <span className="text-xs font-normal text-[#525252]"> frames</span>
          </div>
        </div>
        <div>
          <div className="kicker text-[10.5px]">Peak Drift (|Δx|, |Δy|)</div>
          <div className="text-2xl font-mono font-medium tabular-nums text-[#1A1A1A] mt-1.5">
            {stats.maxDx.toFixed(2)}, {stats.maxDy.toFixed(2)}
            <span className="text-xs font-normal text-[#525252]"> nm</span>
          </div>
        </div>
        <div>
          <div className="kicker text-[10.5px]">Mean Repeat Noise (σ_repeat)</div>
          <div className="text-2xl font-mono font-medium tabular-nums text-[#1A1A1A] mt-1.5">
            {output.meanRepeatNoise.toFixed(3)}
            <span className="text-xs font-normal text-[#525252]"> {output.currentUnit}</span>
          </div>
        </div>
      </div>

      {/* Cumulative Drift Trajectory Plot + Side-by-Side Raw vs Aligned */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-12 items-start pb-10 border-b border-[#E5E5E5]">
        <figure className="m-0">
          <div className="flex items-baseline justify-between mb-2">
            <h3 className="text-[13px] font-medium text-[#1A1A1A]">
              Cumulative Drift Vector Δx(V), Δy(V)
            </h3>
            <span className="text-[11px] font-mono tabular-nums text-[#525252]">
              Active: {activeFrame.biasV >= 0 ? '+' : ''}{activeFrame.biasV.toFixed(2)} V
            </span>
          </div>

          <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto bg-transparent overflow-visible">
            {/* Shaded interpolated regions */}
            {sortedFrames.map((f) => {
              if (!f.drift.interpolated) return null;
              const x = xScale(f.biasV - 0.05);
              const w = xScale(f.biasV + 0.05) - x;
              return (
                <rect key={f.biasV} x={x} y={padT} width={w} height={plotH} fill="#F6EBD8" opacity={0.8} />
              );
            })}

            {/* Gridlines */}
            {[-maxAbsDrift, -maxAbsDrift / 2, 0, maxAbsDrift / 2, maxAbsDrift].map((yv, idx) => (
              <g key={idx}>
                <line
                  x1={padL}
                  y1={yScale(yv)}
                  x2={width - padR}
                  y2={yScale(yv)}
                  stroke={yv === 0 ? '#9E9B93' : '#E5E5E5'}
                  strokeWidth={0.75}
                  strokeDasharray={yv === 0 ? '2 2.5' : undefined}
                />
                <text
                  x={padL - 7}
                  y={yScale(yv) + 3}
                  textAnchor="end"
                  fontSize="9.5"
                  fontFamily="IBM Plex Mono, monospace"
                  fill="#525252"
                >
                  {yv.toFixed(1)}
                </text>
              </g>
            ))}

            {/* Open axes */}
            <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="#1A1A1A" strokeWidth={0.9} />
            <line x1={padL} y1={padT + plotH} x2={width - padR} y2={padT + plotH} stroke="#1A1A1A" strokeWidth={0.9} />

            <path d={dxPath} fill="none" stroke="#1D4E89" strokeWidth={1.8} />
            <path d={dyPath} fill="none" stroke="#C4452B" strokeWidth={1.6} strokeDasharray="4.5 2.5" />

            {/* Direct end-of-line labels */}
            {lastFrame && (
              <>
                <text
                  x={xScale(lastFrame.biasV) + 6}
                  y={(labelsClose && dxEndY <= dyEndY ? dxEndY - 3 : dxEndY) + 3}
                  fontSize="9.5"
                  fontFamily="IBM Plex Mono, monospace"
                  fontWeight="600"
                  fill="#1D4E89"
                >
                  Δx
                </text>
                <text
                  x={xScale(lastFrame.biasV) + 6}
                  y={(labelsClose && dxEndY <= dyEndY ? dyEndY + 6 : dyEndY) + 3}
                  fontSize="9.5"
                  fontFamily="IBM Plex Mono, monospace"
                  fontWeight="600"
                  fill="#C4452B"
                >
                  Δy
                </text>
              </>
            )}

            {/* Markers */}
            {sortedFrames.map((f) => (
              <g key={f.biasV}>
                <circle
                  cx={xScale(f.biasV)}
                  cy={yScale(f.drift.cumDxNm)}
                  r={f.drift.interpolated ? 2.0 : 2.6}
                  fill={f.drift.interpolated ? '#FAF9F6' : '#1D4E89'}
                  stroke="#1D4E89"
                  strokeWidth={1.1}
                />
                <circle
                  cx={xScale(f.biasV)}
                  cy={yScale(f.drift.cumDyNm)}
                  r={f.drift.interpolated ? 2.0 : 2.4}
                  fill={f.drift.interpolated ? '#FAF9F6' : '#C4452B'}
                  stroke="#C4452B"
                  strokeWidth={1.1}
                />
              </g>
            ))}

            {/* Active bias cursor */}
            <line
              x1={xScale(activeFrame.biasV)}
              y1={padT}
              x2={xScale(activeFrame.biasV)}
              y2={padT + plotH}
              stroke="#1A1A1A"
              strokeWidth={0.9}
            />

            {xTicks.map((v, idx) => (
              <text
                key={idx}
                x={xScale(v)}
                y={padT + plotH + 15}
                textAnchor="middle"
                fontSize="9.5"
                fontFamily="IBM Plex Mono, monospace"
                fill="#525252"
              >
                {v > 0 ? `+${v.toFixed(1)}` : v.toFixed(1)} V
              </text>
            ))}
            <text
              x={13}
              y={padT + plotH / 2}
              textAnchor="middle"
              fontSize="10"
              fontFamily="IBM Plex Sans, sans-serif"
              fill="#525252"
              transform={`rotate(-90 13 ${padT + plotH / 2})`}
            >
              Drift (nm)
            </text>
          </svg>

          <figcaption className="fig-caption">
            <strong>Figure 1.</strong> Cumulative lateral piezo drift along x (solid cobalt) and y
            (dashed vermilion) across the bias sweep. Shaded ochre bands and open markers indicate
            low-contrast bandgap biases interpolated from neighboring anchored frames.
          </figcaption>

          {/* Scrubber */}
          <div className="mt-5 pt-4 border-t border-[#E5E5E5]">
            <div className="flex justify-between text-xs mb-1">
              <label htmlFor="reg-bias-slider" className="text-[#525252]">
                Inspect bias frame comparison
              </label>
              <span className="font-mono tabular-nums text-[#1E3A5F] font-medium">
                {activeFrame.biasV >= 0 ? '+' : ''}{activeFrame.biasV.toFixed(2)} V
              </span>
            </div>
            <input
              id="reg-bias-slider"
              type="range"
              min={0}
              max={output.frames.length - 1}
              value={biasIndex}
              onChange={(e) => onChangeBiasIndex(Number(e.target.value))}
              className="w-full"
            />
          </div>
        </figure>

        {/* Before / After Registration Comparison */}
        <figure className="m-0">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <h3 className="text-[13px] font-medium text-[#1A1A1A]">
              Visual Alignment Check
            </h3>
            <div
              className="inline-flex items-center border border-[#C9C6BE] divide-x divide-[#C9C6BE]"
              role="group"
              aria-label="Registration comparison mode"
            >
              {(
                [
                  { id: 'side-by-side', label: 'Side-by-side' },
                  { id: 'blink', label: 'Blink' },
                  { id: 'difference', label: 'Difference' },
                  { id: 'swipe', label: 'Swipe' },
                ] as Array<{ id: CompareMode; label: string }>
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setCompareMode(m.id)}
                  className={`px-2 py-1 text-[11px] transition-colors whitespace-nowrap ${
                    compareMode === m.id
                      ? 'bg-[#1E3A5F] text-white font-medium'
                      : 'text-[#525252] hover:text-[#1A1A1A]'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>

          {compareMode === 'side-by-side' && (
            <div className="grid grid-cols-2 gap-6">
              <CafmCanvas
                data={activeFrame.raw1}
                size={output.size}
                fovNm={output.fovNm}
                colormap={colormap}
                biasIndex={biasIndex}
                title="Raw Scan 1"
                subtitle="Pre-registration frame"
                defects={output.defects}
                selectedDefectId={null}
                showAnnuli={false}
                r1CoreNm={params.r1CoreNm}
                r2InnerNm={params.r2InnerNm}
                r3OuterNm={params.r3OuterNm}
                compact
                testId="reg-raw-canvas"
              />
              <CafmCanvas
                data={activeFrame.aligned}
                size={output.size}
                fovNm={output.fovNm}
                colormap={colormap}
                biasIndex={biasIndex}
                title="Aligned & Denoised"
                subtitle={`Δx ${activeFrame.drift.cumDxNm.toFixed(2)}, Δy ${activeFrame.drift.cumDyNm.toFixed(2)} nm`}
                defects={output.defects}
                selectedDefectId={output.defects[0]?.id ?? null}
                showAnnuli={true}
                r1CoreNm={params.r1CoreNm}
                r2InnerNm={params.r2InnerNm}
                r3OuterNm={params.r3OuterNm}
                compact
                testId="reg-aligned-canvas"
              />
            </div>
          )}

          {compareMode === 'blink' && (
            <div className="space-y-3 max-w-[420px]">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span
                  className={`px-2 py-0.5 font-mono text-[11px] border ${
                    blinkShowAligned
                      ? 'bg-[#1E3A5F] text-white border-[#1E3A5F]'
                      : 'bg-[#F6EBD8] text-[#6B3F09] border-[#E2C99E]'
                  }`}
                >
                  Showing: {blinkShowAligned ? 'Aligned & Denoised' : 'Raw Scan 1'}
                </span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setBlinkHeld((h) => !h)}
                    className="px-2 py-0.5 text-[11px] font-mono border border-[#C9C6BE] text-[#1A1A1A] hover:border-[#1E3A5F]"
                  >
                    {blinkHeld ? 'Resume (650 ms)' : 'Hold'}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setBlinkHeld(true);
                      setBlinkShowAligned((prev) => !prev);
                    }}
                    className="px-2 py-0.5 text-[11px] font-mono border border-[#C9C6BE] text-[#1A1A1A] hover:border-[#1E3A5F]"
                  >
                    Toggle
                  </button>
                </div>
              </div>
              <CafmCanvas
                data={blinkShowAligned ? activeFrame.aligned : activeFrame.raw1}
                size={output.size}
                fovNm={output.fovNm}
                colormap={colormap}
                biasIndex={biasIndex}
                title={blinkShowAligned ? 'Aligned & Denoised' : 'Raw Scan 1'}
                subtitle={
                  blinkShowAligned
                    ? `Δx ${activeFrame.drift.cumDxNm.toFixed(2)}, Δy ${activeFrame.drift.cumDyNm.toFixed(2)} nm`
                    : 'Pre-registration frame'
                }
                defects={output.defects}
                selectedDefectId={output.defects[0]?.id ?? null}
                showAnnuli={blinkShowAligned}
                r1CoreNm={params.r1CoreNm}
                r2InnerNm={params.r2InnerNm}
                r3OuterNm={params.r3OuterNm}
                compact
                testId="reg-blink-canvas"
              />
            </div>
          )}

          {compareMode === 'difference' && (
            <div className="space-y-2.5 max-w-[420px]">
              <div className="text-[11px] font-mono tabular-nums text-[#525252]">
                RMS residual (Raw₁ − Aligned):{' '}
                <strong className="text-[#1A1A1A] font-medium">{diffData.rms.toFixed(4)}</strong>{' '}
                (norm · robust 1–99% display)
              </div>
              <CafmCanvas
                data={diffData.norm}
                size={output.size}
                fovNm={output.fovNm}
                colormap="inferno"
                biasIndex={biasIndex}
                title="|Raw Scan 1 − Aligned|"
                subtitle={`RMS ${diffData.rms.toFixed(4)} · Δx ${activeFrame.drift.cumDxNm.toFixed(2)}, Δy ${activeFrame.drift.cumDyNm.toFixed(2)} nm`}
                defects={output.defects}
                selectedDefectId={null}
                showAnnuli={false}
                r1CoreNm={params.r1CoreNm}
                r2InnerNm={params.r2InnerNm}
                r3OuterNm={params.r3OuterNm}
                compact
                testId="reg-diff-canvas"
              />
            </div>
          )}

          {compareMode === 'swipe' && (
            <SwipeCompare
              raw1={activeFrame.raw1}
              aligned={activeFrame.aligned}
              size={output.size}
              colormap={colormap}
              splitPct={swipePct}
              onChangeSplitPct={setSwipePct}
            />
          )}

          <figcaption className="fig-caption">
            <strong>Figure 2.</strong> Comparison of unregistered Scan 1 and drift-compensated,
            repeat-averaged output at V_bias ={' '}
            {activeFrame.biasV >= 0 ? '+' : ''}{activeFrame.biasV.toFixed(2)} V.
          </figcaption>
        </figure>
      </div>

      {/* 2D Drift Trajectory (Δx, Δy) Scatter in Chronological Order */}
      <div className="grid grid-cols-1 lg:grid-cols-[360px_1fr] gap-12 items-start pb-10 border-b border-[#E5E5E5]">
        <figure className="m-0">
          <div className="flex items-baseline justify-between mb-2">
            <h3 className="text-[13px] font-medium text-[#1A1A1A]">
              2D Drift Trajectory (Δx, Δy)
            </h3>
            <span className="text-[11px] font-mono tabular-nums text-[#525252]">
              ±{maxAbsDrift.toFixed(1)} nm
            </span>
          </div>
          {(() => {
            const s = 280;
            const pad = 34;
            const inner = s - pad * 2;
            const toX = (dx: number) => pad + ((dx + maxAbsDrift) / (2 * maxAbsDrift)) * inner;
            const toY = (dy: number) => pad + inner - ((dy + maxAbsDrift) / (2 * maxAbsDrift)) * inner;
            const polyPath = chronoFrames
              .map(
                ({ frame }, i) =>
                  `${i === 0 ? 'M' : 'L'} ${toX(frame.drift.cumDxNm)} ${toY(frame.drift.cumDyNm)}`
              )
              .join(' ');
            const first = chronoFrames[0];
            const last = chronoFrames[chronoFrames.length - 1];

            return (
              <svg
                viewBox={`0 0 ${s} ${s}`}
                className="w-full max-w-[340px] h-auto border border-[#E5E5E5] bg-[#FFFFFF]/50 overflow-visible"
                role="img"
                aria-label="2D cumulative drift trajectory scatter plot"
              >
                {/* Symmetric crosshair axes through (0, 0) */}
                <line x1={pad} y1={toY(0)} x2={pad + inner} y2={toY(0)} stroke="#C9C6BE" strokeWidth={0.85} strokeDasharray="3 2.5" />
                <line x1={toX(0)} y1={pad} x2={toX(0)} y2={pad + inner} stroke="#C9C6BE" strokeWidth={0.85} strokeDasharray="3 2.5" />

                {/* Border ticks */}
                <rect x={pad} y={pad} width={inner} height={inner} fill="none" stroke="#1A1A1A" strokeWidth={0.8} />
                {[-maxAbsDrift, 0, maxAbsDrift].map((tv, i) => (
                  <g key={i}>
                    <text x={toX(tv)} y={pad + inner + 14} textAnchor="middle" fontSize="9" fontFamily="IBM Plex Mono, monospace" fill="#525252">
                      {tv === 0 ? '0' : tv.toFixed(1)}
                    </text>
                    <text x={pad - 6} y={toY(tv) + 3} textAnchor="end" fontSize="9" fontFamily="IBM Plex Mono, monospace" fill="#525252">
                      {tv === 0 ? '0' : tv.toFixed(1)}
                    </text>
                  </g>
                ))}
                <text x={pad + inner / 2} y={s - 5} textAnchor="middle" fontSize="9.5" fontFamily="IBM Plex Sans, sans-serif" fill="#525252">
                  Δx (nm)
                </text>
                <text x={11} y={pad + inner / 2} textAnchor="middle" fontSize="9.5" fontFamily="IBM Plex Sans, sans-serif" fill="#525252" transform={`rotate(-90 11 ${pad + inner / 2})`}>
                  Δy (nm)
                </text>

                {/* Connecting chronological polyline */}
                <path d={polyPath} fill="none" stroke="#9E9B93" strokeWidth={1.0} opacity={0.75} />

                {/* Markers */}
                {chronoFrames.map(({ frame, origIdx }, stepIdx) => {
                  const t = chronoFrames.length > 1 ? stepIdx / (chronoFrames.length - 1) : 0;
                  const col = lerpColorHex(t);
                  const cx = toX(frame.drift.cumDxNm);
                  const cy = toY(frame.drift.cumDyNm);
                  const isAct = origIdx === biasIndex;
                  const src = frame.drift.registrationSource;
                  const title = `${frame.biasV >= 0 ? '+' : ''}${frame.biasV.toFixed(2)} V · (Δx=${frame.drift.cumDxNm.toFixed(2)}, Δy=${frame.drift.cumDyNm.toFixed(2)}) nm · ${src}`;

                  return (
                    <g
                      key={origIdx}
                      onClick={() => onChangeBiasIndex(origIdx)}
                      className="cursor-pointer"
                    >
                      <title>{title}</title>
                      {isAct && (
                        <circle cx={cx} cy={cy} r={6.8} fill="none" stroke="#1E3A5F" strokeWidth={1.6} />
                      )}
                      {src === 'topography' ? (
                        <rect
                          x={cx - 3.0}
                          y={cy - 3.0}
                          width={6.0}
                          height={6.0}
                          transform={`rotate(45 ${cx} ${cy})`}
                          fill={col}
                          stroke="#FAF9F6"
                          strokeWidth={0.75}
                        />
                      ) : src === 'interpolated' ? (
                        <circle
                          cx={cx}
                          cy={cy}
                          r={3.0}
                          fill="#FAF9F6"
                          stroke={col}
                          strokeWidth={1.15}
                          strokeDasharray="1.8 1.3"
                        />
                      ) : (
                        <circle
                          cx={cx}
                          cy={cy}
                          r={3.2}
                          fill={col}
                          stroke="#FAF9F6"
                          strokeWidth={0.75}
                        />
                      )}
                    </g>
                  );
                })}

                {/* Start / End labels */}
                {first && (
                  <text
                    x={toX(first.frame.drift.cumDxNm) + 6}
                    y={toY(first.frame.drift.cumDyNm) - 5}
                    fontSize="8.5"
                    fontFamily="IBM Plex Mono, monospace"
                    fontWeight="600"
                    fill="#1D4E89"
                  >
                    Start
                  </text>
                )}
                {last && chronoFrames.length > 1 && (
                  <text
                    x={toX(last.frame.drift.cumDxNm) + 6}
                    y={toY(last.frame.drift.cumDyNm) + 9}
                    fontSize="8.5"
                    fontFamily="IBM Plex Mono, monospace"
                    fontWeight="600"
                    fill="#C4452B"
                  >
                    End
                  </text>
                )}
              </svg>
            );
          })()}
        </figure>

        <div className="space-y-4">
          <div className="kicker text-[10.5px]">Figure 3 · Spatial Drift Path</div>
          <h3 className="font-serif text-lg font-medium text-[#1A1A1A]">
            Chronological Piezo Drift Walk ({output.sweepOrder === 'descending' ? '+V → −V' : '−V → +V'})
          </h3>
          <p className="font-serif text-[14px] text-[#525252] leading-relaxed prose-measure">
            Each marker plots cumulative lateral drift (Δx, Δy) in acquisition order, shaded from the
            start of the sweep (cobalt) through deep teal to the final frame (vermilion). Click any
            marker to jump the frame inspection above to that bias voltage.
          </p>
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-[#525252] pt-1">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-[#1D4E89] inline-block" />
              Current phase-lock
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 bg-[#0F766E] rotate-45 inline-block" />
              Topography lock
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full border border-dashed border-[#B4690E] bg-[#FAF9F6] inline-block" />
              Interpolated gap
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-3 rounded-full border-2 border-[#1E3A5F] inline-block" />
              Active bias
            </span>
          </div>
          <div className="flex items-center gap-2 pt-1 text-[10.5px] font-mono text-[#525252]">
            <span>Start</span>
            <div
              className="h-2 w-36 border border-[#C9C6BE]"
              style={{
                background: 'linear-gradient(to right, rgb(29,78,137), rgb(15,118,110), rgb(196,69,43))',
              }}
            />
            <span>End</span>
          </div>
        </div>
      </div>

      {/* Registration Telemetry Booktabs Table */}
      <div>
        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
          <div>
            <p className="kicker text-[10.5px]">Table 1</p>
            <h2 className="font-serif text-xl font-medium text-[#1A1A1A] mt-0.5">
              Per-Voltage Registration Log
            </h2>
          </div>
          <span className="text-xs font-mono text-[#525252]">
            {output.biasCount} bias points ·{' '}
            {output.sweepOrder === 'ascending' ? 'Reverse (−V → +V)' : 'Forward (+V → −V)'} · Click row to inspect
          </span>
        </div>
        <div className="max-h-72 overflow-y-auto">
          <table className="booktabs">
            <thead className="sticky top-0 bg-[#FAF9F6]">
              <tr>
                <th className="num">Bias (V)</th>
                <th className="num">Intra Δx (nm)</th>
                <th className="num">Intra Δy (nm)</th>
                <th className="num">Cum. Δx (nm)</th>
                <th className="num">Cum. Δy (nm)</th>
                <th className="num">Confidence</th>
                <th>Mode</th>
              </tr>
            </thead>
            <tbody>
              {output.frames.map((f, idx) => (
                <tr
                  key={f.biasV}
                  onClick={() => onChangeBiasIndex(idx)}
                  className={`cursor-pointer transition-colors ${
                    idx === biasIndex ? 'bg-[#EDF1F6]/80 font-medium' : 'hover:bg-[#F3F1EC]/60'
                  }`}
                >
                  <td className="num">
                    {f.biasV >= 0 ? '+' : ''}{f.biasV.toFixed(2)}
                  </td>
                  <td className="num text-[#525252]">{f.drift.intraDxNm.toFixed(2)}</td>
                  <td className="num text-[#525252]">{f.drift.intraDyNm.toFixed(2)}</td>
                  <td className="num">{f.drift.cumDxNm.toFixed(2)}</td>
                  <td className="num">{f.drift.cumDyNm.toFixed(2)}</td>
                  <td className="num text-[#525252]">{f.drift.interConfidence.toFixed(3)}</td>
                  <td>
                    {f.drift.registrationSource === 'topography' ? (
                      <span className="text-[#0F766E] font-medium">Topo-locked</span>
                    ) : f.drift.interpolated ? (
                      <span className="text-[#B4690E]">Interpolated gap</span>
                    ) : (
                      <span className="text-[#1D4E89] font-medium">Phase-locked</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
