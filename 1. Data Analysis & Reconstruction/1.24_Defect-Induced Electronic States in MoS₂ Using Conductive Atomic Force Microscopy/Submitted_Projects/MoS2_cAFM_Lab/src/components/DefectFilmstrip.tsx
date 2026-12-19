import React, { useEffect, useMemo, useRef, useState } from 'react';
import type {
  AlignedBiasFrame,
  ColormapName,
  DefectTrack,
  PipelineParams,
} from '../pipeline/types';
import { getColormapLUT } from '../utils/colormaps';

interface DefectFilmstripProps {
  frames: AlignedBiasFrame[];
  defect: DefectTrack;
  fovNm: number;
  params: PipelineParams;
  colormap: ColormapName;
  currentUnit: 'nA' | 'norm';
  biasIndex: number;
  onSelectBiasIndex: (idx: number) => void;
  showAnnuli: boolean;
}

const PATCH_PX = 48;

function sampleBilinearClamped(
  plane: Float32Array,
  size: number,
  x: number,
  y: number
): number {
  const last = size - 1;
  const sx = x < 0 ? 0 : x > last ? last : x;
  const sy = y < 0 ? 0 : y > last ? last : y;
  const x0 = Math.min(last - 1, Math.floor(sx));
  const y0 = Math.min(last - 1, Math.floor(sy));
  const fx = sx - x0;
  const fy = sy - y0;
  const r0 = y0 * size;
  const r1 = (y0 + 1) * size;
  const top = plane[r0 + x0] * (1 - fx) + plane[r0 + x0 + 1] * fx;
  const bot = plane[r1 + x0] * (1 - fx) + plane[r1 + x0 + 1] * fx;
  return top * (1 - fy) + bot * fy;
}

interface PatchTileProps {
  patch: Float32Array;
  vMin: number;
  vMax: number;
  colormap: ColormapName;
  biasV: number;
  isActive: boolean;
  reliable: boolean;
  localSaturated: boolean;
  interpolated: boolean;
  showCoreRing: boolean;
  coreRadiusFrac: number;
  tooltip: string;
  onClick: () => void;
}

const PatchTile = React.memo(function PatchTile({
  patch,
  vMin,
  vMax,
  colormap,
  biasV,
  isActive,
  reliable,
  localSaturated,
  interpolated,
  showCoreRing,
  coreRadiusFrac,
  tooltip,
  onClick,
}: PatchTileProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const lut = getColormapLUT(colormap);
    const imgData = ctx.createImageData(PATCH_PX, PATCH_PX);
    const px = imgData.data;
    const span = vMax - vMin > 1e-6 ? vMax - vMin : 1;

    for (let i = 0; i < patch.length; i++) {
      const t = Math.max(0, Math.min(1, (patch[i] - vMin) / span));
      const cIdx = Math.round(t * 255) * 3;
      const o = i * 4;
      px[o] = lut[cIdx];
      px[o + 1] = lut[cIdx + 1];
      px[o + 2] = lut[cIdx + 2];
      px[o + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
  }, [patch, vMin, vMax, colormap]);

  const borderClass = localSaturated
    ? 'border border-dashed border-[#C4452B]'
    : reliable
      ? 'border border-solid border-[#1D4E89]/65'
      : 'border border-dashed border-[#B4690E]/85 opacity-85 hover:opacity-100';

  const activeClass = isActive
    ? 'ring-2 ring-[#1E3A5F] ring-offset-1 ring-offset-[#FAF9F6] opacity-100'
    : '';

  const formattedV = `${biasV > 0 ? '+' : ''}${biasV.toFixed(1)} V`;

  return (
    <button
      type="button"
      onClick={onClick}
      title={tooltip}
      className="group flex flex-col items-stretch text-left focus-visible:outline-offset-2"
    >
      <div
        className={`relative w-full aspect-square bg-[#141414] overflow-hidden transition-opacity ${borderClass} ${activeClass}`}
      >
        <canvas
          ref={canvasRef}
          width={PATCH_PX}
          height={PATCH_PX}
          className="w-full h-full block"
        />

        {showCoreRing && (
          <svg
            viewBox="0 0 100 100"
            className="absolute inset-0 w-full h-full pointer-events-none"
            aria-hidden="true"
          >
            <circle
              cx={50}
              cy={50}
              r={Math.min(46, Math.max(4, coreRadiusFrac * 50))}
              fill="none"
              stroke={localSaturated ? '#FCA5A5' : reliable ? '#5EEAD4' : '#FDE68A'}
              strokeWidth={1.6}
              strokeDasharray={reliable ? undefined : '3 2.5'}
              opacity={0.85}
            />
            <line x1={46} y1={50} x2={54} y2={50} stroke="#FFFFFF" strokeWidth={1.1} opacity={0.75} />
            <line x1={50} y1={46} x2={50} y2={54} stroke="#FFFFFF" strokeWidth={1.1} opacity={0.75} />
          </svg>
        )}

        {localSaturated && (
          <span className="absolute top-0.5 right-0.5 bg-[#C4452B] text-white font-mono text-[8px] leading-none px-1 py-0.5 tracking-tight">
            SAT
          </span>
        )}
        {interpolated && (
          <span
            className="absolute bottom-0.5 left-0.5 bg-[#1A1A1A]/75 text-[#F6EBD8] font-mono text-[7.5px] leading-none px-1 py-0.5"
            title="Interpolated drift registration"
          >
            interp
          </span>
        )}
      </div>

      <span
        className={`mt-1 text-center font-mono tabular-nums text-[10px] leading-tight ${
          isActive
            ? 'text-[#1E3A5F] font-semibold'
            : localSaturated
              ? 'text-[#C4452B]'
              : reliable
                ? 'text-[#1A1A1A]'
                : 'text-[#6E6E6E]'
        }`}
      >
        {formattedV}
      </span>
    </button>
  );
});

export const DefectFilmstrip = React.memo(function DefectFilmstrip({
  frames,
  defect,
  fovNm,
  params,
  colormap,
  currentUnit,
  biasIndex,
  onSelectBiasIndex,
  showAnnuli,
}: DefectFilmstripProps) {
  const [normMode, setNormMode] = useState<'per-frame' | 'shared'>('per-frame');
  const [showCoreRing, setShowCoreRing] = useState<boolean>(showAnnuli);

  useEffect(() => {
    setShowCoreRing(showAnnuli);
  }, [showAnnuli]);

  const halfNm = Math.max(params.r3OuterNm * 1.15, fovNm * 0.12);
  const coreRadiusFrac = params.r1CoreNm / Math.max(halfNm, 1e-6);

  const extracted = useMemo(() => {
    const order = frames
      .map((frame, origIdx) => ({ frame, origIdx }))
      .sort((a, b) => a.frame.biasV - b.frame.biasV);

    const tiles: Array<{
      origIdx: number;
      biasV: number;
      patch: Float32Array;
      min: number;
      max: number;
      reliable: boolean;
      localSaturated: boolean;
      interpolated: boolean;
      iDiff: number;
      cnr: number;
    }> = [];

    const allVals: number[] = [];

    for (const { frame, origIdx } of order) {
      const size = frame.size;
      const nmPerPx = fovNm / size;
      const halfPx = halfNm / nmPerPx;
      const trackPt = defect.track[origIdx];
      const specPt = defect.spectrum[origIdx];
      const cx = trackPt ? trackPt.xPx : defect.masterXPx;
      const cy = trackPt ? trackPt.yPx : defect.masterYPx;
      const plane = frame.physicalAlignedNa ?? frame.aligned;

      const patch = new Float32Array(PATCH_PX * PATCH_PX);
      let mn = Infinity;
      let mx = -Infinity;
      const step = (2 * halfPx) / Math.max(1, PATCH_PX - 1);
      const x0 = cx - halfPx;
      const y0 = cy - halfPx;

      for (let py = 0; py < PATCH_PX; py++) {
        const sy = y0 + py * step;
        const row = py * PATCH_PX;
        for (let px = 0; px < PATCH_PX; px++) {
          const sx = x0 + px * step;
          const v = size >= 2 ? sampleBilinearClamped(plane, size, sx, sy) : plane[0] ?? 0;
          patch[row + px] = v;
          if (v < mn) mn = v;
          if (v > mx) mx = v;
        }
      }

      // Subsample every 4th pixel for fast robust shared-stack percentile bounds
      for (let i = 0; i < patch.length; i += 4) {
        allVals.push(patch[i]);
      }

      tiles.push({
        origIdx,
        biasV: frame.biasV,
        patch,
        min: Number.isFinite(mn) ? mn : 0,
        max: Number.isFinite(mx) ? mx : 1,
        reliable: specPt ? specPt.reliable : true,
        localSaturated: Boolean(specPt?.localSaturated),
        interpolated: frame.drift.interpolated,
        iDiff: specPt ? specPt.iDiff : 0,
        cnr: specPt ? specPt.cnr : 0,
      });
    }

    let sharedMin = 0;
    let sharedMax = 1;
    if (allVals.length > 0) {
      allVals.sort((a, b) => a - b);
      sharedMin = allVals[Math.floor(allVals.length * 0.01)];
      sharedMax = allVals[Math.floor(allVals.length * 0.99)];
      if (sharedMax - sharedMin < 1e-6) {
        sharedMin = allVals[0];
        sharedMax = allVals[allVals.length - 1];
      }
    }

    return { tiles, sharedMin, sharedMax };
  }, [frames, defect, fovNm, halfNm]);

  if (extracted.tiles.length === 0) return null;

  return (
    <figure className="m-0 pt-6 border-t border-[#E5E5E5]">
      <div className="flex flex-wrap items-baseline justify-between gap-3 mb-3">
        <div>
          <h2 className="font-serif text-lg font-medium text-[#1A1A1A]">
            Bias-Series Defect Cutout Montage · {defect.label}
          </h2>
          <p className="text-[11px] font-mono tabular-nums text-[#525252] mt-0.5">
            {(2 * halfNm).toFixed(1)} × {(2 * halfNm).toFixed(1)} nm² window ·{' '}
            {extracted.tiles.length} biases sorted ascending · Click any tile to jump frame
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div
            className="inline-flex items-center border border-[#C9C6BE] divide-x divide-[#C9C6BE]"
            role="group"
            aria-label="Montage contrast normalization"
          >
            <button
              type="button"
              onClick={() => setNormMode('per-frame')}
              className={`px-2 py-1 text-[11px] transition-colors whitespace-nowrap ${
                normMode === 'per-frame'
                  ? 'bg-[#1E3A5F] text-white font-medium'
                  : 'text-[#525252] hover:text-[#1A1A1A]'
              }`}
            >
              Per-frame
            </button>
            <button
              type="button"
              onClick={() => setNormMode('shared')}
              className={`px-2 py-1 text-[11px] transition-colors whitespace-nowrap ${
                normMode === 'shared'
                  ? 'bg-[#1E3A5F] text-white font-medium'
                  : 'text-[#525252] hover:text-[#1A1A1A]'
              }`}
            >
              Shared stack
            </button>
          </div>

          <button
            type="button"
            onClick={() => setShowCoreRing((s) => !s)}
            className={`px-2 py-1 text-[11px] border transition-colors whitespace-nowrap ${
              showCoreRing
                ? 'bg-[#1A1A1A] text-white border-[#1A1A1A]'
                : 'text-[#525252] border-[#C9C6BE] hover:text-[#1A1A1A]'
            }`}
          >
            r₁ ring: {showCoreRing ? 'On' : 'Off'}
          </button>
        </div>
      </div>

      <div className="grid grid-cols-5 sm:grid-cols-7 md:grid-cols-9 xl:grid-cols-11 gap-2">
        {extracted.tiles.map((tile) => {
          const status = tile.localSaturated
            ? 'Locally saturated (±20 nA)'
            : tile.reliable
              ? 'Reliable'
              : 'Low CNR';
          const vStr = `${tile.biasV > 0 ? '+' : ''}${tile.biasV.toFixed(2)} V`;
          const tooltip = `${vStr} | I_diff = ${tile.iDiff >= 0 ? '+' : ''}${tile.iDiff.toFixed(3)} ${currentUnit} | CNR = ${tile.cnr.toFixed(2)} | ${status}${tile.interpolated ? ' | Interpolated drift' : ''}`;
          return (
            <PatchTile
              key={tile.origIdx}
              patch={tile.patch}
              vMin={normMode === 'shared' ? extracted.sharedMin : tile.min}
              vMax={normMode === 'shared' ? extracted.sharedMax : tile.max}
              colormap={colormap}
              biasV={tile.biasV}
              isActive={tile.origIdx === biasIndex}
              reliable={tile.reliable}
              localSaturated={tile.localSaturated}
              interpolated={tile.interpolated}
              showCoreRing={showCoreRing}
              coreRadiusFrac={coreRadiusFrac}
              tooltip={tooltip}
              onClick={() => onSelectBiasIndex(tile.origIdx)}
            />
          );
        })}
      </div>

      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 mt-2.5 text-[10.5px] text-[#525252] font-sans">
        <span className="inline-flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 inline-block border border-[#1D4E89]" />
          Reliable
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 inline-block border border-dashed border-[#B4690E]" />
          Low CNR
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 inline-block border border-dashed border-[#C4452B]" />
          Local saturation (<span className="font-mono text-[9.5px]">SAT</span>)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="px-1 bg-[#1A1A1A]/80 text-[#F6EBD8] font-mono text-[8.5px]">interp</span>
          Interpolated registration
        </span>
      </div>

      <figcaption className="fig-caption">
        <strong>Figure 3.</strong> Zoomed-in local patch sequence centered on the tracked trajectory of{' '}
        {defect.label}. Toggle <em>Per-frame</em> contrast to inspect weak in-gap states, or{' '}
        <em>Shared stack</em> contrast (1st–99th percentile) to compare true relative contrast across the
        bandgap.
      </figcaption>
    </figure>
  );
});
