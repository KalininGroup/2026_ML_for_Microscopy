import React, { useEffect, useMemo, useRef, useState } from 'react';
import { computeRadialProfileMap } from '../pipeline/radial';
import type {
  AlignedBiasFrame,
  ColormapName,
  DefectTrack,
  PipelineParams,
} from '../pipeline/types';
import { getColormapCssGradient, getColormapLUT } from '../utils/colormaps';
import { exportCanvasElement } from '../utils/export';

interface RadialProfileHeatmapProps {
  frames: AlignedBiasFrame[];
  defects: DefectTrack[];
  defect: DefectTrack;
  fovNm: number;
  params: PipelineParams;
  colormap: ColormapName;
  activeBiasV: number;
  onSelectBiasV: (biasV: number) => void;
  figureLabel?: string;
}

const NUM_RADIAL_BINS = 32;

export const RadialProfileHeatmap = React.memo(function RadialProfileHeatmap({
  frames,
  defects,
  defect,
  fovNm,
  params,
  colormap,
  activeBiasV,
  onSelectBiasV,
  figureLabel = 'Figure 4.',
}: RadialProfileHeatmapProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [subtractBg, setSubtractBg] = useState(false);
  const [isScrubbing, setIsScrubbing] = useState(false);
  const [hover, setHover] = useState<{ biasV: number; radiusNm: number; val: number | null } | null>(
    null
  );

  const maxRadiusNm = Math.min(fovNm * 0.65, Math.max(params.r3OuterNm * 1.35, 3.0));

  const profile = useMemo(
    () =>
      computeRadialProfileMap(frames, defect, fovNm, maxRadiusNm, NUM_RADIAL_BINS, {
        otherDefects: defects,
        excludeRadiusNm: params.r1CoreNm,
        subtractBg,
        bgInnerNm: params.r2InnerNm,
        bgOuterNm: params.r3OuterNm,
      }),
    [frames, defects, defect, fovNm, maxRadiusNm, params.r1CoreNm, params.r2InnerNm, params.r3OuterNm, subtractBg]
  );

  const nBiases = profile.biasesV.length;
  const nBins = profile.radiiNm.length;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || nBiases === 0 || nBins === 0) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const lut = getColormapLUT(colormap);
    const imgData = ctx.createImageData(nBiases, nBins);
    const px = imgData.data;
    const span = profile.maxVal - profile.minVal > 1e-9 ? profile.maxVal - profile.minVal : 1;

    for (let vi = 0; vi < nBiases; vi++) {
      for (let ri = 0; ri < nBins; ri++) {
        // Flip y so r = 0 sits at bottom and r = maxRadiusNm sits at top
        const cy = nBins - 1 - ri;
        const o = (cy * nBiases + vi) * 4;
        const val = profile.matrix[vi * nBins + ri];
        if (!Number.isFinite(val)) {
          px[o] = 232;
          px[o + 1] = 229;
          px[o + 2] = 222;
          px[o + 3] = 255;
          continue;
        }
        const t = Math.max(0, Math.min(1, (val - profile.minVal) / span));
        const cIdx = Math.round(t * 255) * 3;
        px[o] = lut[cIdx];
        px[o + 1] = lut[cIdx + 1];
        px[o + 2] = lut[cIdx + 2];
        px[o + 3] = 255;
      }
    }

    ctx.putImageData(imgData, 0, 0);
  }, [profile, nBiases, nBins, colormap]);

  const minV = profile.biasesV[0] ?? -2.0;
  const maxV = profile.biasesV[nBiases - 1] ?? 2.0;
  const spanV = Math.max(maxV - minV, 1e-4);

  const activeColIdx = useMemo(() => {
    let best = 0;
    let bestD = Infinity;
    for (let i = 0; i < nBiases; i++) {
      const d = Math.abs(profile.biasesV[i] - activeBiasV);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    return best;
  }, [profile.biasesV, nBiases, activeBiasV]);

  const xTicks = useMemo(() => {
    const candidates = [-2.0, -1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5, 2.0];
    const inRange = candidates.filter((t) => t >= minV - 1e-3 && t <= maxV + 1e-3);
    if (inRange.length >= 2) return inRange;
    return [minV, (minV + maxV) / 2, maxV];
  }, [minV, maxV]);

  const yTicks = useMemo(() => {
    const count = 4;
    return Array.from({ length: count + 1 }, (_, i) => (i / count) * maxRadiusNm);
  }, [maxRadiusNm]);

  const pointerToCell = (e: React.PointerEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = Math.max(0, Math.min(0.9999, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const relY = Math.max(0, Math.min(0.9999, (e.clientY - rect.top) / Math.max(1, rect.height)));
    const vi = Math.min(nBiases - 1, Math.floor(relX * nBiases));
    const ri = Math.min(nBins - 1, Math.floor((1 - relY) * nBins));
    const raw = profile.matrix[vi * nBins + ri];
    return {
      vi,
      biasV: profile.biasesV[vi],
      radiusNm: profile.radiiNm[ri],
      val: Number.isFinite(raw) ? raw : null,
    };
  };

  const rToTopPct = (rNm: number) => `${Math.max(0, Math.min(100, (1 - rNm / maxRadiusNm) * 100))}%`;
  const vToLeftPct = (v: number) => `${Math.max(0, Math.min(100, ((v - minV) / spanV) * 100))}%`;
  const activeLeftPct = nBiases > 0 ? `${((activeColIdx + 0.5) / nBiases) * 100}%` : '0%';

  const handleExportPng = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const modeTag = subtractBg ? 'deltaI' : 'I';
    exportCanvasElement(canvas, `mos2_${defect.id}_radial_${modeTag}.png`, {
      title: `${subtractBg ? 'Background-Subtracted ΔI(r, V)' : 'Radial Profile I(r, V)'} · ${defect.label}`,
      subtitle: `Bias ${minV.toFixed(1)} to ${maxV.toFixed(1)} V · r = 0–${maxRadiusNm.toFixed(1)} nm · r₁=${params.r1CoreNm.toFixed(1)}, r₂=${params.r2InnerNm.toFixed(1)}, r₃=${params.r3OuterNm.toFixed(1)} nm`,
      targetWidth: 960,
    });
  };

  if (nBiases === 0) return null;

  const qtyLabel = subtractBg ? 'ΔI' : 'I';
  const rings = [
    { label: 'r₁', rNm: params.r1CoreNm, color: '#1D4E89', textColor: '#1E3A5F' },
    { label: 'r₂', rNm: params.r2InnerNm, color: '#B4690E', textColor: '#8A510B' },
    { label: 'r₃', rNm: params.r3OuterNm, color: '#B4690E', textColor: '#8A510B' },
  ].filter((ring) => ring.rNm <= maxRadiusNm);

  return (
    <figure className="m-0 flex flex-col">
      <div className="flex flex-wrap items-baseline justify-between gap-3 mb-2.5">
        <div>
          <h3 className="text-[13px] font-medium text-[#1A1A1A]">
            Azimuthal Radial Profile {subtractBg ? 'ΔI(r, V) = I(r, V) − μ(r₂..r₃)' : 'I(r, V)'} ·{' '}
            {defect.label}
          </h3>
          <p className="text-[11px] font-mono tabular-nums text-[#525252] mt-0.5">
            {hover ? (
              <>
                V = {hover.biasV >= 0 ? '+' : ''}
                {hover.biasV.toFixed(2)} V · r = {hover.radiusNm.toFixed(2)} nm · {qtyLabel} ={' '}
                <span className="text-[#1A1A1A] font-medium">
                  {hover.val !== null
                    ? `${hover.val >= 0 && subtractBg ? '+' : ''}${hover.val.toFixed(3)} ${profile.unit}`
                    : 'out of bounds'}
                </span>
              </>
            ) : (
              <>
                {nBins} radial bins (0–{maxRadiusNm.toFixed(1)} nm) · Active:{' '}
                {activeBiasV >= 0 ? '+' : ''}
                {activeBiasV.toFixed(2)} V · Click or drag to scrub bias
              </>
            )}
          </p>
        </div>

        <div className="flex items-center gap-2">
          <div
            className="inline-flex items-center border border-[#C9C6BE] divide-x divide-[#C9C6BE]"
            role="group"
            aria-label="Radial profile normalization"
          >
            <button
              type="button"
              onClick={() => setSubtractBg(false)}
              className={`px-2 py-0.5 text-[10.5px] font-mono transition-colors whitespace-nowrap ${
                !subtractBg
                  ? 'bg-[#1E3A5F] text-white font-medium'
                  : 'text-[#525252] hover:text-[#1A1A1A]'
              }`}
            >
              I(r, V)
            </button>
            <button
              type="button"
              onClick={() => setSubtractBg(true)}
              className={`px-2 py-0.5 text-[10.5px] font-mono transition-colors whitespace-nowrap ${
                subtractBg
                  ? 'bg-[#1E3A5F] text-white font-medium'
                  : 'text-[#525252] hover:text-[#1A1A1A]'
              }`}
            >
              ΔI(r, V)
            </button>
          </div>
          <button
            type="button"
            onClick={handleExportPng}
            className="px-1.5 py-0.5 text-[10px] font-mono text-[#525252] border border-[#C9C6BE] hover:border-[#1A1A1A] hover:text-[#1A1A1A] transition-colors"
            title="Download radial heatmap as PNG"
          >
            PNG
          </button>
        </div>
      </div>

      <div className="flex items-stretch gap-2.5">
        {/* Y-axis ticks */}
        <div className="relative w-11 shrink-0 text-[10px] font-mono tabular-nums text-[#525252] select-none">
          {yTicks.map((r, i) => (
            <span
              key={i}
              style={{ top: rToTopPct(r) }}
              className="absolute right-0 -translate-y-1/2"
            >
              {r.toFixed(maxRadiusNm < 10 ? 1 : 0)}
            </span>
          ))}
          <span className="absolute -left-3.5 top-1/2 -translate-y-1/2 -rotate-90 text-[10px] font-sans text-[#525252] whitespace-nowrap">
            r (nm)
          </span>
        </div>

        {/* Heatmap stage */}
        <div className="flex-1 min-w-0">
          <div
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              setIsScrubbing(true);
              const cell = pointerToCell(e);
              setHover({ biasV: cell.biasV, radiusNm: cell.radiusNm, val: cell.val });
              onSelectBiasV(cell.biasV);
            }}
            onPointerMove={(e) => {
              const cell = pointerToCell(e);
              setHover({ biasV: cell.biasV, radiusNm: cell.radiusNm, val: cell.val });
              if (isScrubbing) onSelectBiasV(cell.biasV);
            }}
            onPointerUp={() => setIsScrubbing(false)}
            onPointerCancel={() => setIsScrubbing(false)}
            onPointerLeave={() => {
              setIsScrubbing(false);
              setHover(null);
            }}
            className="relative w-full h-[210px] border border-[#1A1A1A]/75 bg-[#E8E5DE] overflow-hidden select-none cursor-crosshair touch-none"
          >
            <canvas
              ref={canvasRef}
              width={nBiases}
              height={nBins}
              className="w-full h-full block [image-rendering:pixelated]"
            />

            {/* Annulus radius dashed lines (r1, r2, r3) */}
            {rings.map((ring) => (
              <div
                key={ring.label}
                style={{ top: rToTopPct(ring.rNm) }}
                className="absolute inset-x-0 pointer-events-none"
              >
                <div
                  className="w-full border-t-[1.5px] border-dashed"
                  style={{
                    borderColor: ring.color,
                    boxShadow: '0 0 0 0.75px rgba(250,249,246,0.55)',
                  }}
                />
                <span
                  className="absolute right-1.5 -top-4 px-1 py-0 text-[9.5px] font-mono font-semibold bg-[#FAF9F6]/90 border border-[#C9C6BE]/80 leading-tight"
                  style={{ color: ring.textColor }}
                >
                  {ring.label} = {ring.rNm.toFixed(1)}
                </span>
              </div>
            ))}

            {/* Vertical active-bias hairline */}
            <div
              style={{ left: activeLeftPct }}
              className="absolute inset-y-0 w-[1.5px] -translate-x-1/2 bg-[#FAF9F6] shadow-[0_0_0_1px_rgba(26,26,26,0.85)] pointer-events-none"
            />
          </div>

          {/* X-axis ticks */}
          <div className="relative h-4 mt-1 text-[10px] font-mono tabular-nums text-[#525252] select-none">
            {xTicks.map((v, i) => (
              <span
                key={i}
                style={{ left: vToLeftPct(v) }}
                className="absolute -translate-x-1/2"
              >
                {v > 0 ? `+${v.toFixed(1)}` : v.toFixed(1)}
              </span>
            ))}
          </div>
          <div className="text-center text-[10px] font-sans text-[#525252] mt-0.5">
            Sample Bias V (V)
          </div>
        </div>

        {/* Colorbar legend */}
        <div className="flex flex-col justify-between items-start w-14 shrink-0 pb-5 pl-0.5">
          <span className="text-[9.5px] font-mono tabular-nums text-[#525252]">
            {profile.maxVal.toFixed(2)}
          </span>
          <div className="flex items-center gap-1.5 flex-1 my-1">
            <div
              className="w-2.5 h-full border border-[#1A1A1A]/60"
              style={{ background: getColormapCssGradient(colormap) }}
            />
            <span className="text-[9.5px] font-mono text-[#6E6E6E]">
              {qtyLabel} ({profile.unit})
            </span>
          </div>
          <span className="text-[9.5px] font-mono tabular-nums text-[#525252]">
            {profile.minVal.toFixed(2)}
          </span>
        </div>
      </div>

      <figcaption className="fig-caption">
        <strong>{figureLabel}</strong> Azimuthally averaged radial profile around {defect.label}{' '}
        (respecting shifted overlap bounds and excluding neighboring defect cores). Dashed horizontal
        lines mark the active core aperture (r₁, cobalt) and local background annulus (r₂–r₃, ochre) to
        verify halo containment across bias.
      </figcaption>
    </figure>
  );
});
