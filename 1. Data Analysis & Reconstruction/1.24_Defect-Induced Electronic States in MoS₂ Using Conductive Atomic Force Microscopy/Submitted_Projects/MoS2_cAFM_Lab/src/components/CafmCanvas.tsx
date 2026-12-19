import React, { useEffect, useRef, useState } from 'react';
import type { ColormapName, DefectTrack } from '../pipeline/types';
import { getColormapCssGradient, getColormapLUT } from '../utils/colormaps';
import { exportCanvasElement } from '../utils/export';

interface CafmCanvasProps {
  data: Float32Array;
  size: number;
  fovNm: number;
  colormap: ColormapName;
  biasIndex: number;
  title: string;
  subtitle: string;
  defects: DefectTrack[];
  selectedDefectId: string | null;
  onSelectDefect?: (id: string) => void;
  showAnnuli: boolean;
  r1CoreNm: number;
  r2InnerNm: number;
  r3OuterNm: number;
  probeMode?: boolean;
  onAddManualProbe?: (xNm: number, yNm: number) => void;
  compact?: boolean;
  testId?: string;
}

function getAxisTicksNm(fovNm: number): number[] {
  if (fovNm <= 12) return [0, 2, 4, 6, 8, 10].filter((t) => t <= fovNm + 1e-6);
  if (fovNm <= 25) return [0, 5, 10, 15, 20, 25].filter((t) => t <= fovNm + 1e-6);
  if (fovNm <= 60) return [0, 10, 20, 30, 40, 50, 60].filter((t) => t <= fovNm + 1e-6);
  return [0, 20, 40, 60, 80].filter((t) => t <= fovNm + 1e-6);
}

export function CafmCanvas({
  data,
  size,
  fovNm,
  colormap,
  biasIndex,
  title,
  subtitle,
  defects,
  selectedDefectId,
  onSelectDefect,
  showAnnuli,
  r1CoreNm,
  r2InnerNm,
  r3OuterNm,
  probeMode = false,
  onAddManualProbe,
  compact = false,
  testId = 'cafm-canvas',
}: CafmCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [hoverInfo, setHoverInfo] = useState<{ xNm: number; yNm: number; val: number } | null>(null);
  const ticksNm = getAxisTicksNm(fovNm);
  const svgUnit = fovNm / 85;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !data || data.length === 0) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const lut = getColormapLUT(colormap);
    const imgData = ctx.createImageData(size, size);
    const px = imgData.data;

    let mn = Infinity;
    let mx = -Infinity;
    for (let i = 0; i < data.length; i++) {
      if (data[i] < mn) mn = data[i];
      if (data[i] > mx) mx = data[i];
    }
    const span = mx - mn > 1e-5 ? mx - mn : 1;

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
  }, [data, size, colormap]);

  const getPointerCoords = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const relY = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    const xNm = relX * fovNm;
    const yNm = relY * fovNm;
    const ix = Math.min(size - 1, Math.floor(relX * size));
    const iy = Math.min(size - 1, Math.floor(relY * size));
    const val = data[iy * size + ix] ?? 0;
    return { xNm, yNm, val };
  };

  const handleStageClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const { xNm, yNm } = getPointerCoords(e);
    if (probeMode && onAddManualProbe) {
      onAddManualProbe(Number(xNm.toFixed(1)), Number(yNm.toFixed(1)));
      return;
    }
    if (onSelectDefect && defects.length > 0) {
      let nearestId: string | null = null;
      let nearestDist = fovNm * 0.11;
      for (const d of defects) {
        const pt = d.track[biasIndex];
        const cx = pt ? pt.xNm : d.masterXNm;
        const cy = pt ? pt.yNm : d.masterYNm;
        const dist = Math.hypot(cx - xNm, cy - yNm);
        if (dist < nearestDist) {
          nearestDist = dist;
          nearestId = d.id;
        }
      }
      if (nearestId) onSelectDefect(nearestId);
    }
  };

  const toPct = (nm: number) => `${(nm / fovNm) * 100}%`;

  return (
    <div className="flex flex-col">
      {/* Header strip — fixed structure so hovering never shifts layout */}
      <div className="mb-2.5 flex items-start justify-between gap-2 min-w-0">
        <div className="min-w-0">
          <h3 className="text-[13px] font-medium text-[#1A1A1A] truncate">{title}</h3>
          <p className="text-[11px] text-[#525252] font-mono tabular-nums truncate mt-0.5">{subtitle}</p>
        </div>
        {!compact && (
          <button
            type="button"
            onClick={() => {
              if (!canvasRef.current) return;
              const slug = title.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '');
              exportCanvasElement(canvasRef.current, `${slug || 'cafm_scan'}.png`, {
                title,
                subtitle,
              });
            }}
            className="shrink-0 mt-0.5 px-1.5 py-0.5 text-[10px] font-mono text-[#525252] border border-[#C9C6BE] hover:border-[#1A1A1A] hover:text-[#1A1A1A] transition-colors"
            title="Download scan as PNG"
          >
            PNG
          </button>
        )}
      </div>

      {/* Calibrated spatial plot frame */}
      <div className="flex flex-col">
        <div className="flex items-stretch gap-2.5">
          {/* Y-axis ticks */}
          {!compact && (
            <div className="relative w-7 shrink-0 text-[10.5px] font-mono tabular-nums text-[#525252] select-none">
              {ticksNm.map((t) => (
                <span
                  key={t}
                  style={{ top: toPct(t) }}
                  className="absolute right-0 -translate-y-1/2"
                >
                  {t}
                </span>
              ))}
              <span className="absolute -left-3 top-1/2 -translate-y-1/2 -rotate-90 text-[10px] font-mono text-[#6E6E6E] whitespace-nowrap">
                y (nm)
              </span>
            </div>
          )}

          {/* Square scan image */}
          <div className="flex-1 min-w-0">
            <div
              data-testid={testId}
              onMouseMove={(e) => setHoverInfo(getPointerCoords(e))}
              onMouseLeave={() => setHoverInfo(null)}
              onClick={handleStageClick}
              className="relative w-full aspect-square bg-[#141414] border border-[#1A1A1A]/75 overflow-hidden select-none cursor-crosshair"
            >
              <canvas
                ref={canvasRef}
                width={size}
                height={size}
                className="w-full h-full block [image-rendering:pixelated]"
              />

              {/* Vector overlay for tracked defects and concentric annuli */}
              <svg
                viewBox={`0 0 ${fovNm} ${fovNm}`}
                className="absolute inset-0 w-full h-full pointer-events-none"
              >
                {defects.map((defect) => {
                  const pt = defect.track[biasIndex];
                  const spec = defect.spectrum[biasIndex];
                  const cx = pt ? pt.xNm : defect.masterXNm;
                  const cy = pt ? pt.yNm : defect.masterYNm;
                  const isSelected = defect.id === selectedDefectId;
                  const reliable = spec ? spec.reliable : true;
                  const strokeColor = isSelected ? '#5EEAD4' : '#FFFFFF';

                  const crossLen = 1.6 * svgUnit;
                  const badgeW = (defect.isManualProbe ? 9.5 : 7.4) * svgUnit;
                  const badgeH = 4.6 * svgUnit;
                  const padEdge = 0.8 * svgUnit;
                  const badgeX = Math.max(
                    padEdge,
                    Math.min(fovNm - badgeW - padEdge, cx + 2.2 * svgUnit)
                  );
                  const badgeY = Math.max(
                    padEdge,
                    Math.min(fovNm - badgeH - padEdge, cy - 5.2 * svgUnit)
                  );

                  return (
                    <g key={defect.id}>
                      {showAnnuli && (
                        <>
                          {/* Core aperture r1 */}
                          <circle
                            cx={cx}
                            cy={cy}
                            r={r1CoreNm}
                            fill="none"
                            stroke={strokeColor}
                            strokeWidth={(isSelected ? 0.65 : 0.4) * svgUnit}
                            strokeDasharray={reliable ? undefined : `${1.4 * svgUnit} ${1.2 * svgUnit}`}
                            opacity={isSelected ? 0.98 : 0.65}
                          />
                          {/* Local background annulus r2..r3 for selected defect */}
                          {isSelected && (
                            <>
                              <circle
                                cx={cx}
                                cy={cy}
                                r={r2InnerNm}
                                fill="none"
                                stroke="#FCD34D"
                                strokeWidth={0.45 * svgUnit}
                                strokeDasharray={`${1.6 * svgUnit} ${1.2 * svgUnit}`}
                                opacity={0.9}
                              />
                              <circle
                                cx={cx}
                                cy={cy}
                                r={r3OuterNm}
                                fill="none"
                                stroke="#FCD34D"
                                strokeWidth={0.5 * svgUnit}
                                opacity={0.95}
                              />
                            </>
                          )}
                        </>
                      )}

                      {/* Center crosshair */}
                      <line
                        x1={cx - crossLen}
                        y1={cy}
                        x2={cx + crossLen}
                        y2={cy}
                        stroke={strokeColor}
                        strokeWidth={(isSelected ? 0.6 : 0.45) * svgUnit}
                      />
                      <line
                        x1={cx}
                        y1={cy - crossLen}
                        x2={cx}
                        y2={cy + crossLen}
                        stroke={strokeColor}
                        strokeWidth={(isSelected ? 0.6 : 0.45) * svgUnit}
                      />

                      {/* Coordinate tag matching defect series color */}
                      <rect
                        x={badgeX}
                        y={badgeY}
                        width={badgeW}
                        height={badgeH}
                        fill={defect.color}
                        fillOpacity={isSelected ? 0.96 : 0.86}
                        stroke={isSelected ? '#FFFFFF' : 'none'}
                        strokeWidth={isSelected ? 0.35 * svgUnit : 0}
                      />
                      <text
                        x={badgeX + 1.2 * svgUnit}
                        y={badgeY + 3.3 * svgUnit}
                        fill={reliable ? '#FFFFFF' : '#FDE68A'}
                        fontSize={3.0 * svgUnit}
                        fontFamily="IBM Plex Mono, monospace"
                        fontWeight="600"
                      >
                        {defect.id}
                      </text>
                    </g>
                  );
                })}
              </svg>

              {/* Probe mode helper banner */}
              {probeMode && (
                <div className="absolute top-2 left-2 bg-[#1A1A1A]/90 text-[#FAF9F6] text-[11px] font-sans px-2.5 py-1 pointer-events-none">
                  Click scan to place custom annulus probe
                </div>
              )}

              {/* Non-shifting inline cursor coordinate readout (auto-flips away from bottom-left hover) */}
              {hoverInfo && (
                <div
                  className={`absolute bottom-1.5 ${
                    hoverInfo.xNm < fovNm * 0.55 && hoverInfo.yNm > fovNm * 0.72
                      ? 'right-1.5'
                      : 'left-1.5'
                  } bg-[#1A1A1A]/85 text-[#FAF9F6] text-[10px] font-mono tabular-nums px-2 py-0.5 pointer-events-none whitespace-nowrap`}
                >
                  ({hoverInfo.xNm.toFixed(1)}, {hoverInfo.yNm.toFixed(1)}) nm · I {hoverInfo.val.toFixed(3)}
                </div>
              )}
            </div>
          </div>

          {/* Calibrated vertical colorbar */}
          {!compact && (
            <div className="flex flex-col justify-between items-center w-7 shrink-0">
              <span className="text-[10px] font-mono tabular-nums text-[#525252]">1.0</span>
              <div
                className="w-2.5 flex-1 my-1 border border-[#1A1A1A]/60"
                style={{ background: getColormapCssGradient(colormap) }}
              />
              <span className="text-[10px] font-mono tabular-nums text-[#525252]">0.0</span>
            </div>
          )}
        </div>

        {/* X-axis ticks + centered label */}
        {!compact && (
          <div className="flex items-start gap-2.5 mt-1.5 select-none">
            <div className="w-7 shrink-0" />
            <div className="flex-1 min-w-0">
              <div className="relative h-4 text-[10.5px] font-mono tabular-nums text-[#525252]">
                {ticksNm.map((t) => (
                  <span
                    key={t}
                    style={{ left: toPct(t) }}
                    className="absolute -translate-x-1/2"
                  >
                    {t}
                  </span>
                ))}
              </div>
              <div className="text-center text-[10px] font-mono text-[#6E6E6E] mt-0.5">
                x (nm)
              </div>
            </div>
            <div className="w-7 shrink-0" />
          </div>
        )}
      </div>
    </div>
  );
}
