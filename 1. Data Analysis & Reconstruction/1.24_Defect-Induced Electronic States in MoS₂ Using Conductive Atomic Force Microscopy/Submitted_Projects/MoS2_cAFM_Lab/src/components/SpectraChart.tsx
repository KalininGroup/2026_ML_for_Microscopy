import React, { useMemo, useRef, useState } from 'react';
import type { DefectTrack } from '../pipeline/types';
import { exportSvgElement } from '../utils/export';

export type ChartQuantity = 'idiff' | 'raw_pair' | 'cnr' | 'didv' | 'norm_conductance';

interface SpectraChartProps {
  defects: DefectTrack[];
  activeDefectId?: string | null;
  quantity: ChartQuantity;
  activeBiasV: number;
  cnrThreshold: number;
  onSelectBiasV?: (biasV: number) => void;
  height?: number;
  viewWidth?: number;
  title: string;
  yAxisLabel: string;
  showUnreliableShading?: boolean;
  showInGapPeaks?: boolean;
  figureLabel?: string;
  caption?: string;
}

export function SpectraChart({
  defects,
  activeDefectId,
  quantity,
  activeBiasV,
  cnrThreshold,
  onSelectBiasV,
  height = 240,
  viewWidth = 620,
  title,
  yAxisLabel,
  showUnreliableShading = true,
  showInGapPeaks = false,
  figureLabel,
  caption,
}: SpectraChartProps) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [hoverBiasV, setHoverBiasV] = useState<number | null>(null);

  const width = viewWidth;
  const padL = 52;
  const padR = quantity === 'raw_pair' ? 58 : 34;
  const padT = 18;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const primaryDefect = useMemo(
    () => defects.find((d) => d.id === activeDefectId) ?? defects[0] ?? null,
    [defects, activeDefectId]
  );

  // Sort voltage points ascending (-2.0 V -> +2.0 V)
  const sortedSeries = useMemo(() => {
    return defects.map((d) => ({
      defect: d,
      pts: [...d.spectrum].sort((a, b) => a.biasV - b.biasV),
    }));
  }, [defects]);

  const { minV, maxV, minY, maxY } = useMemo(() => {
    let vMin = -2.0;
    let vMax = 2.0;
    let yMin = Infinity;
    let yMax = -Infinity;

    for (const s of sortedSeries) {
      for (const p of s.pts) {
        if (p.biasV < vMin) vMin = p.biasV;
        if (p.biasV > vMax) vMax = p.biasV;
        if (quantity === 'idiff') {
          const err = p.repeatErr ?? 0;
          yMin = Math.min(yMin, p.iDiff - err, p.iDiffSmooth);
          yMax = Math.max(yMax, p.iDiff + err, p.iDiffSmooth);
        } else if (quantity === 'raw_pair') {
          yMin = Math.min(yMin, p.iDefect, p.iBg);
          yMax = Math.max(yMax, p.iDefect, p.iBg);
        } else if (quantity === 'cnr') {
          yMin = 0;
          yMax = Math.max(yMax, p.cnr, cnrThreshold + 1.0);
        } else if (quantity === 'didv') {
          yMin = Math.min(yMin, p.dIdV);
          yMax = Math.max(yMax, p.dIdV);
        } else if (quantity === 'norm_conductance') {
          yMin = Math.min(yMin, p.normConductance);
          yMax = Math.max(yMax, p.normConductance);
        }
      }
    }

    if (!isFinite(yMin) || !isFinite(yMax) || Math.abs(yMax - yMin) < 1e-4) {
      yMin = -0.5;
      yMax = 0.5;
    }
    const pad = (yMax - yMin) * 0.12;
    return {
      minV: vMin,
      maxV: vMax,
      minY: quantity === 'cnr' ? 0 : yMin - pad,
      maxY: yMax + pad,
    };
  }, [sortedSeries, quantity, cnrThreshold]);

  const xScale = (v: number) => padL + ((v - minV) / (maxV - minV || 1)) * plotW;
  const yScale = (y: number) => padT + plotH - ((y - minY) / (maxY - minY || 1)) * plotH;

  const xTicks = [-2.0, -1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5, 2.0].filter(
    (t) => t >= minV - 1e-3 && t <= maxV + 1e-3
  );
  const yTicks = useMemo(() => {
    const count = 4;
    const arr: number[] = [];
    for (let i = 0; i <= count; i++) {
      arr.push(minY + (i / count) * (maxY - minY));
    }
    return arr;
  }, [minY, maxY]);

  const handleSvgMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!primaryDefect) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * width;
    if (relX < padL || relX > width - padR) {
      setHoverBiasV(null);
      return;
    }
    const rawV = minV + ((relX - padL) / plotW) * (maxV - minV);
    let closest = primaryDefect.spectrum[0].biasV;
    let bestD = Infinity;
    for (const pt of primaryDefect.spectrum) {
      const d = Math.abs(pt.biasV - rawV);
      if (d < bestD) {
        bestD = d;
        closest = pt.biasV;
      }
    }
    setHoverBiasV(closest);
  };

  const handleSvgClick = () => {
    if (hoverBiasV !== null && onSelectBiasV) {
      onSelectBiasV(hoverBiasV);
    }
  };

  const inspectBiasV = hoverBiasV ?? activeBiasV;
  const inspectPoint = primaryDefect?.spectrum.find(
    (p) => Math.abs(p.biasV - inspectBiasV) < 1e-4
  );

  const getVal = (p: DefectTrack['spectrum'][number]) => {
    if (quantity === 'idiff') return p.iDiffSmooth;
    if (quantity === 'raw_pair') return p.iDefect;
    if (quantity === 'cnr') return p.cnr;
    if (quantity === 'didv') return p.dIdV;
    return p.normConductance;
  };

  return (
    <figure className="flex flex-col m-0">
      <div className="flex flex-wrap items-baseline justify-between gap-2 mb-2">
        <h3 className="text-[13px] font-medium text-[#1A1A1A]">{title}</h3>
        <div className="flex flex-wrap items-center gap-2.5">
          {inspectPoint && primaryDefect && (
            <div className="text-[11px] font-mono tabular-nums text-[#525252] flex items-center gap-2">
              <span>V = {inspectPoint.biasV >= 0 ? '+' : ''}{inspectPoint.biasV.toFixed(2)} V</span>
              <span aria-hidden="true" className="text-[#C9C6BE]">·</span>
              <span className="text-[#1A1A1A]">
                {quantity === 'idiff' &&
                  `I_diff ${inspectPoint.iDiff.toFixed(3)}${inspectPoint.repeatErr !== undefined ? ` ± ${inspectPoint.repeatErr.toFixed(3)}` : ''}`}
                {quantity === 'raw_pair' && `I_def ${inspectPoint.iDefect.toFixed(3)} / I_bg ${inspectPoint.iBg.toFixed(3)}`}
                {quantity === 'cnr' && `CNR ${inspectPoint.cnr.toFixed(2)}`}
                {quantity === 'didv' && `dI/dV ${inspectPoint.dIdV.toFixed(3)}`}
                {quantity === 'norm_conductance' && `(dI/dV)/(I/V) ${inspectPoint.normConductance.toFixed(3)}`}
              </span>
              <span aria-hidden="true" className="text-[#C9C6BE]">·</span>
              <span
                className={
                  inspectPoint.localSaturated
                    ? 'text-[#C4452B] font-medium'
                    : inspectPoint.reliable
                      ? 'text-[#0F766E] font-medium'
                      : 'text-[#B4690E] font-medium'
                }
              >
                {inspectPoint.localSaturated
                  ? 'Saturated (±20 nA)'
                  : inspectPoint.reliable
                    ? 'Reliable'
                    : 'Low CNR'}
              </span>
            </div>
          )}
          <div className="inline-flex items-center border border-[#C9C6BE] divide-x divide-[#C9C6BE] shrink-0">
            <button
              type="button"
              onClick={() => {
                if (!svgRef.current) return;
                const tag = primaryDefect ? `${primaryDefect.id}_${quantity}` : quantity;
                exportSvgElement(svgRef.current, `mos2_${tag}.svg`, 'svg');
              }}
              className="px-1.5 py-0.5 text-[10px] font-mono text-[#525252] hover:text-[#1A1A1A] hover:bg-[#F3F1EC] transition-colors"
              title="Download chart as SVG"
            >
              SVG
            </button>
            <button
              type="button"
              onClick={() => {
                if (!svgRef.current) return;
                const tag = primaryDefect ? `${primaryDefect.id}_${quantity}` : quantity;
                exportSvgElement(svgRef.current, `mos2_${tag}.png`, 'png', 2);
              }}
              className="px-1.5 py-0.5 text-[10px] font-mono text-[#525252] hover:text-[#1A1A1A] hover:bg-[#F3F1EC] transition-colors"
              title="Download chart as 2× PNG"
            >
              PNG
            </button>
          </div>
        </div>
      </div>

      <svg
        ref={svgRef}
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto bg-transparent select-none cursor-crosshair overflow-visible"
        onMouseMove={handleSvgMouseMove}
        onMouseLeave={() => setHoverBiasV(null)}
        onClick={handleSvgClick}
        role="img"
        aria-label={title}
      >
        {/* Shaded unreliable (low-CNR) bias intervals — soft warm ochre */}
        {showUnreliableShading &&
          primaryDefect &&
          primaryDefect.unreliableRanges.map((r, idx) => {
            const x1 = xScale(Math.max(minV, r.startV - 0.05));
            const x2 = xScale(Math.min(maxV, r.endV + 0.05));
            return (
              <rect
                key={idx}
                x={x1}
                y={padT}
                width={Math.max(2, x2 - x1)}
                height={plotH}
                fill="#F6EBD8"
                opacity={0.78}
              />
            );
          })}

        {/* Muted horizontal gridlines & Y ticks */}
        {yTicks.map((yt, idx) => {
          const y = yScale(yt);
          return (
            <g key={idx}>
              <line
                x1={padL}
                y1={y}
                x2={width - padR}
                y2={y}
                stroke="#E5E5E5"
                strokeWidth={0.75}
              />
              <line
                x1={padL - 3}
                y1={y}
                x2={padL}
                y2={y}
                stroke="#525252"
                strokeWidth={0.75}
              />
              <text
                x={padL - 7}
                y={y + 3}
                textAnchor="end"
                fontSize="9.5"
                fontFamily="IBM Plex Mono, monospace"
                fill="#525252"
              >
                {yt.toFixed(2)}
              </text>
            </g>
          );
        })}

        {/* Zero reference line */}
        {minY < 0 && maxY > 0 && (
          <line
            x1={padL}
            y1={yScale(0)}
            x2={width - padR}
            y2={yScale(0)}
            stroke="#9E9B93"
            strokeWidth={0.75}
            strokeDasharray="2 2.5"
          />
        )}

        {/* Vertical 0 V line */}
        <line
          x1={xScale(0)}
          y1={padT}
          x2={xScale(0)}
          y2={padT + plotH}
          stroke="#D4D0C8"
          strokeWidth={0.75}
          strokeDasharray="2 3"
        />

        {/* Open Tufte axes: left and bottom hairlines only */}
        <line
          x1={padL}
          y1={padT}
          x2={padL}
          y2={padT + plotH}
          stroke="#1A1A1A"
          strokeWidth={0.9}
        />
        <line
          x1={padL}
          y1={padT + plotH}
          x2={width - padR}
          y2={padT + plotH}
          stroke="#1A1A1A"
          strokeWidth={0.9}
        />

        {/* CNR threshold line */}
        {quantity === 'cnr' && (
          <g>
            <line
              x1={padL}
              y1={yScale(cnrThreshold)}
              x2={width - padR}
              y2={yScale(cnrThreshold)}
              stroke="#B4690E"
              strokeWidth={1.15}
              strokeDasharray="4 3"
            />
            <text
              x={width - padR - 4}
              y={yScale(cnrThreshold) - 4}
              textAnchor="end"
              fontSize="9.5"
              fontFamily="IBM Plex Mono, monospace"
              fill="#B4690E"
              fontWeight="600"
            >
              CNR = {cnrThreshold.toFixed(1)}
            </text>
          </g>
        )}

        {/* Data series */}
        {quantity === 'raw_pair' && primaryDefect ? (
          (() => {
            const pts = [...primaryDefect.spectrum].sort((a, b) => a.biasV - b.biasV);
            const pathDef = pts
              .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xScale(p.biasV)} ${yScale(p.iDefect)}`)
              .join(' ');
            const pathBg = pts
              .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xScale(p.biasV)} ${yScale(p.iBg)}`)
              .join(' ');
            const last = pts[pts.length - 1];
            const defY = last ? yScale(last.iDefect) : padT;
            const bgY = last ? yScale(last.iBg) : padT + 14;
            const sep = Math.abs(defY - bgY) < 11;
            const defColor = primaryDefect.color;
            return (
              <g>
                <path d={pathBg} fill="none" stroke="#525252" strokeWidth={1.2} strokeDasharray="3.5 2.5" />
                <path d={pathDef} fill="none" stroke={defColor} strokeWidth={1.85} />
                {last && (
                  <>
                    <text
                      x={xScale(last.biasV) + 5}
                      y={(sep && defY <= bgY ? defY - 3 : defY) + 3}
                      fontSize="9.5"
                      fontFamily="IBM Plex Mono, monospace"
                      fill={defColor}
                      fontWeight="600"
                    >
                      I_defect
                    </text>
                    <text
                      x={xScale(last.biasV) + 5}
                      y={(sep && defY <= bgY ? bgY + 6 : bgY) + 3}
                      fontSize="9.5"
                      fontFamily="IBM Plex Mono, monospace"
                      fill="#525252"
                    >
                      I_bg
                    </text>
                  </>
                )}
              </g>
            );
          })()
        ) : quantity === 'cnr' && primaryDefect ? (
          (() => {
            const pts = [...primaryDefect.spectrum].sort((a, b) => a.biasV - b.biasV);
            const barW = Math.max(3, (plotW / Math.max(1, pts.length)) * 0.62);
            return (
              <g>
                {pts.map((p) => {
                  const x = xScale(p.biasV) - barW / 2;
                  const y = yScale(p.cnr);
                  const h = Math.max(1, yScale(0) - y);
                  return (
                    <rect
                      key={p.biasV}
                      x={x}
                      y={y}
                      width={barW}
                      height={h}
                      fill={p.localSaturated ? '#C4452B' : p.reliable ? '#1D4E89' : '#D99B43'}
                      opacity={p.localSaturated ? 0.55 : p.reliable ? 0.92 : 0.78}
                    />
                  );
                })}
              </g>
            );
          })()
        ) : (
          sortedSeries.map(({ defect, pts }) => {
            const isPrimary = !activeDefectId || defect.id === activeDefectId;
            const dPath = pts
              .map((p, i) => `${i === 0 ? 'M' : 'L'} ${xScale(p.biasV)} ${yScale(getVal(p))}`)
              .join(' ');
            const strokeCol = defect.color;
            const last = pts[pts.length - 1];
            return (
              <g key={defect.id} opacity={isPrimary ? 1 : 0.58}>
                <path
                  d={dPath}
                  fill="none"
                  stroke={strokeCol}
                  strokeWidth={isPrimary ? 1.85 : 1.2}
                />
                {quantity === 'idiff' &&
                  isPrimary &&
                  pts.map((p) => {
                    const cx = xScale(p.biasV);
                    const cy = yScale(p.iDiff);
                    const err = p.repeatErr ?? 0;
                    const yTop = yScale(p.iDiff + err);
                    const yBot = yScale(p.iDiff - err);
                    const isSat = Boolean(p.localSaturated);
                    return (
                      <g key={p.biasV} opacity={isSat ? 0.55 : 1}>
                        {err > 1e-4 && (
                          <g stroke={isSat ? '#C4452B' : strokeCol} strokeWidth={0.85} opacity={0.55}>
                            <line x1={cx} y1={yTop} x2={cx} y2={yBot} />
                            <line x1={cx - 2.2} y1={yTop} x2={cx + 2.2} y2={yTop} />
                            <line x1={cx - 2.2} y1={yBot} x2={cx + 2.2} y2={yBot} />
                          </g>
                        )}
                        {isSat ? (
                          <rect
                            x={cx - 2.6}
                            y={cy - 2.6}
                            width={5.2}
                            height={5.2}
                            transform={`rotate(45 ${cx} ${cy})`}
                            fill="#FAF9F6"
                            stroke="#C4452B"
                            strokeWidth={1.2}
                          />
                        ) : (
                          <circle
                            cx={cx}
                            cy={cy}
                            r={p.reliable ? 2.3 : 1.9}
                            fill={p.reliable ? strokeCol : '#FAF9F6'}
                            stroke={p.reliable ? strokeCol : '#B4690E'}
                            strokeWidth={1.05}
                          />
                        )}
                      </g>
                    );
                  })}
                {(quantity === 'didv' || quantity === 'norm_conductance') &&
                  isPrimary &&
                  pts
                    .filter((p) => p.localSaturated)
                    .map((p) => {
                      const cx = xScale(p.biasV);
                      const cy = yScale(getVal(p));
                      return (
                        <rect
                          key={`sat-${p.biasV}`}
                          x={cx - 2.5}
                          y={cy - 2.5}
                          width={5}
                          height={5}
                          transform={`rotate(45 ${cx} ${cy})`}
                          fill="#FAF9F6"
                          stroke="#C4452B"
                          strokeWidth={1.15}
                          opacity={0.75}
                        />
                      );
                    })}
                {last && (isPrimary || sortedSeries.length <= 5) && (
                  <text
                    x={xScale(last.biasV) + 5}
                    y={yScale(getVal(last)) + 3}
                    fontSize="9.5"
                    fontFamily="IBM Plex Mono, monospace"
                    fontWeight={isPrimary ? '600' : '500'}
                    fill={strokeCol}
                  >
                    {defect.id}
                  </text>
                )}
              </g>
            );
          })
        )}

        {/* In-gap state peak annotations */}
        {showInGapPeaks &&
          primaryDefect &&
          primaryDefect.inGapPeaks.map((pk, idx) => {
            const pt = primaryDefect.spectrum.find((s) => Math.abs(s.biasV - pk.biasV) < 1e-4);
            if (!pt) return null;
            const px = xScale(pk.biasV);
            const py = yScale(quantity === 'didv' ? pt.dIdV : pt.normConductance);
            return (
              <g key={idx}>
                <circle cx={px} cy={py} r={3.8} fill="#FAF9F6" stroke="#C4452B" strokeWidth={1.45} />
                <text
                  x={px}
                  y={py - 7.5}
                  textAnchor="middle"
                  fontSize="9"
                  fontFamily="IBM Plex Mono, monospace"
                  fill="#C4452B"
                  fontWeight="600"
                >
                  {pk.biasV >= 0 ? '+' : ''}{pk.biasV.toFixed(1)} V
                </text>
              </g>
            );
          })}

        {/* Active scrubbed bias hairline */}
        <line
          x1={xScale(activeBiasV)}
          y1={padT}
          x2={xScale(activeBiasV)}
          y2={padT + plotH}
          stroke="#1A1A1A"
          strokeWidth={0.9}
        />

        {/* Hover preview hairline */}
        {hoverBiasV !== null && Math.abs(hoverBiasV - activeBiasV) > 1e-4 && (
          <line
            x1={xScale(hoverBiasV)}
            y1={padT}
            x2={xScale(hoverBiasV)}
            y2={padT + plotH}
            stroke="#1E3A5F"
            strokeWidth={0.75}
            strokeDasharray="2 2"
          />
        )}

        {/* X ticks & label */}
        {xTicks.map((xt) => (
          <g key={xt}>
            <line
              x1={xScale(xt)}
              y1={padT + plotH}
              x2={xScale(xt)}
              y2={padT + plotH + 3.5}
              stroke="#525252"
              strokeWidth={0.75}
            />
            <text
              x={xScale(xt)}
              y={padT + plotH + 14}
              textAnchor="middle"
              fontSize="9.5"
              fontFamily="IBM Plex Mono, monospace"
              fill="#525252"
            >
              {xt > 0 ? `+${xt.toFixed(1)}` : xt.toFixed(1)}
            </text>
          </g>
        ))}

        <text
          x={padL + plotW / 2}
          y={height - 3}
          textAnchor="middle"
          fontSize="10"
          fontFamily="IBM Plex Sans, sans-serif"
          fill="#525252"
        >
          Sample Bias V (V)
        </text>
        <text
          x={13}
          y={padT + plotH / 2}
          textAnchor="middle"
          fontSize="10"
          fontFamily="IBM Plex Sans, sans-serif"
          fill="#525252"
          transform={`rotate(-90 13 ${padT + plotH / 2})`}
        >
          {yAxisLabel}
        </text>
      </svg>

      {/* Quiet minimal inline key (only shading/marker note; curves are directly labeled) */}
      {(showUnreliableShading || quantity === 'idiff' || quantity === 'cnr') && (
        <div className="flex flex-wrap items-center justify-between gap-3 mt-1.5 text-[11px] text-[#525252] font-sans">
          <div className="flex flex-wrap items-center gap-4">
            {quantity === 'idiff' && (
              <>
                <span className="inline-flex items-center gap-1.5">
                  <span
                    className="w-2 h-2 rounded-full inline-block"
                    style={{ backgroundColor: primaryDefect?.color ?? '#1D4E89' }}
                  />
                  Reliable (CNR ≥ <span className="font-mono">{cnrThreshold.toFixed(1)}</span>)
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-full border border-[#B4690E] bg-[#FAF9F6] inline-block" />
                  Low confidence
                </span>
                {primaryDefect?.spectrum.some((s) => (s.repeatErr ?? 0) > 1e-4) && (
                  <span className="inline-flex items-center gap-1.5">
                    <span className="font-mono text-[10px] text-[#525252]">I</span>
                    Scan 1/2 ±SEM
                  </span>
                )}
                {primaryDefect?.spectrum.some((s) => s.localSaturated) && (
                  <span className="inline-flex items-center gap-1.5 text-[#C4452B]">
                    <span className="w-2 h-2 border border-[#C4452B] bg-[#FAF9F6] inline-block rotate-45" />
                    Saturated (±20 nA)
                  </span>
                )}
              </>
            )}
            {quantity === 'cnr' && (
              <>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2.5 h-2 bg-[#1D4E89] inline-block" />
                  Reliable bias
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2.5 h-2 bg-[#D99B43] inline-block" />
                  Below threshold
                </span>
              </>
            )}
          </div>
          {showUnreliableShading && (
            <span className="inline-flex items-center gap-1.5 text-[#8A510B]">
              <span className="w-3 h-2 inline-block bg-[#F6EBD8] border border-[#E2C99E]" />
              Shaded: CNR &lt; <span className="font-mono">{cnrThreshold.toFixed(1)}</span>
            </span>
          )}
        </div>
      )}

      {(figureLabel || caption) && (
        <figcaption className="fig-caption">
          {figureLabel && <strong>{figureLabel}</strong>}
          {caption}
        </figcaption>
      )}
    </figure>
  );
}
