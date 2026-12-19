import React, { useMemo } from 'react';
import type { PipelineOutput, PipelineParams } from '../pipeline/types';
import { SpectraChart } from './SpectraChart';

interface PhysicsViewProps {
  output: PipelineOutput;
  params: PipelineParams;
  onUpdateParams: (patch: Partial<PipelineParams>) => void;
  selectedDefectId: string | null;
  onSelectDefect: (id: string) => void;
  biasIndex: number;
  onChangeBiasIndex: (idx: number) => void;
}

export function PhysicsView({
  output,
  params,
  onUpdateParams,
  selectedDefectId,
  onSelectDefect,
  biasIndex,
  onChangeBiasIndex,
}: PhysicsViewProps) {
  const activeFrame = output.frames[biasIndex] ?? output.frames[0];
  const activeDefect =
    output.defects.find((d) => d.id === selectedDefectId) ?? output.defects[0] ?? null;

  const handleSelectBiasV = (v: number) => {
    const idx = output.frames.findIndex((f) => Math.abs(f.biasV - v) < 1e-4);
    if (idx >= 0) onChangeBiasIndex(idx);
  };

  const pcaPoints = useMemo(() => {
    const all = [
      ...output.defects.map((d) => ({
        id: d.id,
        label: d.label,
        x: d.pcaCoords[0],
        y: d.pcaCoords[1],
        clusterId: d.clusterId,
        clusterLabel: d.clusterLabel,
        isTerrace: false,
        color:
          output.clusters.find((c) => c.clusterId === d.clusterId)?.color ?? d.color,
      })),
      ...output.terraceSamples.map((t) => ({
        id: t.id,
        label: t.label,
        x: t.pcaCoords[0],
        y: t.pcaCoords[1],
        clusterId: t.clusterId,
        clusterLabel: t.clusterLabel,
        isTerrace: true,
        color: '#6E6E6E',
      })),
    ];

    let maxAbsX = 0.25;
    let maxAbsY = 0.25;
    for (const p of all) {
      maxAbsX = Math.max(maxAbsX, Math.abs(p.x));
      maxAbsY = Math.max(maxAbsY, Math.abs(p.y));
    }
    return {
      all,
      boundX: maxAbsX * 1.25,
      boundY: maxAbsY * 1.25,
    };
  }, [output]);

  const scatterW = 460;
  const scatterH = 290;
  const pad = 42;
  const sx = (v: number) => pad + ((v + pcaPoints.boundX) / (2 * pcaPoints.boundX)) * (scatterW - 2 * pad);
  const sy = (v: number) => scatterH - pad - ((v + pcaPoints.boundY) / (2 * pcaPoints.boundY)) * (scatterH - 2 * pad);

  return (
    <div className="max-w-[1360px] mx-auto px-5 sm:px-8 pt-8 pb-8 space-y-10">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 pb-6 border-b border-[#E5E5E5]">
        <div>
          <p className="kicker">Module 4</p>
          <h1 className="text-2xl sm:text-3xl font-medium tracking-[-0.01em] text-[#1A1A1A] mt-1">
            Differential Conductance (dI/dV LDOS) &amp; Defect Taxonomy
          </h1>
          <p className="font-serif text-[15px] text-[#525252] mt-1.5 prose-measure">
            Savitzky–Golay numerical dI/dV and normalized (dI/dV)/(I/V) spectra isolate MoS₂ mid-gap
            defect states, paired with unsupervised PCA and K-Means clustering.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-5">
          <div className="flex items-center gap-2">
            <label htmlFor="savgol-select" className="text-xs text-[#525252] whitespace-nowrap">
              SavGol window
            </label>
            <select
              id="savgol-select"
              value={params.savgolWindow}
              onChange={(e) => onUpdateParams({ savgolWindow: Number(e.target.value) as 5 | 7 | 9 })}
              className="text-xs font-mono bg-[#FFFFFF] border border-[#C9C6BE] px-2 py-1 text-[#1A1A1A]"
            >
              <option value={5}>5 pts (0.5 V)</option>
              <option value={7}>7 pts (0.7 V)</option>
              <option value={9}>9 pts (0.9 V)</option>
            </select>
          </div>

          <div className="flex items-center gap-2">
            <label htmlFor="kmeans-select" className="text-xs text-[#525252] whitespace-nowrap">
              K-Means
            </label>
            <select
              id="kmeans-select"
              value={params.clusterK}
              onChange={(e) => onUpdateParams({ clusterK: Number(e.target.value) as 2 | 3 | 4 | 5 })}
              className="text-xs font-mono bg-[#FFFFFF] border border-[#C9C6BE] px-2 py-1 text-[#1A1A1A]"
            >
              {([2, 3, 4, 5] as const).map((kVal) => {
                const maxAllowed = Math.max(2, output.defects.length + 1);
                return (
                  <option key={kVal} value={kVal} disabled={kVal > maxAllowed}>
                    k = {kVal}
                  </option>
                );
              })}
            </select>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="text-[#525252] whitespace-nowrap">Sub-gap (V)</span>
            <input
              type="number"
              aria-label="Sub-gap lower bound in volts"
              step={0.1}
              min={-5}
              max={5}
              disabled={params.autoSubGapWindow && output.currentUnit === 'nA'}
              value={params.autoSubGapWindow && output.currentUnit === 'nA' ? output.activeSubGapWindow[0] : params.subGapMinV}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (Number.isFinite(v)) onUpdateParams({ subGapMinV: v });
              }}
              className="w-16 text-xs font-mono tabular-nums bg-[#FFFFFF] border border-[#C9C6BE] px-1.5 py-1 text-[#1A1A1A] disabled:opacity-55"
            />
            <span className="text-[#6E6E6E]">to</span>
            <input
              type="number"
              aria-label="Sub-gap upper bound in volts"
              step={0.1}
              min={-5}
              max={5}
              disabled={params.autoSubGapWindow && output.currentUnit === 'nA'}
              value={params.autoSubGapWindow && output.currentUnit === 'nA' ? output.activeSubGapWindow[1] : params.subGapMaxV}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (Number.isFinite(v)) onUpdateParams({ subGapMaxV: v });
              }}
              className="w-16 text-xs font-mono tabular-nums bg-[#FFFFFF] border border-[#C9C6BE] px-1.5 py-1 text-[#1A1A1A] disabled:opacity-55"
            />
            <label
              className="inline-flex items-center gap-1 text-[11px] font-mono text-[#525252] cursor-pointer whitespace-nowrap"
              title="Auto-estimate band-edge onsets from pristine terrace I_bg(V) (requires raw .ibw nA)"
            >
              <input
                type="checkbox"
                checked={params.autoSubGapWindow}
                disabled={output.currentUnit !== 'nA'}
                onChange={(e) => onUpdateParams({ autoSubGapWindow: e.target.checked })}
              />
              Auto
            </label>
          </div>
        </div>
      </div>

      {/* Defect switcher */}
      <div className="flex flex-wrap items-baseline justify-between gap-4">
        <div className="flex items-center border border-[#C9C6BE] divide-x divide-[#C9C6BE] overflow-x-auto">
          {output.defects.map((d) => (
            <button
              key={d.id}
              type="button"
              onClick={() => onSelectDefect(d.id)}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs transition-colors whitespace-nowrap shrink-0 ${
                activeDefect?.id === d.id
                  ? 'bg-[#1E3A5F] text-white font-medium'
                  : 'text-[#525252] hover:text-[#1A1A1A]'
              }`}
            >
              <span
                className="w-2 h-2 inline-block shrink-0"
                style={{
                  backgroundColor: d.color,
                  outline: activeDefect?.id === d.id ? '1px solid rgba(255,255,255,0.75)' : 'none',
                }}
              />
              {d.label}
            </button>
          ))}
        </div>
        {activeDefect && (
          <div className="text-xs font-mono text-[#525252]">
            Assigned species: <span className="font-medium text-[#1A1A1A]">{activeDefect.clusterLabel}</span>
            {activeDefect.topoDeltaNm !== undefined && (
              <span className="ml-2">
                · Δh {activeDefect.topoDeltaNm >= 0 ? '+' : ''}{(activeDefect.topoDeltaNm * 1000).toFixed(0)} pm ({activeDefect.topoSignature})
              </span>
            )}
          </div>
        )}
      </div>

      {/* dI/dV LDOS & Normalized Conductance */}
      {activeDefect && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-12 pb-10 border-b border-[#E5E5E5]">
          <SpectraChart
            defects={output.defects}
            activeDefectId={activeDefect.id}
            quantity="didv"
            activeBiasV={activeFrame.biasV}
            cnrThreshold={params.cnrThreshold}
            onSelectBiasV={handleSelectBiasV}
            height={250}
            title="Numerical Differential Conductance dI_diff/dV (∝ LDOS)"
            yAxisLabel={`dI/dV (${output.currentUnit}/V)`}
            showInGapPeaks={true}
            figureLabel="Figure 1."
            caption={`Savitzky–Golay differential conductance (${params.savgolWindow}-point window) for ${activeDefect.label}. Annotated open circles mark detected mid-gap peaks.`}
          />

          <SpectraChart
            defects={output.defects}
            activeDefectId={activeDefect.id}
            quantity="norm_conductance"
            activeBiasV={activeFrame.biasV}
            cnrThreshold={params.cnrThreshold}
            onSelectBiasV={handleSelectBiasV}
            height={250}
            title="Normalized Conductance (dI/dV) / (|I/V| + ε)"
            yAxisLabel="Norm. Conductance"
            showInGapPeaks={true}
            figureLabel="Figure 2."
            caption="Normalized tunneling conductance emphasizing weak localized electronic resonances relative to the exponential barrier transmission background."
          />
        </div>
      )}

      {/* Unsupervised Defect Taxonomy: 2D PCA Embedding + Cluster Summary */}
      <div className="grid grid-cols-1 lg:grid-cols-[480px_1fr] gap-12 items-start">
        <figure className="m-0">
          <div className="flex flex-wrap items-baseline justify-between gap-2 mb-2">
            <h3 className="text-[13px] font-medium text-[#1A1A1A]">
              2D PCA Joint Embedding (K-Means, k = {output.clusters.length})
            </h3>
            <span className="text-[11px] font-mono tabular-nums text-[#525252]">
              PC1 {(output.pcaVarianceExplained[0] * 100).toFixed(1)}% · PC2 {(output.pcaVarianceExplained[1] * 100).toFixed(1)}%
              {output.clusterSilhouette !== null && ` · s = ${output.clusterSilhouette.toFixed(2)}`}
            </span>
          </div>

          <svg
            viewBox={`0 0 ${scatterW} ${scatterH}`}
            className="w-full h-auto bg-transparent overflow-visible"
            role="img"
            aria-label="2D PCA embedding of defect and terrace spectra"
          >
            {/* Zero axes */}
            <line
              x1={pad}
              y1={sy(0)}
              x2={scatterW - pad}
              y2={sy(0)}
              stroke="#D4D0C8"
              strokeWidth={0.75}
              strokeDasharray="2.5 2.5"
            />
            <line
              x1={sx(0)}
              y1={pad}
              x2={sx(0)}
              y2={scatterH - pad}
              stroke="#D4D0C8"
              strokeWidth={0.75}
              strokeDasharray="2.5 2.5"
            />

            {/* Open axes */}
            <line x1={pad} y1={pad} x2={pad} y2={scatterH - pad} stroke="#1A1A1A" strokeWidth={0.9} />
            <line x1={pad} y1={scatterH - pad} x2={scatterW - pad} y2={scatterH - pad} stroke="#1A1A1A" strokeWidth={0.9} />

            {/* Points */}
            {pcaPoints.all.map((p, idx) => {
              const cx = sx(p.x);
              const cy = sy(p.y);
              const isSelected = p.id === activeDefect?.id;
              const terraceIdx = p.isTerrace ? idx - output.defects.length : 0;
              return (
                <g
                  key={p.id}
                  className={!p.isTerrace ? 'cursor-pointer' : undefined}
                  onClick={() => {
                    if (!p.isTerrace) onSelectDefect(p.id);
                  }}
                >
                  {p.isTerrace ? (
                    <rect
                      x={cx - 3.5}
                      y={cy - 3.5}
                      width={7}
                      height={7}
                      fill="#EAE6DE"
                      stroke="#525252"
                      strokeWidth={0.9}
                    />
                  ) : (
                    <>
                      {isSelected && (
                        <circle
                          cx={cx}
                          cy={cy}
                          r={9.5}
                          fill="none"
                          stroke={p.color}
                          strokeWidth={1.3}
                          strokeDasharray="2.5 2"
                        />
                      )}
                      <circle
                        cx={cx}
                        cy={cy}
                        r={5.8}
                        fill={p.color}
                        stroke="#FAF9F6"
                        strokeWidth={1.4}
                      />
                    </>
                  )}
                  {(!p.isTerrace || terraceIdx === 0) && (
                    <text
                      x={cx + 9}
                      y={cy + (p.isTerrace ? -9 : 3.5)}
                      fontSize="10"
                      fontFamily="IBM Plex Mono, monospace"
                      fontWeight={p.isTerrace ? '400' : '600'}
                      fill={p.isTerrace ? '#525252' : '#1A1A1A'}
                    >
                      {p.isTerrace ? `T1–T${output.terraceSamples.length}` : p.id}
                    </text>
                  )}
                </g>
              );
            })}

            <text
              x={scatterW / 2}
              y={scatterH - 10}
              textAnchor="middle"
              fontSize="10"
              fontFamily="IBM Plex Sans, sans-serif"
              fill="#525252"
            >
              Principal Component 1 ({(output.pcaVarianceExplained[0] * 100).toFixed(1)}% var)
            </text>
            <text
              x={14}
              y={scatterH / 2}
              textAnchor="middle"
              fontSize="10"
              fontFamily="IBM Plex Sans, sans-serif"
              fill="#525252"
              transform={`rotate(-90 14 ${scatterH / 2})`}
            >
              PC 2 ({(output.pcaVarianceExplained[1] * 100).toFixed(1)}%)
            </text>
          </svg>

          <figcaption className="fig-caption">
            <strong>Figure 3.</strong> Unsupervised projection of normalized defect spectra (circles)
            and pristine MoS₂ terrace reference samples (squares, T1–T{output.terraceSamples.length}).
            Click any defect marker to update Figures 1 and 2.
          </figcaption>
        </figure>

        {/* Cluster Taxonomy & Detected In-Gap States Breakdown */}
        <div className="space-y-8">
          <div>
            <p className="kicker text-[10.5px]">Taxonomy</p>
            <h2 className="font-serif text-xl font-medium text-[#1A1A1A] mt-0.5 mb-3">
              Identified Electronic Species Clusters
            </h2>
            <div className="border-t border-[#1A1A1A] divide-y divide-[#E5E5E5] border-b border-b-[#1A1A1A]">
              {output.clusters.map((c) => (
                <div key={c.clusterId} className="py-3.5 flex items-start justify-between gap-6">
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="w-2 h-2 shrink-0" style={{ backgroundColor: c.color }} />
                      <h3 className="text-sm font-medium text-[#1A1A1A]">{c.label}</h3>
                    </div>
                    <p className="font-serif text-[13.5px] text-[#525252] mt-1 leading-relaxed prose-measure">
                      {c.description}
                    </p>
                  </div>
                  <div className="text-right font-mono tabular-nums text-xs text-[#525252] whitespace-nowrap shrink-0">
                    {c.memberCount} {c.memberCount === 1 ? 'site' : 'sites'}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Detected Mid-Gap State Onsets */}
          <div>
            <p className="kicker text-[10.5px]">Resonances</p>
            <h2 className="font-serif text-xl font-medium text-[#1A1A1A] mt-0.5 mb-3">
              Detected In-Gap State Peaks (|V| ≤ 1.85 V)
            </h2>
            <div className="border-t border-[#E5E5E5] divide-y divide-[#E5E5E5]">
              {output.defects.map((d) => (
                <div key={d.id} className="py-3 text-xs">
                  <div className="flex items-baseline justify-between gap-2">
                    <span className="font-mono font-medium text-[#1A1A1A]">{d.label}</span>
                    <span className="text-[#525252]">{d.clusterLabel}</span>
                  </div>
                  {d.inGapPeaks.length > 0 ? (
                    <ul className="mt-1.5 space-y-1 font-mono tabular-nums text-[#525252]">
                      {d.inGapPeaks.map((pk, idx) => (
                        <li key={idx}>
                          {pk.label} · |dI/dV| = {pk.magnitude.toFixed(3)}
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="mt-1 font-serif italic text-[13px] text-[#525252]">
                      No prominent reliable mid-gap dI/dV peak detected.
                    </p>
                  )}
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
