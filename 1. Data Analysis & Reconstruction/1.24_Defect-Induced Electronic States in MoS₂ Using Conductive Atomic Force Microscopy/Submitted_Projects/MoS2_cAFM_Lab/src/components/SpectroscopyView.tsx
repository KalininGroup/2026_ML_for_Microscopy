import React, { useMemo, useRef, useState } from 'react';
import { BUNDLED_DATASETS } from '../data/manifest';
import { compareSweepHysteresis } from '../pipeline/hysteresis';
import type {
  BundledDatasetId,
  ColormapName,
  PipelineOutput,
  PipelineParams,
} from '../pipeline/types';
import { exportSvgElement } from '../utils/export';
import { RadialProfileHeatmap } from './RadialProfileHeatmap';
import { SpectraChart } from './SpectraChart';

interface SpectroscopyViewProps {
  output: PipelineOutput;
  datasetLabel: string;
  params: PipelineParams;
  onUpdateParams: (patch: Partial<PipelineParams>) => void;
  selectedDefectId: string | null;
  onSelectDefect: (id: string) => void;
  biasIndex: number;
  onChangeBiasIndex: (idx: number) => void;
  colormap: ColormapName;
  compareOutput: PipelineOutput | null;
  compareLabel: string | null;
  isLoadingCompare: boolean;
  compareError: string | null;
  onLoadCompareBundled: (datasetId: BundledDatasetId) => void;
  onLoadCompareIbw: (files: FileList | File[]) => void;
  onClearCompare: () => void;
}

export function SpectroscopyView({
  output,
  datasetLabel,
  params,
  onUpdateParams,
  selectedDefectId,
  onSelectDefect,
  biasIndex,
  onChangeBiasIndex,
  colormap,
  compareOutput,
  compareLabel,
  isLoadingCompare,
  compareError,
  onLoadCompareBundled,
  onLoadCompareIbw,
  onClearCompare,
}: SpectroscopyViewProps) {
  const compareFileRef = useRef<HTMLInputElement | null>(null);
  const hysteresisSvgRef = useRef<SVGSVGElement | null>(null);
  const [selectedPairId, setSelectedPairId] = useState<string | null>(null);
  const activeFrame = output.frames[biasIndex] ?? output.frames[0];
  const activeDefect =
    output.defects.find((d) => d.id === selectedDefectId) ?? output.defects[0] ?? null;

  const hysteresis = useMemo(() => {
    if (!compareOutput) return null;
    return compareSweepHysteresis(output, compareOutput);
  }, [output, compareOutput]);

  const activePair = useMemo(() => {
    if (!hysteresis || hysteresis.pairs.length === 0) return null;
    if (selectedPairId) {
      const hit = hysteresis.pairs.find((p) => p.id === selectedPairId);
      if (hit) return hit;
    }
    if (activeDefect) {
      const byDefect = hysteresis.pairs.find((p) => p.defectA.id === activeDefect.id);
      if (byDefect) return byDefect;
    }
    return hysteresis.pairs[0];
  }, [hysteresis, selectedPairId, activeDefect]);

  const sweepArrow = (order: PipelineOutput['sweepOrder']) =>
    order === 'descending' ? '+2 → −2 V' : order === 'ascending' ? '−2 → +2 V' : 'single';

  const handleSelectBiasV = (v: number) => {
    const idx = output.frames.findIndex((f) => Math.abs(f.biasV - v) < 1e-4);
    if (idx >= 0) onChangeBiasIndex(idx);
  };

  return (
    <div className="max-w-[1360px] mx-auto px-5 sm:px-8 pt-8 pb-8 space-y-10">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 pb-6 border-b border-[#E5E5E5]">
        <div>
          <p className="kicker">Module 3</p>
          <h1 className="text-2xl sm:text-3xl font-medium tracking-[-0.01em] text-[#1A1A1A] mt-1">
            Local I–V Extraction &amp; CNR Reliability Flagging
          </h1>
          <p className="font-serif text-[15px] text-[#525252] mt-1.5 prose-measure">
            Concentric aperture sampling (r₁ core versus r₂–r₃ local MoS₂ terrace annulus) with
            automated contrast-to-noise ratio flagging across the bandgap.
          </p>
        </div>

        {/* Defect Selector Tabs */}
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
      </div>

      {/* Concentric Annulus Geometry Controls + Schematic */}
      <div className="grid grid-cols-1 md:grid-cols-[200px_1fr] gap-8 items-center pb-8 border-b border-[#E5E5E5]">
        <figure className="flex flex-col items-center m-0">
          <svg viewBox="0 0 120 120" className="w-28 h-28" role="img" aria-label="Concentric annulus geometry diagram">
            <circle cx={60} cy={60} r={48} fill="#F6EBD8" stroke="#B4690E" strokeWidth={1.25} />
            <circle cx={60} cy={60} r={29} fill="#FAF9F6" stroke="#B4690E" strokeWidth={1} strokeDasharray="3 2" />
            <circle cx={60} cy={60} r={15} fill="#DCE8F5" stroke="#1D4E89" strokeWidth={1.5} />
            <text x={60} y={63} textAnchor="middle" fontSize="9" fontFamily="IBM Plex Mono, monospace" fill="#1D4E89" fontWeight="600">
              r₁
            </text>
            <text x={60} y={24} textAnchor="middle" fontSize="8" fontFamily="IBM Plex Mono, monospace" fill="#8A510B">
              r₂–r₃ bg
            </text>
          </svg>
          <span className="text-[11px] font-mono text-[#525252] mt-1.5">
            I_diff = μ(r₁) − μ(r₂..r₃)
          </span>
        </figure>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
          <div>
            <div className="flex justify-between text-xs mb-1">
              <label htmlFor="spec-r1" className="text-[#525252]">Core r₁</label>
              <span className="font-mono tabular-nums text-[#1A1A1A]">{params.r1CoreNm.toFixed(1)} nm</span>
            </div>
            <input
              id="spec-r1"
              type="range"
              min={Number(Math.max(0.3, 2.5 * (output.fovNm / 85)).toFixed(1))}
              max={Number(Math.max(2.0, 7.5 * (output.fovNm / 85)).toFixed(1))}
              step={output.fovNm <= 20 ? 0.1 : 0.5}
              value={params.r1CoreNm}
              onChange={(e) => {
                const v = Number(e.target.value);
                const gap = output.fovNm <= 20 ? 0.4 : 2.0;
                onUpdateParams({ r1CoreNm: v, r2InnerNm: Math.max(params.r2InnerNm, Number((v + gap).toFixed(1))) });
              }}
              className="w-full"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <label htmlFor="spec-r2" className="text-[#525252]">Buffer inner r₂</label>
              <span className="font-mono tabular-nums text-[#1A1A1A]">{params.r2InnerNm.toFixed(1)} nm</span>
            </div>
            <input
              id="spec-r2"
              type="range"
              min={Number(Math.max(params.r1CoreNm + (output.fovNm <= 20 ? 0.3 : 1.5), 0.8).toFixed(1))}
              max={Number(Math.max(3.5, 13.0 * (output.fovNm / 85)).toFixed(1))}
              step={output.fovNm <= 20 ? 0.1 : 0.5}
              value={params.r2InnerNm}
              onChange={(e) => {
                const v = Number(e.target.value);
                const gap = output.fovNm <= 20 ? 0.5 : 3.0;
                onUpdateParams({ r2InnerNm: v, r3OuterNm: Math.max(params.r3OuterNm, Number((v + gap).toFixed(1))) });
              }}
              className="w-full"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <label htmlFor="spec-r3" className="text-[#525252]">Annulus outer r₃</label>
              <span className="font-mono tabular-nums text-[#1A1A1A]">{params.r3OuterNm.toFixed(1)} nm</span>
            </div>
            <input
              id="spec-r3"
              type="range"
              min={Number(Math.max(params.r2InnerNm + (output.fovNm <= 20 ? 0.4 : 2.5), 1.4).toFixed(1))}
              max={Number(Math.max(4.8, 24.0 * (output.fovNm / 85)).toFixed(1))}
              step={output.fovNm <= 20 ? 0.1 : 0.5}
              value={params.r3OuterNm}
              onChange={(e) => onUpdateParams({ r3OuterNm: Number(e.target.value) })}
              className="w-full"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <label htmlFor="spec-cnr" className="text-[#525252]">CNR cutoff</label>
              <span className="font-mono tabular-nums text-[#1E3A5F] font-medium">{params.cnrThreshold.toFixed(1)}</span>
            </div>
            <input
              id="spec-cnr"
              type="range"
              min={1.0}
              max={4.0}
              step={0.2}
              value={params.cnrThreshold}
              onChange={(e) => onUpdateParams({ cnrThreshold: Number(e.target.value) })}
              className="w-full"
            />
          </div>
        </div>
      </div>

      {/* Main Spectroscopy Charts Grid */}
      {activeDefect && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-12 pb-10 border-b border-[#E5E5E5]">
          <SpectraChart
            defects={output.defects}
            activeDefectId={activeDefect.id}
            quantity="idiff"
            activeBiasV={activeFrame.biasV}
            cnrThreshold={params.cnrThreshold}
            onSelectBiasV={handleSelectBiasV}
            height={250}
            title={`Local Background-Subtracted I_diff(V) Across All Defects`}
            yAxisLabel={`I_diff (${output.currentUnit})`}
            figureLabel="Figure 1."
            caption={`Differential current curves extracted across all tracked sites, with ${activeDefect.label} emphasized. Error bars show Scan 1 / Scan 2 half-spread (±SEM); hollow diamonds mark local ±20 nA amplifier saturation.`}
          />

          <SpectraChart
            defects={[activeDefect]}
            activeDefectId={activeDefect.id}
            quantity="raw_pair"
            activeBiasV={activeFrame.biasV}
            cnrThreshold={params.cnrThreshold}
            onSelectBiasV={handleSelectBiasV}
            height={250}
            title={`Core I_defect(V) vs. Local Terrace I_bg(V) · ${activeDefect.label}`}
            yAxisLabel={`Current (${output.currentUnit})`}
            figureLabel="Figure 2."
            caption={`Raw core current averaged inside r₁ = ${params.r1CoreNm.toFixed(1)} nm compared directly against the surrounding MoS₂ terrace background (r₂–r₃).`}
          />

          <div className="lg:col-span-2 pt-2">
            <SpectraChart
              defects={[activeDefect]}
              activeDefectId={activeDefect.id}
              quantity="cnr"
              activeBiasV={activeFrame.biasV}
              cnrThreshold={params.cnrThreshold}
              onSelectBiasV={handleSelectBiasV}
              height={220}
              viewWidth={1180}
              title={`Contrast-to-Noise Ratio CNR(V) = |μ_defect − μ_bg| / σ_bg · ${activeDefect.label}`}
              yAxisLabel="CNR"
              showUnreliableShading={false}
              figureLabel="Figure 3."
              caption={`Bias-resolved contrast-to-noise ratio for ${activeDefect.label}. The dashed horizontal line marks the active reliability cutoff (CNR = ${params.cnrThreshold.toFixed(1)}).`}
            />
          </div>
        </div>
      )}

      {/* 2D Azimuthal Radial Profile Heatmap I(r, V) */}
      {activeDefect && (
        <div className="pb-10 border-b border-[#E5E5E5]">
          <RadialProfileHeatmap
            frames={output.frames}
            defects={output.defects}
            defect={activeDefect}
            fovNm={output.fovNm}
            params={params}
            colormap={colormap}
            activeBiasV={activeFrame.biasV}
            onSelectBiasV={handleSelectBiasV}
            figureLabel="Figure 4."
          />
        </div>
      )}

      {/* Automated Reliability & Overlap Audit Table */}
      <div>
        <div className="mb-3">
          <p className="kicker text-[10.5px]">Table 1</p>
          <h2 className="font-serif text-xl font-medium text-[#1A1A1A] mt-0.5">
            Automated Reliability &amp; Overlap Audit (CNR ≥ {params.cnrThreshold.toFixed(1)})
          </h2>
        </div>
        <div className="overflow-x-auto">
          <table className="booktabs">
            <thead>
              <tr>
                <th>Defect</th>
                <th className="num">Reliable Biases</th>
                <th>Flagged Unreliable Bias Intervals</th>
                <th>Annulus Overlap Status</th>
              </tr>
            </thead>
            <tbody>
              {output.defects.map((d) => (
                <tr key={d.id}>
                  <td className="font-mono font-medium text-[#1A1A1A] whitespace-nowrap">
                    <span
                      className="w-2 h-2 inline-block mr-2 align-middle"
                      style={{ backgroundColor: d.color }}
                    />
                    {d.label} ({d.masterXNm.toFixed(1)}, {d.masterYNm.toFixed(1)} nm)
                  </td>
                  <td className="num whitespace-nowrap">
                    {d.reliableCount}/{output.biasCount} ({Math.round((d.reliableCount / output.biasCount) * 100)}%)
                    {output.currentUnit === 'nA' && (() => {
                      const satN = d.spectrum.filter((s) => s.localSaturated).length;
                      return satN > 0 ? (
                        <span className="ml-1.5 text-[10.5px] text-[#C4452B]">· {satN} sat</span>
                      ) : null;
                    })()}
                  </td>
                  <td className="font-mono tabular-nums text-[#8A510B]">
                    {d.unreliableRanges.length === 0
                      ? 'None (all voltages reliable)'
                      : d.unreliableRanges
                          .map(
                            (r) =>
                              `[${r.startV >= 0 ? '+' : ''}${r.startV.toFixed(1)} V, ${r.endV >= 0 ? '+' : ''}${r.endV.toFixed(1)} V]`
                          )
                          .join(' · ')}
                  </td>
                  <td className="whitespace-nowrap">
                    {d.overlappingNeighborIds.length > 0 ? (
                      <span className="text-[#B4690E] font-medium">
                        Excluded {d.overlappingNeighborIds.join(', ')} from annulus
                      </span>
                    ) : (
                      <span className="text-[#0F766E]">Clean local annulus</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Forward vs. Reverse Sweep Hysteresis Comparison */}
      <section className="pt-8 border-t border-[#E5E5E5] space-y-6">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <p className="kicker text-[10.5px]">Sweep Reproducibility</p>
            <h2 className="font-serif text-xl sm:text-2xl font-medium text-[#1A1A1A] mt-0.5">
              Forward vs. Reverse Sweep Hysteresis
            </h2>
            <p className="font-serif text-[14.5px] text-[#525252] mt-1 prose-measure">
              Align a companion sweep (e.g., Dataset 3 ↔ 4 or a second .ibw folder for Dataset 1 ↔ 2)
              onto the active master map to separate reproducible in-gap states from tip or charging hysteresis.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {BUNDLED_DATASETS.map((ds) => (
              <button
                key={ds.id}
                type="button"
                disabled={isLoadingCompare}
                onClick={() => onLoadCompareBundled(ds.id)}
                className="px-2.5 py-1.5 text-[11px] font-mono border border-[#C9C6BE] text-[#1A1A1A] hover:border-[#1E3A5F] hover:text-[#1E3A5F] disabled:opacity-40 transition-colors whitespace-nowrap"
              >
                vs. {ds.shortLabel} ({ds.fovNm} nm)
              </button>
            ))}
            <input
              ref={compareFileRef}
              type="file"
              accept=".ibw"
              multiple
              className="hidden"
              onChange={(e) => {
                if (e.target.files && e.target.files.length > 0) {
                  onLoadCompareIbw(e.target.files);
                }
                e.target.value = '';
              }}
            />
            <button
              type="button"
              disabled={isLoadingCompare}
              onClick={() => compareFileRef.current?.click()}
              className="px-3 py-1.5 text-[11px] font-medium border border-[#1A1A1A] text-[#1A1A1A] hover:bg-[#1E3A5F] hover:text-white hover:border-[#1E3A5F] disabled:opacity-40 transition-colors whitespace-nowrap"
            >
              {isLoadingCompare ? 'Loading…' : 'Compare .ibw Folder'}
            </button>
            {compareOutput && (
              <button
                type="button"
                onClick={onClearCompare}
                className="px-2.5 py-1.5 text-[11px] text-[#525252] hover:text-[#C4452B] transition-colors"
              >
                Clear
              </button>
            )}
          </div>
        </div>

        {compareError && (
          <p className="text-xs text-[#C4452B] font-mono border-l-2 border-[#C4452B] pl-3">
            {compareError}
          </p>
        )}

        {hysteresis && !hysteresis.compatible && (
          <p className="text-xs text-[#8A510B] bg-[#F6EBD8]/60 border border-[#E2C99E] px-4 py-3">
            {hysteresis.incompatibilityReason}
          </p>
        )}

        {hysteresis && hysteresis.compatible && compareOutput && (
          <div className="space-y-6">
            {hysteresis.unitMismatch && (
              <p className="text-xs text-[#8A510B] bg-[#F6EBD8]/60 border border-[#E2C99E] px-4 py-2.5">
                Unit mismatch: active sweep is in <span className="font-mono">{output.currentUnit}</span> while
                comparison sweep is in <span className="font-mono">{compareOutput.currentUnit}</span>. Compare
                two raw .ibw stacks for quantitative hysteresis in nA.
              </p>
            )}

            <div className="flex flex-wrap items-center justify-between gap-4 text-xs font-mono text-[#525252] border-y border-[#E5E5E5] py-2.5">
              <div className="flex flex-wrap items-center gap-4">
                <span>
                  <strong className="text-[#1D4E89]">A:</strong> {datasetLabel} ({sweepArrow(output.sweepOrder)})
                </span>
                <span>
                  <strong className="text-[#C4452B]">B:</strong> {compareLabel} ({sweepArrow(compareOutput.sweepOrder)})
                </span>
              </div>
              <span>
                Master shift: Δx {hysteresis.shiftDxNm >= 0 ? '+' : ''}{hysteresis.shiftDxNm.toFixed(2)} nm, Δy{' '}
                {hysteresis.shiftDyNm >= 0 ? '+' : ''}{hysteresis.shiftDyNm.toFixed(2)} nm (q={hysteresis.alignmentQuality.toFixed(2)})
              </span>
            </div>

            {hysteresis.pairs.length === 0 ? (
              <p className="text-sm font-serif text-[#525252]">
                No corresponding defects matched within the aligned overlap window between Sweep A and Sweep B.
              </p>
            ) : (
              activePair && (() => {
                const pts = activePair.points;
                const w = 1080;
                const hMain = 230;
                const hRes = 120;
                const padL = 56;
                const padR = 30;
                const padT = 16;
                const padB = 30;
                const pW = w - padL - padR;
                const pH = hMain - padT - padB;
                const rH = hRes - 14 - 26;

                let minV = -2.0;
                let maxV = 2.0;
                let minY = Infinity;
                let maxY = -Infinity;
                let maxAbsD = 0.05;
                for (const p of pts) {
                  if (p.biasV < minV) minV = p.biasV;
                  if (p.biasV > maxV) maxV = p.biasV;
                  minY = Math.min(minY, p.iDiffA, p.iDiffB);
                  maxY = Math.max(maxY, p.iDiffA, p.iDiffB);
                  maxAbsD = Math.max(maxAbsD, Math.abs(p.deltaHyst));
                }
                if (!isFinite(minY) || Math.abs(maxY - minY) < 1e-4) {
                  minY = -0.5;
                  maxY = 0.5;
                }
                const yPad = (maxY - minY) * 0.14;
                const yLo = minY - yPad;
                const yHi = maxY + yPad;
                const dLim = maxAbsD * 1.2;

                const xs = (v: number) => padL + ((v - minV) / Math.max(0.1, maxV - minV)) * pW;
                const ys = (y: number) => padT + pH - ((y - yLo) / Math.max(1e-6, yHi - yLo)) * pH;
                const yrs = (d: number) => 14 + rH - ((d + dLim) / (2 * dLim)) * rH;

                const pathA = pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${xs(p.biasV)} ${ys(p.iDiffA)}`).join(' ');
                const pathB = pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${xs(p.biasV)} ${ys(p.iDiffB)}`).join(' ');
                const loopArea =
                  pts.length >= 2
                    ? `${pathA} ${[...pts].reverse().map((p) => `L ${xs(p.biasV)} ${ys(p.iDiffB)}`).join(' ')} Z`
                    : '';
                const xTicks = [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2].filter(
                  (t) => t >= minV - 1e-3 && t <= maxV + 1e-3
                );

                return (
                  <div className="space-y-5">
                    {hysteresis.pairs.length > 1 && (
                      <div className="flex flex-wrap items-center gap-2">
                        {hysteresis.pairs.map((pr) => (
                          <button
                            key={pr.id}
                            type="button"
                            onClick={() => setSelectedPairId(pr.id)}
                            className={`px-3 py-1 text-xs font-mono border transition-colors ${
                              pr.id === activePair.id
                                ? 'bg-[#1E3A5F] text-white border-[#1E3A5F]'
                                : 'border-[#C9C6BE] text-[#525252] hover:text-[#1A1A1A]'
                            }`}
                          >
                            {pr.defectA.id} ↔ {pr.defectB.id} (Δr = {pr.matchDistanceNm.toFixed(1)} nm)
                          </button>
                        ))}
                      </div>
                    )}

                    <div className="grid grid-cols-2 lg:grid-cols-4 gap-6">
                      <div>
                        <div className="kicker text-[10px]">Matched Pair</div>
                        <div className="text-lg font-mono text-[#1A1A1A] mt-1">
                          {activePair.defectA.id} ↔ {activePair.defectB.id}
                        </div>
                        <div className="text-[11px] font-mono text-[#525252]">
                          Δr = {activePair.matchDistanceNm.toFixed(2)} nm · {activePair.overlapCount} biases
                        </div>
                      </div>
                      <div>
                        <div className="kicker text-[10px]">RMS Hysteresis</div>
                        <div className="text-lg font-mono tabular-nums text-[#1A1A1A] mt-1">
                          {activePair.rmsHysteresis.toFixed(3)}{' '}
                          <span className="text-xs text-[#525252]">{output.currentUnit}</span>
                        </div>
                      </div>
                      <div>
                        <div className="kicker text-[10px]">Max |ΔI_hyst|</div>
                        <div className="text-lg font-mono tabular-nums text-[#C4452B] mt-1">
                          {activePair.maxAbsHysteresis.toFixed(3)}{' '}
                          <span className="text-xs text-[#525252]">
                            at {activePair.maxHysteresisBiasV >= 0 ? '+' : ''}{activePair.maxHysteresisBiasV.toFixed(1)} V
                          </span>
                        </div>
                      </div>
                      <div>
                        <div className="kicker text-[10px]">Pearson r (A vs. B)</div>
                        <div className="text-lg font-mono tabular-nums text-[#0F766E] mt-1">
                          {activePair.pearsonR !== null ? activePair.pearsonR.toFixed(3) : '—'}
                        </div>
                      </div>
                    </div>

                    <div className="space-y-3">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[12px] font-medium text-[#1A1A1A]">
                          Overlaid I_diff(V) · {activePair.defectA.id} (solid cobalt) vs. {activePair.defectB.id} (dashed vermilion)
                        </span>
                        <div className="inline-flex items-center border border-[#C9C6BE] divide-x divide-[#C9C6BE] shrink-0">
                          <button
                            type="button"
                            onClick={() => {
                              if (!hysteresisSvgRef.current) return;
                              exportSvgElement(
                                hysteresisSvgRef.current,
                                `mos2_hysteresis_${activePair.defectA.id}_vs_${activePair.defectB.id}.svg`,
                                'svg'
                              );
                            }}
                            className="px-1.5 py-0.5 text-[10px] font-mono text-[#525252] hover:text-[#1A1A1A] hover:bg-[#F3F1EC] transition-colors"
                            title="Download hysteresis chart as SVG"
                          >
                            SVG
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              if (!hysteresisSvgRef.current) return;
                              exportSvgElement(
                                hysteresisSvgRef.current,
                                `mos2_hysteresis_${activePair.defectA.id}_vs_${activePair.defectB.id}.png`,
                                'png',
                                2
                              );
                            }}
                            className="px-1.5 py-0.5 text-[10px] font-mono text-[#525252] hover:text-[#1A1A1A] hover:bg-[#F3F1EC] transition-colors"
                            title="Download hysteresis chart as 2× PNG"
                          >
                            PNG
                          </button>
                        </div>
                      </div>
                      <svg ref={hysteresisSvgRef} viewBox={`0 0 ${w} ${hMain}`} className="w-full h-auto overflow-visible" role="img" aria-label="Overlaid forward and reverse I_diff curves">
                        <line x1={padL} y1={ys(0)} x2={w - padR} y2={ys(0)} stroke="#C9C6BE" strokeDasharray="3 2" strokeWidth={0.85} />
                        <line x1={xs(0)} y1={padT} x2={xs(0)} y2={padT + pH} stroke="#E5E5E5" strokeWidth={0.75} />
                        {loopArea && <path d={loopArea} fill="#1E3A5F" opacity={0.09} />}
                        <path d={pathA} fill="none" stroke="#1D4E89" strokeWidth={1.85} />
                        <path d={pathB} fill="none" stroke="#C4452B" strokeWidth={1.65} strokeDasharray="4.5 2.5" />
                        <line x1={xs(activeFrame.biasV)} y1={padT} x2={xs(activeFrame.biasV)} y2={padT + pH} stroke="#1A1A1A" strokeWidth={0.85} />
                        {[yLo, 0.5 * (yLo + yHi), yHi].map((yt, i) => (
                          <text key={i} x={padL - 7} y={ys(yt) + 3} textAnchor="end" fontSize="9.5" fontFamily="IBM Plex Mono, monospace" fill="#525252">
                            {yt.toFixed(2)}
                          </text>
                        ))}
                        {xTicks.map((xt) => (
                          <text key={xt} x={xs(xt)} y={padT + pH + 16} textAnchor="middle" fontSize="9.5" fontFamily="IBM Plex Mono, monospace" fill="#525252">
                            {xt > 0 ? `+${xt.toFixed(1)}` : xt.toFixed(1)}
                          </text>
                        ))}
                        <text x={14} y={padT + pH / 2} textAnchor="middle" fontSize="10" fill="#525252" transform={`rotate(-90 14 ${padT + pH / 2})`}>
                          I_diff ({output.currentUnit})
                        </text>
                        <line x1={padL} y1={padT + pH} x2={w - padR} y2={padT + pH} stroke="#1A1A1A" strokeWidth={0.8} />
                        <line x1={padL} y1={padT} x2={padL} y2={padT + pH} stroke="#1A1A1A" strokeWidth={0.8} />
                      </svg>

                      <svg viewBox={`0 0 ${w} ${hRes}`} className="w-full h-auto overflow-visible" role="img" aria-label="Hysteresis residual ΔI_A minus ΔI_B">
                        <line x1={padL} y1={yrs(0)} x2={w - padR} y2={yrs(0)} stroke="#1A1A1A" strokeWidth={0.75} />
                        {pts.map((p) => {
                          const x = xs(p.biasV);
                          const y0 = yrs(0);
                          const y1 = yrs(p.deltaHyst);
                          const bw = Math.max(3, (pW / Math.max(1, pts.length)) * 0.58);
                          return (
                            <rect
                              key={p.biasV}
                              x={x - bw / 2}
                              y={Math.min(y0, y1)}
                              width={bw}
                              height={Math.max(1, Math.abs(y1 - y0))}
                              fill={p.deltaHyst >= 0 ? '#1D4E89' : '#C4452B'}
                              opacity={p.saturated ? 0.35 : 0.8}
                              className="cursor-pointer"
                              onClick={() => handleSelectBiasV(p.biasV)}
                            />
                          );
                        })}
                        <text x={padL - 7} y={yrs(dLim) + 3} textAnchor="end" fontSize="9" fontFamily="IBM Plex Mono, monospace" fill="#525252">
                          +{dLim.toFixed(2)}
                        </text>
                        <text x={padL - 7} y={yrs(-dLim) + 3} textAnchor="end" fontSize="9" fontFamily="IBM Plex Mono, monospace" fill="#525252">
                          -{dLim.toFixed(2)}
                        </text>
                        <text x={14} y={14 + rH / 2} textAnchor="middle" fontSize="9.5" fill="#525252" transform={`rotate(-90 14 ${14 + rH / 2})`}>
                          ΔI (A − B)
                        </text>
                        <text x={padL + pW / 2} y={hRes - 4} textAnchor="middle" fontSize="9.5" fill="#525252">
                          Sample Bias V (V) — click any bar to inspect frame
                        </text>
                      </svg>
                    </div>
                  </div>
                );
              })()
            )}
          </div>
        )}
      </section>
    </div>
  );
}
