import React, { useRef } from 'react';
import { ChevronLeft, ChevronRight, Pause, Play, Trash2 } from 'lucide-react';
import { BUNDLED_DATASETS } from '../data/manifest';
import type {
  BundledDatasetId,
  ColormapName,
  MasterProjectionMode,
  PipelineOutput,
  PipelineParams,
  ViewportLayerMode,
} from '../pipeline/types';
import { CafmCanvas } from './CafmCanvas';
import { DefectFilmstrip } from './DefectFilmstrip';
import { SpectraChart } from './SpectraChart';

interface ExplorerViewProps {
  output: PipelineOutput;
  params: PipelineParams;
  onUpdateParams: (patch: Partial<PipelineParams>) => void;
  onResetParams: () => void;
  biasIndex: number;
  onChangeBiasIndex: (idx: number) => void;
  isPlaying: boolean;
  onTogglePlay: () => void;
  layerMode: ViewportLayerMode;
  onChangeLayerMode: (mode: ViewportLayerMode) => void;
  colormap: ColormapName;
  onChangeColormap: (c: ColormapName) => void;
  showAnnuli: boolean;
  onToggleAnnuli: () => void;
  probeMode: boolean;
  onToggleProbeMode: () => void;
  selectedDefectId: string | null;
  onSelectDefect: (id: string) => void;
  onAddManualProbe: (xNm: number, yNm: number) => void;
  onRemoveManualProbe: (id: string) => void;
  onUploadFiles: (files: FileList) => void;
  onOpenIbwStudio: () => void;
  datasetLabel: string;
  activeSource: 'ibw' | 'png';
  activeBundledId: BundledDatasetId;
  onSelectBundledDataset: (id: BundledDatasetId) => void;
  isLoadingPng: boolean;
}

const BASE_LAYER_TABS: Array<{ id: ViewportLayerMode; label: string }> = [
  { id: 'aligned', label: 'Aligned Stack' },
  { id: 'raw1', label: 'Raw Scan 1' },
  { id: 'raw2', label: 'Raw Scan 2' },
  { id: 'master', label: 'Master Map' },
];

const MASTER_MODES: Array<{ id: MasterProjectionMode; label: string }> = [
  { id: 'std', label: 'Std. Dev' },
  { id: 'range', label: 'Max–Min' },
  { id: 'pca', label: 'PCA PC1' },
  { id: 'dog', label: 'DoG' },
];

export function ExplorerView({
  output,
  params,
  onUpdateParams,
  onResetParams,
  biasIndex,
  onChangeBiasIndex,
  isPlaying,
  onTogglePlay,
  layerMode,
  onChangeLayerMode,
  colormap,
  onChangeColormap,
  showAnnuli,
  onToggleAnnuli,
  probeMode,
  onToggleProbeMode,
  selectedDefectId,
  onSelectDefect,
  onAddManualProbe,
  onRemoveManualProbe,
  onUploadFiles,
  onOpenIbwStudio,
  datasetLabel,
  activeSource,
  activeBundledId,
  onSelectBundledDataset,
  isLoadingPng,
}: ExplorerViewProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const activeFrame = output.frames[biasIndex] ?? output.frames[0];
  const activeDefect =
    output.defects.find((d) => d.id === selectedDefectId) ?? output.defects[0] ?? null;

  const layerTabs: Array<{ id: ViewportLayerMode; label: string }> = output.hasTopography
    ? [...BASE_LAYER_TABS, { id: 'topography', label: 'Topography (nm)' }]
    : BASE_LAYER_TABS;

  const effectiveLayer: ViewportLayerMode =
    layerMode === 'topography' && !activeFrame.topoAlignedNm ? 'aligned' : layerMode;

  const topoDisplay = React.useMemo(() => {
    if (!activeFrame.topoAlignedNm) return null;
    const src = activeFrame.topoAlignedNm;
    let mn = Infinity;
    let mx = -Infinity;
    for (let i = 0; i < src.length; i++) {
      if (src[i] < mn) mn = src[i];
      if (src[i] > mx) mx = src[i];
    }
    const span = Math.max(mx - mn, 1e-6);
    const out = new Float32Array(src.length);
    for (let i = 0; i < src.length; i++) out[i] = (src[i] - mn) / span;
    return out;
  }, [activeFrame.topoAlignedNm]);

  const canvasData =
    effectiveLayer === 'aligned'
      ? activeFrame.aligned
      : effectiveLayer === 'raw1'
        ? activeFrame.raw1
        : effectiveLayer === 'raw2'
          ? activeFrame.raw2
          : effectiveLayer === 'topography' && topoDisplay
            ? topoDisplay
            : output.masterMaps[params.masterProjection];

  const biasSign = activeFrame.biasV >= 0 ? '+' : '';
  const canvasTitle =
    effectiveLayer === 'master'
      ? `Global Master Projection (${MASTER_MODES.find((m) => m.id === params.masterProjection)?.label})`
      : `${layerTabs.find((t) => t.id === effectiveLayer)?.label} · V_bias = ${biasSign}${activeFrame.biasV.toFixed(2)} V`;

  const canvasSubtitle =
    effectiveLayer === 'master'
      ? `Collapsed across ${output.biasCount} biases · PCA PC1 ${(output.masterMaps.pcaExplainedVarianceRatio * 100).toFixed(1)}% variance`
      : `Δx ${activeFrame.drift.cumDxNm >= 0 ? '+' : ''}${activeFrame.drift.cumDxNm.toFixed(2)} nm · Δy ${activeFrame.drift.cumDyNm >= 0 ? '+' : ''}${activeFrame.drift.cumDyNm.toFixed(2)} nm · ${
          activeFrame.drift.registrationSource === 'topography'
            ? 'Topo-locked'
            : activeFrame.drift.interpolated
              ? 'Interpolated gap'
              : `Conf ${activeFrame.drift.interConfidence.toFixed(2)}`
        }${activeFrame.isSaturated ? ' · ±20 nA rail' : ''}`;

  const handleSelectBiasByVoltage = (v: number) => {
    const idx = output.frames.findIndex((f) => Math.abs(f.biasV - v) < 1e-4);
    if (idx >= 0) onChangeBiasIndex(idx);
  };

  const activeSpecPoint = activeDefect?.spectrum[biasIndex];
  const unitLabel = output.currentUnit === 'nA' ? 'nA' : 'norm';
  const isHighMag = output.fovNm <= 20;
  const r1Min = isHighMag ? 0.4 : 2.5;
  const r1Max = isHighMag ? 2.8 : 7.5;
  const r3Min = isHighMag ? 2.6 : 11.0;
  const r3Max = isHighMag ? 5.2 : 22.0;
  const sliderStep = isHighMag ? 0.1 : 0.5;

  const firstBiasV = output.frames[0]?.biasV ?? 2.0;
  const midBiasV = output.frames[Math.floor(output.frames.length / 2)]?.biasV ?? 0.0;
  const lastBiasV = output.frames[output.frames.length - 1]?.biasV ?? -2.0;
  const fmtV = (v: number) => `${v > 0 ? '+' : ''}${v.toFixed(2)} V`;

  return (
    <div className="max-w-[1360px] mx-auto px-5 sm:px-8 pt-8 pb-8">
      {/* Editorial Section Header */}
      <div className="flex flex-wrap items-end justify-between gap-5 pb-6 border-b border-[#E5E5E5]">
        <div>
          <p className="kicker">Interactive Workbench</p>
          <h1 className="text-2xl sm:text-3xl font-medium tracking-[-0.01em] text-[#1A1A1A] mt-1">
            Bias-Dependent Defect Explorer
          </h1>
          <p className="text-xs text-[#525252] mt-1.5 font-mono tabular-nums">
            {datasetLabel} · {output.frameCount} scans · {output.biasCount} biases ·{' '}
            {output.fovNm.toFixed(0)} nm FOV ·{' '}
            {output.sweepOrder === 'ascending' ? 'Reverse sweep' : 'Forward sweep'} ·{' '}
            {output.defects.length} tracked · {unitLabel}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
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
                  {ds.shortLabel}
                </button>
              );
            })}
          </div>
          <button
            type="button"
            onClick={onOpenIbwStudio}
            className="px-3 py-1.5 text-xs font-medium text-white bg-[#1E3A5F] hover:bg-[#152B47] transition-colors whitespace-nowrap"
          >
            Upload .ibw
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept="image/png,image/jpeg"
            multiple
            className="hidden"
            onChange={(e) => {
              if (e.target.files && e.target.files.length > 0) {
                onUploadFiles(e.target.files);
                e.target.value = '';
              }
            }}
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="px-3 py-1.5 text-xs text-[#1A1A1A] border border-[#C9C6BE] hover:border-[#1A1A1A] transition-colors whitespace-nowrap"
          >
            Upload PNG
          </button>
          <button
            type="button"
            onClick={onResetParams}
            className="text-xs text-[#525252] hover:text-[#1A1A1A] underline underline-offset-4 decoration-[#C9C6BE] whitespace-nowrap"
          >
            Reset
          </button>
        </div>
      </div>

      {/* Asymmetric Split Console: Hairline Control Rail + Wide Breakout Stage */}
      <div className="grid grid-cols-1 lg:grid-cols-[272px_1fr] gap-10 pt-8 items-start">
        {/* Left Control Column */}
        <aside className="lg:pr-8 lg:border-r border-[#E5E5E5] divide-y divide-[#E5E5E5]">
          {/* Bias Sweep Scrubber */}
          <section className="pb-6">
            <div className="flex items-baseline justify-between mb-2">
              <label htmlFor="bias-scrubber" className="kicker text-[10.5px]">
                Sample Bias
              </label>
              <span className="text-xl font-mono font-medium tabular-nums text-[#1E3A5F]">
                {biasSign}{activeFrame.biasV.toFixed(2)}{' '}
                <span className="text-xs text-[#525252] font-normal">V</span>
              </span>
            </div>

            <input
              id="bias-scrubber"
              type="range"
              min={0}
              max={output.frames.length - 1}
              step={1}
              value={biasIndex}
              onChange={(e) => onChangeBiasIndex(Number(e.target.value))}
              className="w-full"
            />

            <div className="flex items-center justify-between text-[10.5px] font-mono tabular-nums text-[#6E6E6E] mt-1 mb-3.5">
              <span>{fmtV(firstBiasV)}</span>
              <span>{fmtV(midBiasV)}</span>
              <span>{fmtV(lastBiasV)}</span>
            </div>

            <div className="flex items-center border border-[#C9C6BE] divide-x divide-[#C9C6BE]">
              <button
                type="button"
                onClick={() => onChangeBiasIndex(Math.max(0, biasIndex - 1))}
                disabled={biasIndex === 0}
                aria-label="Previous bias frame"
                className="p-2 text-[#1A1A1A] hover:bg-[#F3F1EC] disabled:opacity-35 transition-colors"
              >
                <ChevronLeft className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={onTogglePlay}
                className="flex-1 inline-flex items-center justify-center gap-1.5 py-1.5 px-3 text-xs font-medium text-[#1A1A1A] hover:bg-[#F3F1EC] transition-colors whitespace-nowrap"
              >
                {isPlaying ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
                {isPlaying ? 'Pause' : 'Play sweep'}
              </button>
              <button
                type="button"
                onClick={() => onChangeBiasIndex(Math.min(output.frames.length - 1, biasIndex + 1))}
                disabled={biasIndex === output.frames.length - 1}
                aria-label="Next bias frame"
                className="p-2 text-[#1A1A1A] hover:bg-[#F3F1EC] disabled:opacity-35 transition-colors"
              >
                <ChevronRight className="w-3.5 h-3.5" />
              </button>
            </div>
            <p className="mt-2 text-center text-[10px] font-mono text-[#6E6E6E]">
              ←/→ step · Space play
            </p>
          </section>

          {/* Module 1 & Display Controls */}
          <section className="py-6 space-y-3.5">
            <h2 className="kicker text-[10.5px] font-sans">1. Conditioning &amp; Display</h2>

            <label className="flex items-center justify-between gap-2 text-xs text-[#1A1A1A]">
              <span>Horizontal line destriping</span>
              <input
                type="checkbox"
                checked={params.destripe}
                onChange={(e) => onUpdateParams({ destripe: e.target.checked })}
                className="w-3.5 h-3.5 accent-[#1E3A5F]"
              />
            </label>

            <div className="flex items-center justify-between gap-3">
              <label htmlFor="colormap-select" className="text-xs text-[#1A1A1A]">
                Colormap
              </label>
              <select
                id="colormap-select"
                value={colormap}
                onChange={(e) => onChangeColormap(e.target.value as ColormapName)}
                className="text-xs font-mono bg-[#FFFFFF] border border-[#C9C6BE] px-2 py-1 text-[#1A1A1A]"
              >
                <option value="hot">Hot (cAFM)</option>
                <option value="inferno">Inferno</option>
                <option value="viridis">Viridis</option>
                <option value="grayscale">Grayscale</option>
              </select>
            </div>
          </section>

          {/* Module 2 Controls */}
          <section className="py-6 space-y-3.5">
            <h2 className="kicker text-[10.5px] font-sans">2. Master Map &amp; Detection</h2>

            <div className="grid grid-cols-2 border-t border-l border-[#C9C6BE]">
              {MASTER_MODES.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => onUpdateParams({ masterProjection: m.id })}
                  className={`py-1.5 px-2 text-xs border-r border-b border-[#C9C6BE] transition-colors whitespace-nowrap ${
                    params.masterProjection === m.id
                      ? 'bg-[#1E3A5F] text-white font-medium'
                      : 'text-[#525252] hover:text-[#1A1A1A]'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <label htmlFor="dog-threshold" className="text-[#525252]">
                  DoG sensitivity
                </label>
                <span className="font-mono tabular-nums text-[#1A1A1A]">
                  {params.detectionThresholdSigma.toFixed(1)} σ
                </span>
              </div>
              <input
                id="dog-threshold"
                type="range"
                min={1.8}
                max={4.5}
                step={0.1}
                value={params.detectionThresholdSigma}
                onChange={(e) => onUpdateParams({ detectionThresholdSigma: Number(e.target.value) })}
                className="w-full"
              />
            </div>
          </section>

          {/* Module 3 Controls */}
          <section className="pt-6 space-y-3.5">
            <h2 className="kicker text-[10.5px] font-sans">3. Concentric Annulus &amp; CNR</h2>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <label htmlFor="r1-slider" className="text-[#525252]">Core aperture r₁</label>
                <span className="font-mono tabular-nums text-[#1A1A1A]">{params.r1CoreNm.toFixed(1)} nm</span>
              </div>
              <input
                id="r1-slider"
                type="range"
                min={r1Min}
                max={r1Max}
                step={sliderStep}
                value={params.r1CoreNm}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  onUpdateParams({
                    r1CoreNm: v,
                    r2InnerNm: Math.max(params.r2InnerNm, Number((v + sliderStep * 3).toFixed(1))),
                  });
                }}
                className="w-full"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <label htmlFor="r3-slider" className="text-[#525252]">Background outer r₃</label>
                <span className="font-mono tabular-nums text-[#1A1A1A]">{params.r3OuterNm.toFixed(1)} nm</span>
              </div>
              <input
                id="r3-slider"
                type="range"
                min={r3Min}
                max={r3Max}
                step={sliderStep}
                value={params.r3OuterNm}
                onChange={(e) => onUpdateParams({ r3OuterNm: Number(e.target.value) })}
                className="w-full"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <label htmlFor="cnr-slider" className="text-[#525252]">CNR reliability cutoff</label>
                <span className="font-mono tabular-nums text-[#1A1A1A]">{params.cnrThreshold.toFixed(1)}</span>
              </div>
              <input
                id="cnr-slider"
                type="range"
                min={1.0}
                max={4.0}
                step={0.2}
                value={params.cnrThreshold}
                onChange={(e) => onUpdateParams({ cnrThreshold: Number(e.target.value) })}
                className="w-full"
              />
            </div>
          </section>
        </aside>

        {/* Main Stage: Spatial Viewport + Synchronized Defect Readout & Live I-V */}
        <div className="space-y-8 min-w-0">
          {/* Viewport Mode Bar */}
          <div className="flex flex-wrap items-baseline justify-between gap-4 border-b border-[#E5E5E5]">
            <div className="flex items-center gap-6 overflow-x-auto">
              {layerTabs.map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => onChangeLayerMode(tab.id)}
                  className={`pb-2.5 text-[13px] border-b-[1.5px] -mb-[1px] transition-colors whitespace-nowrap shrink-0 ${
                    effectiveLayer === tab.id
                      ? 'border-[#1E3A5F] text-[#1E3A5F] font-medium'
                      : 'border-transparent text-[#525252] hover:text-[#1A1A1A]'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-3 pb-2">
              <button
                type="button"
                onClick={onToggleAnnuli}
                className={`px-2.5 py-1 text-xs border transition-colors whitespace-nowrap ${
                  showAnnuli
                    ? 'bg-[#1A1A1A] text-white border-[#1A1A1A]'
                    : 'text-[#525252] border-[#C9C6BE] hover:text-[#1A1A1A]'
                }`}
              >
                {showAnnuli ? 'Annuli: On' : 'Annuli: Off'}
              </button>
              <button
                type="button"
                onClick={onToggleProbeMode}
                className={`px-2.5 py-1 text-xs border transition-colors whitespace-nowrap ${
                  probeMode
                    ? 'bg-[#1E3A5F] text-white border-[#1E3A5F]'
                    : 'text-[#525252] border-[#C9C6BE] hover:text-[#1A1A1A]'
                }`}
              >
                {probeMode ? 'Cancel probe' : '+ Add probe'}
              </button>
            </div>
          </div>

          {/* 2-Column Main Inspection Split */}
          <div className="grid grid-cols-1 xl:grid-cols-[minmax(360px,460px)_1fr] gap-10 items-start">
            <figure className="m-0">
              <CafmCanvas
                data={canvasData}
                size={output.size}
                fovNm={output.fovNm}
                colormap={colormap}
                biasIndex={biasIndex}
                title={canvasTitle}
                subtitle={canvasSubtitle}
                defects={output.defects}
                selectedDefectId={activeDefect?.id ?? null}
                onSelectDefect={onSelectDefect}
                showAnnuli={showAnnuli}
                r1CoreNm={params.r1CoreNm}
                r2InnerNm={params.r2InnerNm}
                r3OuterNm={params.r3OuterNm}
                probeMode={probeMode}
                onAddManualProbe={onAddManualProbe}
              />
              <figcaption className="fig-caption">
                <strong>Figure 1.</strong>{' '}
                {effectiveLayer === 'master'
                  ? `Collapsed global master projection across ${output.biasCount} bias steps over ${output.fovNm.toFixed(0)} × ${output.fovNm.toFixed(0)} nm².`
                  : `Registered cAFM current map at V_bias = ${biasSign}${activeFrame.biasV.toFixed(2)} V. Dashed inner and solid outer circles denote the local terrace background annulus (r₂ = ${params.r2InnerNm.toFixed(1)} nm, r₃ = ${params.r3OuterNm.toFixed(1)} nm).`}
              </figcaption>
            </figure>

            {/* Right Column: Live Synchronized Local I-V + Defect Table */}
            <div className="space-y-8 min-w-0">
              {activeDefect ? (
                <>
                  {/* Active Defect Numeric Strip */}
                  <div className="pb-6 border-b border-[#E5E5E5]">
                    <div className="flex flex-wrap items-baseline justify-between gap-2">
                      <div>
                        <h2 className="font-serif text-xl font-medium text-[#1A1A1A]">
                          {activeDefect.label} — {activeDefect.clusterLabel}
                        </h2>
                        <p className="text-xs font-mono tabular-nums text-[#525252] mt-1">
                          ({activeDefect.masterXNm.toFixed(1)}, {activeDefect.masterYNm.toFixed(1)}) nm ·
                          FWHM r ≈ {activeDefect.estimatedRadiusNm.toFixed(1)} nm
                          {activeDefect.contrastInversion ? ' · Polarity inversion' : ''}
                        </p>
                      </div>
                      {activeSpecPoint && (
                        <span
                          className={`text-xs font-mono ${
                            activeSpecPoint.reliable
                              ? 'text-[#0F766E] font-medium'
                              : 'text-[#B4690E] font-medium'
                          }`}
                        >
                          {activeSpecPoint.reliable
                            ? `Tracked (CNR ${activeSpecPoint.cnr.toFixed(2)})`
                            : `Low confidence (CNR ${activeSpecPoint.cnr.toFixed(2)})`}
                        </span>
                      )}
                    </div>

                    <div className="grid grid-cols-3 gap-6 pt-5">
                      <div>
                        <div className="kicker text-[10px]">Reliable Biases</div>
                        <div className="text-2xl font-mono font-medium tabular-nums text-[#1A1A1A] mt-1">
                          {activeDefect.reliableCount}
                          <span className="text-xs font-normal text-[#525252]"> / {output.biasCount}</span>
                        </div>
                      </div>
                      <div>
                        <div className="kicker text-[10px]">Peak CNR</div>
                        <div className="text-2xl font-mono font-medium tabular-nums text-[#1A1A1A] mt-1">
                          {activeDefect.maxCnr.toFixed(2)}
                        </div>
                      </div>
                      <div>
                        <div className="kicker text-[10px]">I_diff at V ({unitLabel})</div>
                        <div className="text-2xl font-mono font-medium tabular-nums text-[#1A1A1A] mt-1">
                          {activeSpecPoint
                            ? `${activeSpecPoint.iDiff >= 0 ? '+' : ''}${activeSpecPoint.iDiff.toFixed(3)}`
                            : '—'}
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Synchronized Local I-V Chart */}
                  <div className="pb-6 border-b border-[#E5E5E5]">
                    <SpectraChart
                      defects={output.defects}
                      activeDefectId={activeDefect.id}
                      quantity="idiff"
                      activeBiasV={activeFrame.biasV}
                      cnrThreshold={params.cnrThreshold}
                      onSelectBiasV={handleSelectBiasByVoltage}
                      height={220}
                      title={`Background-Subtracted Local I–V · I_diff(V) = I_defect − I_bg`}
                      yAxisLabel={`I_diff (${unitLabel})`}
                      figureLabel="Figure 2."
                      caption={`Differential tunneling current for ${activeDefect.label} (emphasized) against secondary tracked sites. Click any bias point to synchronize the spatial scan in Figure 1.`}
                    />
                  </div>
                </>
              ) : (
                <div className="border-t border-b border-[#E5E5E5] py-6 text-sm font-serif text-[#525252]">
                  No defects exceeded the current DoG threshold ({params.detectionThresholdSigma.toFixed(1)} σ).
                  Lower DoG sensitivity or add a manual probe to sample a site.
                </div>
              )}

              {/* Detected Defects & Custom Probes Booktabs Table */}
              <div>
                <div className="flex items-baseline justify-between mb-2.5">
                  <h2 className="font-serif text-lg font-medium text-[#1A1A1A]">
                    Tracked Defect Catalog
                  </h2>
                  <span className="text-[11px] font-mono text-[#525252]">
                    Table 1 · {output.defects.length} sites
                  </span>
                </div>
                <div className="overflow-x-auto">
                  <table className="booktabs">
                    <thead>
                      <tr>
                        <th>ID</th>
                        <th className="num">x (nm)</th>
                        <th className="num">y (nm)</th>
                        <th className="num">Reliable</th>
                        <th className="num">Peak CNR</th>
                        <th>Status</th>
                        <th className="text-right">Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {output.defects.map((d) => {
                        const isSel = d.id === activeDefect?.id;
                        return (
                          <tr
                            key={d.id}
                            className={`transition-colors ${
                              isSel ? 'bg-[#EDF1F6]/80' : 'hover:bg-[#F3F1EC]/60'
                            }`}
                          >
                            <td className="font-mono font-medium">
                              <button
                                type="button"
                                onClick={() => onSelectDefect(d.id)}
                                className={`inline-flex items-center gap-2 ${
                                  isSel ? 'text-[#1E3A5F]' : 'text-[#1A1A1A] hover:text-[#1E3A5F]'
                                }`}
                              >
                                <span
                                  className="w-2.5 h-2.5 inline-block shrink-0"
                                  style={{ backgroundColor: d.color }}
                                />
                                {d.id}
                              </button>
                            </td>
                            <td className="num text-[#525252]">{d.masterXNm.toFixed(1)}</td>
                            <td className="num text-[#525252]">{d.masterYNm.toFixed(1)}</td>
                            <td className="num text-[#525252]">
                              {d.reliableCount}/{output.biasCount}
                            </td>
                            <td className="num">{d.maxCnr.toFixed(2)}</td>
                            <td className="text-[#525252]">
                              {d.overlappingNeighborIds.length > 0 ? (
                                <span className="text-[#B4690E] font-medium">
                                  Overlap ({d.overlappingNeighborIds.join(', ')})
                                </span>
                              ) : d.contrastInversion ? (
                                <span className="text-[#1D4E89] font-medium">In-gap inversion</span>
                              ) : (
                                <span className="text-[#0F766E]">Isolated</span>
                              )}
                            </td>
                            <td className="text-right">
                              {d.isManualProbe ? (
                                <button
                                  type="button"
                                  onClick={() => onRemoveManualProbe(d.id)}
                                  aria-label={`Remove ${d.label}`}
                                  className="text-[#6E6E6E] hover:text-[#1A1A1A] p-0.5"
                                >
                                  <Trash2 className="w-3.5 h-3.5" />
                                </button>
                              ) : (
                                <button
                                  type="button"
                                  onClick={() => onSelectDefect(d.id)}
                                  className={`text-xs ${
                                    isSel
                                      ? 'text-[#1E3A5F] font-medium'
                                      : 'text-[#525252] hover:text-[#1E3A5F] hover:underline underline-offset-4'
                                  }`}
                                >
                                  {isSel ? 'Selected' : 'Inspect'}
                                </button>
                              )}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>

          {/* Bias-Series Defect Cutout Filmstrip / Montage */}
          {activeDefect && (
            <DefectFilmstrip
              frames={output.frames}
              defect={activeDefect}
              fovNm={output.fovNm}
              params={params}
              colormap={colormap}
              currentUnit={output.currentUnit}
              biasIndex={biasIndex}
              onSelectBiasIndex={onChangeBiasIndex}
              showAnnuli={showAnnuli}
            />
          )}
        </div>
      </div>
    </div>
  );
}
