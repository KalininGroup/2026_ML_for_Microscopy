import React, { useMemo, useRef, useState } from 'react';
import { BUNDLED_DATASETS } from '../data/manifest';
import { phaseCrossCorrelation2D } from '../pipeline/dsp';
import {
  DEFAULT_ASYLUM_CHANNELS,
  HACKATHON_DATASET_PRESETS,
} from '../pipeline/ibwParser';
import {
  normalizeRobustToUnit,
  type IbwChannelSelection,
  type IbwIngestConfig,
  type IbwStackBundle,
} from '../pipeline/ibwRunner';
import type {
  BundledDatasetId,
  ColormapName,
  PipelineOutput,
  PipelineParams,
} from '../pipeline/types';
import { CafmCanvas } from './CafmCanvas';
import { PythonRepoView } from './PythonRepoView';

interface IbwStudioViewProps {
  ibwBundle: IbwStackBundle | null;
  activeSource: 'ibw' | 'png';
  onSwitchSource: (src: 'ibw' | 'png') => void;
  activeBundledId: BundledDatasetId;
  onSelectBundledDataset: (id: BundledDatasetId) => void;
  isLoadingPng: boolean;
  ibwConfig: IbwIngestConfig;
  onUpdateIbwConfig: (patch: Partial<IbwIngestConfig>) => void;
  onUploadIbwFiles: (files: FileList | File[]) => void;
  onLoadDemoIbw: (preset: 'dataset1' | 'dataset3') => void;
  onResetWorkspace: () => void;
  isLoadingIbw: boolean;
  ibwProgress: { loaded: number; total: number };
  ibwError: string | null;
  output: PipelineOutput | null;
  params: PipelineParams;
  colormap: ColormapName;
  onGoToExplorer: () => void;
  pngFrameCount: number;
  pngLabel: string;
}

type StudioSubTab = 'inspector' | 'datasets' | 'python';

function formatPhysicalValue(val: number, unit: string): string {
  if (unit === 'A') {
    const abs = Math.abs(val);
    if (abs < 1e-9) return `${(val * 1e12).toFixed(1)} pA`;
    return `${(val * 1e9).toFixed(3)} nA`;
  }
  if (unit === 'm') {
    const abs = Math.abs(val);
    if (abs < 1e-9) return `${(val * 1e12).toFixed(0)} pm`;
    return `${(val * 1e9).toFixed(3)} nm`;
  }
  return `${val.toExponential(2)} ${unit}`;
}

export function IbwStudioView({
  ibwBundle,
  activeSource,
  onSwitchSource,
  activeBundledId,
  onSelectBundledDataset,
  isLoadingPng,
  ibwConfig,
  onUpdateIbwConfig,
  onUploadIbwFiles,
  onLoadDemoIbw,
  onResetWorkspace,
  isLoadingIbw,
  ibwProgress,
  ibwError,
  output,
  params,
  colormap,
  onGoToExplorer,
  pngFrameCount,
  pngLabel,
}: IbwStudioViewProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);
  const [subTab, setSubTab] = useState<StudioSubTab>('inspector');
  const [waveIndex, setWaveIndex] = useState(0);
  const [channelIndex, setChannelIndex] = useState(6);
  const [compareRetrace, setCompareRetrace] = useState(false);

  const safeWaveIdx = ibwBundle ? Math.min(waveIndex, Math.max(0, ibwBundle.waves.length - 1)) : 0;
  const activeWave = ibwBundle ? ibwBundle.waves[safeWaveIdx] : null;
  const safeChannelIdx = activeWave ? Math.min(channelIndex, activeWave.numChannels - 1) : 0;
  const activeChannelMeta = activeWave ? activeWave.channels[safeChannelIdx] : null;

  const { displayPlane, minVal, maxVal, retracePlane, retraceChannelMeta } = useMemo(() => {
    if (!activeWave) {
      return {
        displayPlane: null,
        minVal: 0,
        maxVal: 0,
        retracePlane: null,
        retraceChannelMeta: null,
      };
    }
    const raw = activeWave.channelData[safeChannelIdx];
    let mn = Infinity;
    let mx = -Infinity;
    for (let i = 0; i < raw.length; i++) {
      if (raw[i] < mn) mn = raw[i];
      if (raw[i] > mx) mx = raw[i];
    }

    const curCh = activeWave.channels[safeChannelIdx];
    const partnerIdx = activeWave.channels.findIndex(
      (c) =>
        c.index !== safeChannelIdx &&
        c.kind === curCh.kind &&
        c.direction !== curCh.direction &&
        c.direction !== 'unknown'
    );

    return {
      displayPlane: normalizeRobustToUnit(raw),
      minVal: Number.isFinite(mn) ? mn : 0,
      maxVal: Number.isFinite(mx) ? mx : 0,
      retracePlane: partnerIdx >= 0 ? normalizeRobustToUnit(activeWave.channelData[partnerIdx]) : null,
      retraceChannelMeta: partnerIdx >= 0 ? activeWave.channels[partnerIdx] : null,
    };
  }, [activeWave, safeChannelIdx]);

  const retraceOffset = useMemo(() => {
    if (!compareRetrace || !activeWave || !displayPlane || !retracePlane) return null;
    if (activeWave.rows !== activeWave.cols) return null;
    const size = activeWave.rows;
    const maxShiftPx = Math.max(4, Math.round(size * 0.08));
    const corr = phaseCrossCorrelation2D(displayPlane, retracePlane, size, maxShiftPx);
    const nmPerPx = activeWave.scanSizeNm / size;
    return {
      dxNm: corr.dx * nmPerPx,
      dyNm: corr.dy * nmPerPx,
      quality: corr.quality,
    };
  }, [compareRetrace, activeWave, displayPlane, retracePlane]);

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      onUploadIbwFiles(e.dataTransfer.files);
    }
  };

  const handleReset = () => {
    setWaveIndex(0);
    setChannelIndex(6);
    setCompareRetrace(false);
    onResetWorkspace();
  };

  const channelColormap: ColormapName =
    activeChannelMeta?.kind === 'current' ? colormap : 'inferno';

  return (
    <div className="max-w-[1360px] mx-auto px-5 sm:px-8 pt-10 pb-8 space-y-10">
      {/* Editorial Article Header & Asymmetric File Ingest */}
      <section className="grid grid-cols-1 lg:grid-cols-[1.2fr_0.8fr] gap-10 lg:gap-14 pb-10 border-b border-[#E5E5E5] items-start">
        <div className="space-y-6">
          <div className="space-y-3">
            <p className="kicker">
              Paper Mouth Presents:
            </p>
            <h1 className="text-3xl sm:text-[40px] font-medium tracking-[-0.015em] text-[#1A1A1A] leading-[1.14] max-w-[24ch]">
              c-AFM Defect-Induced Electronic States  in MoS₂
            </h1>
            <p className="font-serif text-[17px] text-[#525252] leading-[1.6] prose-measure pt-1">
              Ingest raw <code className="font-mono text-[13.5px] text-[#1A1A1A]">.ibw</code> scans
              from Datasets 1–4 (85 nm and 10 nm, forward or reverse sweep) to parse all eight Asylum
              Research channels (<code className="font-mono text-[13px] text-[#1A1A1A]">256×256×8</code>)
              in native Amperes and nanometers, lock drift via ZSensor topography or polarity-invariant
              phase correlation, extract linear and semi-log I–V / dI/dV spectra, and classify in-gap
              electronic states.
            </p>
          </div>

          {/* Pipeline Feed Metadata & Controls */}
          <div className="pt-5 border-t border-[#E5E5E5] space-y-4">
            <div className="flex flex-wrap items-baseline justify-between gap-3 text-xs font-mono tabular-nums text-[#525252]">
              <span>
                Active feed:{' '}
                <strong className="text-[#1A1A1A] font-medium">
                  {activeSource === 'ibw' && ibwBundle
                    ? `${ibwBundle.detectedPresetLabel} (${ibwBundle.waves.length} .ibw · ${ibwBundle.fovNm.toFixed(0)} nm · nA)`
                    : `${pngLabel} (${pngFrameCount} scans)`}
                </strong>
              </span>
              {output && (
                <span>
                  {output.defects.length} {output.defects.length === 1 ? 'defect' : 'defects'} ·{' '}
                  {output.biasCount} biases · {output.fovNm.toFixed(0)} nm FOV
                </span>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={onGoToExplorer}
                disabled={!output || isLoadingPng}
                className="px-4 py-2 text-xs font-medium text-white bg-[#1E3A5F] hover:bg-[#152B47] disabled:opacity-35 transition-colors whitespace-nowrap"
              >
                Open Explorer →
              </button>

              <div className="inline-flex items-center border border-[#C9C6BE] divide-x divide-[#C9C6BE]">
                <button
                  type="button"
                  disabled={!ibwBundle}
                  onClick={() => onSwitchSource('ibw')}
                  className={`px-3 py-1.5 text-xs transition-colors whitespace-nowrap disabled:opacity-35 ${
                    activeSource === 'ibw'
                      ? 'bg-[#1E3A5F] text-white font-medium'
                      : 'bg-transparent text-[#525252] hover:text-[#1A1A1A]'
                  }`}
                >
                  Raw .ibw
                </button>
                <button
                  type="button"
                  onClick={() => onSwitchSource('png')}
                  className={`px-3 py-1.5 text-xs transition-colors whitespace-nowrap ${
                    activeSource === 'png'
                      ? 'bg-[#1E3A5F] text-white font-medium'
                      : 'bg-transparent text-[#525252] hover:text-[#1A1A1A]'
                  }`}
                >
                  Reference PNG
                </button>
              </div>

              <button
                type="button"
                onClick={handleReset}
                className="px-2.5 py-1.5 text-xs text-[#525252] hover:text-[#1A1A1A] underline underline-offset-4 decoration-[#C9C6BE] hover:decoration-[#1A1A1A] transition-colors whitespace-nowrap"
              >
                Reset
              </button>
            </div>

            {/* Bundled Real Experimental Reference Stacks */}
            <div className="flex flex-wrap items-center gap-x-4 gap-y-2 pt-1 text-xs">
              <span className="kicker text-[10.5px]">Reference stacks:</span>
              {BUNDLED_DATASETS.map((ds) => {
                const isActive = activeSource === 'png' && activeBundledId === ds.id;
                return (
                  <button
                    key={ds.id}
                    type="button"
                    disabled={isLoadingPng}
                    onClick={() => onSelectBundledDataset(ds.id)}
                    className={`pb-0.5 font-mono text-[12px] border-b transition-colors whitespace-nowrap disabled:opacity-40 ${
                      isActive
                        ? 'text-[#1E3A5F] border-[#1E3A5F] font-medium'
                        : 'text-[#525252] border-transparent hover:text-[#1A1A1A] hover:border-[#C9C6BE]'
                    }`}
                  >
                    {ds.shortLabel} ({ds.fovNm} nm)
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* Right: Restrained Archival .ibw Drop Zone */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragOver(true);
          }}
          onDragLeave={() => setIsDragOver(false)}
          onDrop={handleDrop}
          className={`lg:border-l lg:border-t-0 border-t border-[#E5E5E5] lg:pl-12 pt-8 lg:pt-2 flex flex-col justify-between transition-colors ${
            isDragOver ? 'bg-[#EDF1F6]/60' : ''
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".ibw"
            multiple
            className="hidden"
            onChange={(e) => {
              if (e.target.files && e.target.files.length > 0) {
                onUploadIbwFiles(e.target.files);
                e.target.value = '';
              }
            }}
          />

          <div className="border border-dashed border-[#C9C6BE] px-7 py-9 space-y-3 bg-[#FFFFFF]/60">
            <p className="kicker">Local Binary Ingest</p>
            <h2 className="font-serif text-xl font-medium text-[#1A1A1A]">
              Drop raw .ibw files
            </h2>
            <p className="font-serif text-[14.5px] text-[#525252] leading-relaxed">
              Select a single scan for 8-channel inspection, or an entire bias sequence from{' '}
              <code className="font-mono text-[12px] text-[#1A1A1A]">Dataset 1–4/IBW/</code>.
              Files are decoded directly in the browser; no data leaves your machine.
            </p>

            <div className="pt-3 flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                disabled={isLoadingIbw}
                className="px-4 py-2 text-xs font-medium text-[#1A1A1A] border border-[#1A1A1A] hover:bg-[#1E3A5F] hover:text-white hover:border-[#1E3A5F] disabled:opacity-40 transition-colors whitespace-nowrap"
              >
                {isLoadingIbw
                  ? `Decoding .ibw (${ibwProgress.loaded}/${ibwProgress.total})…`
                  : 'Choose .ibw files'}
              </button>
              {ibwBundle && (
                <button
                  type="button"
                  onClick={handleReset}
                  className="text-xs text-[#525252] hover:text-[#1A1A1A] underline underline-offset-4 decoration-[#C9C6BE]"
                >
                  Clear loaded stack
                </button>
              )}
            </div>

            <div className="pt-3 mt-2 border-t border-[#E5E5E5] flex flex-wrap items-center gap-2 text-[11px]">
              <span className="text-[#525252]">No .ibw files handy?</span>
              <button
                type="button"
                disabled={isLoadingIbw}
                onClick={() => onLoadDemoIbw('dataset1')}
                className="px-2.5 py-1 font-mono text-[#1E3A5F] border border-[#C9C6BE] hover:border-[#1E3A5F] bg-[#FAF9F6] disabled:opacity-40 transition-colors whitespace-nowrap"
              >
                Load Synthetic .ibw Demo (85 nm)
              </button>
              <button
                type="button"
                disabled={isLoadingIbw}
                onClick={() => onLoadDemoIbw('dataset3')}
                className="px-2.5 py-1 font-mono text-[#1E3A5F] border border-[#C9C6BE] hover:border-[#1E3A5F] bg-[#FAF9F6] disabled:opacity-40 transition-colors whitespace-nowrap"
              >
                10 nm Demo
              </button>
            </div>

            {ibwError && (
              <p className="text-xs font-mono text-[#1A1A1A] border-l-2 border-[#1A1A1A] pl-2.5 pt-1 mt-2">
                {ibwError}
              </p>
            )}
          </div>
        </div>
      </section>

      {/* Hairline Sub-Module Navigation */}
      <div className="flex flex-wrap items-baseline justify-between gap-4 border-b border-[#E5E5E5]">
        <div className="flex items-center gap-7 overflow-x-auto">
          {(
            [
              { id: 'inspector', label: '8-Channel Inspector' },
              { id: 'datasets', label: 'Datasets 1–4 & IBW Spec' },
              { id: 'python', label: 'Python (igor2) Repository' },
            ] as Array<{ id: StudioSubTab; label: string }>
          ).map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setSubTab(t.id)}
              className={`pb-3 text-[13px] border-b-[1.5px] -mb-[1px] transition-colors whitespace-nowrap shrink-0 ${
                subTab === t.id
                  ? 'border-[#1E3A5F] text-[#1E3A5F] font-medium'
                  : 'border-transparent text-[#525252] hover:text-[#1A1A1A]'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>

        <div className="text-[11.5px] font-mono tabular-nums text-[#525252] pb-3">
          {ibwBundle
            ? `${ibwBundle.waves.length} wave${ibwBundle.waves.length === 1 ? '' : 's'} decoded · ${ibwBundle.pairs.length} unique biases · ${ibwBundle.hasTopography ? 'Topography coupled' : 'Current only'}`
            : 'No .ibw stack loaded · Reference PNG active'}
        </div>
      </div>

      {/* Sub-Tab 1: 8-Channel Binary Wave Inspector */}
      {subTab === 'inspector' && (
        <>
          {ibwBundle && activeWave && displayPlane ? (
            <div className="space-y-10">
              {/* Hairline-separated KPI Strip */}
              <div className="grid grid-cols-2 lg:grid-cols-4 gap-8 py-2 border-b border-[#E5E5E5] pb-8">
                <div>
                  <div className="kicker text-[10.5px]">Wave Geometry</div>
                  <div className="text-2xl font-mono font-medium tabular-nums text-[#1A1A1A] mt-1.5">
                    {activeWave.rows}×{activeWave.cols}×{activeWave.numChannels}
                  </div>
                  <div className="text-[11px] font-mono text-[#525252] mt-1">
                    IBW v{activeWave.version} · {activeWave.littleEndian ? 'Little-endian' : 'Big-endian'}
                  </div>
                </div>

                <div>
                  <div className="kicker text-[10.5px]">Scan Area</div>
                  <div className="text-2xl font-mono font-medium tabular-nums text-[#1A1A1A] mt-1.5">
                    {activeWave.scanSizeNm.toFixed(1)}×{activeWave.scanSizeNm.toFixed(1)}{' '}
                    <span className="text-xs font-normal text-[#525252]">nm²</span>
                  </div>
                  <div className="text-[11px] font-mono text-[#525252] mt-1">
                    {(activeWave.scanSizeNm / activeWave.rows).toFixed(3)} nm/px · {ibwBundle.sweepDirection}
                  </div>
                </div>

                <div>
                  <div className="kicker text-[10.5px]">±20 nA Rail Audit</div>
                  <div
                    className={`text-2xl font-mono font-medium tabular-nums mt-1.5 ${
                      ibwBundle.saturatedFiles > 0 ? 'text-[#B4690E]' : 'text-[#0F766E]'
                    }`}
                  >
                    {ibwBundle.saturatedFiles === 0
                      ? 'Nominal'
                      : `${ibwBundle.saturatedFiles} clipped`}
                  </div>
                  <div className="text-[11px] font-mono text-[#525252] mt-1">
                    Peak: {formatPhysicalValue(activeWave.saturationInfo.maxCurrentA, 'A')}
                  </div>
                </div>

                <div>
                  <div className="kicker text-[10.5px]">Repeat-Scan Noise (σ_repeat)</div>
                  <div className="text-2xl font-mono font-medium tabular-nums text-[#1A1A1A] mt-1.5">
                    {output && activeSource === 'ibw' ? output.meanRepeatNoise.toFixed(3) : '—'}{' '}
                    <span className="text-xs font-normal text-[#525252]">nA</span>
                  </div>
                  <div className="text-[11px] font-mono text-[#525252] mt-1">
                    {ibwBundle.hasTopography ? 'ZSensor/Height fallback ready' : 'Current-only lock'}
                  </div>
                </div>
              </div>

              {/* 2-Column Binary Inspector */}
              <div className="grid grid-cols-1 xl:grid-cols-[1.15fr_0.85fr] gap-12 items-start">
                {/* Left: Interactive 8-Channel Viewer */}
                <div className="space-y-5">
                  <div className="flex flex-wrap items-baseline justify-between gap-3 pb-3 border-b border-[#E5E5E5]">
                    <div>
                      <h2 className="font-serif text-xl font-medium text-[#1A1A1A]">
                        Multi-Channel Layer Inspector
                      </h2>
                      <p className="text-xs font-mono tabular-nums text-[#525252] mt-0.5">
                        {activeWave.filename} · {activeChannelMeta?.canonicalName} · Min{' '}
                        {formatPhysicalValue(minVal, activeChannelMeta?.unit ?? 'a.u.')} · Max{' '}
                        {formatPhysicalValue(maxVal, activeChannelMeta?.unit ?? 'a.u.')}
                      </p>
                    </div>
                    {retracePlane && (
                      <button
                        type="button"
                        onClick={() => setCompareRetrace((v) => !v)}
                        className={`px-3 py-1 text-xs border transition-colors whitespace-nowrap ${
                          compareRetrace
                            ? 'bg-[#1E3A5F] text-white border-[#1E3A5F]'
                            : 'text-[#525252] border-[#C9C6BE] hover:text-[#1A1A1A]'
                        }`}
                      >
                        {compareRetrace ? 'Single view' : 'Compare trace / retrace'}
                      </button>
                    )}
                  </div>

                  {ibwBundle.waves.length > 1 && (
                    <div className="flex items-center gap-4">
                      <label htmlFor="ibw-wave-scrubber" className="text-xs text-[#525252] font-mono whitespace-nowrap">
                        File {safeWaveIdx + 1}/{ibwBundle.waves.length}
                      </label>
                      <input
                        id="ibw-wave-scrubber"
                        type="range"
                        min={0}
                        max={ibwBundle.waves.length - 1}
                        step={1}
                        value={safeWaveIdx}
                        onChange={(e) => setWaveIndex(Number(e.target.value))}
                        className="flex-1"
                      />
                      <span className="text-xs font-mono tabular-nums text-[#1A1A1A] whitespace-nowrap">
                        {activeWave.inferredBiasV !== null
                          ? `${activeWave.inferredBiasV >= 0 ? '+' : ''}${activeWave.inferredBiasV.toFixed(2)} V`
                          : activeWave.filename}
                      </span>
                    </div>
                  )}

                  {/* 8-Channel Selector */}
                  <div className="grid grid-cols-2 sm:grid-cols-4 border-t border-l border-[#E5E5E5]">
                    {activeWave.channels.map((ch) => {
                      const isSel = ch.index === safeChannelIdx;
                      return (
                        <button
                          key={ch.index}
                          type="button"
                          onClick={() => setChannelIndex(ch.index)}
                          className={`text-left px-3 py-2 border-r border-b border-[#E5E5E5] text-xs transition-colors ${
                            isSel
                              ? 'bg-[#1E3A5F] text-white'
                              : 'bg-transparent text-[#1A1A1A] hover:bg-[#F3F1EC]'
                          }`}
                        >
                          <div className="font-medium truncate">{ch.canonicalName}</div>
                          <div
                            className={`text-[10.5px] font-mono mt-0.5 ${
                              isSel ? 'text-white/75' : 'text-[#525252]'
                            }`}
                          >
                            Layer {ch.index} · {ch.unit}
                          </div>
                        </button>
                      );
                    })}
                  </div>

                  {/* Rendered Calibrated Canvas(es) */}
                  <figure className="m-0 pt-2">
                    <div
                      className={`grid gap-6 ${
                        compareRetrace && retracePlane ? 'grid-cols-1 md:grid-cols-2' : 'grid-cols-1 max-w-[460px]'
                      }`}
                    >
                      <CafmCanvas
                        data={displayPlane}
                        size={activeWave.rows}
                        fovNm={activeWave.scanSizeNm}
                        colormap={channelColormap}
                        biasIndex={0}
                        title={`${activeChannelMeta?.canonicalName ?? 'Channel'} (${activeChannelMeta?.unit ?? ''})`}
                        subtitle={
                          activeWave.saturationInfo.isSaturated && activeChannelMeta?.kind === 'current'
                            ? `${(activeWave.saturationInfo.saturatedFraction * 100).toFixed(1)}% pixels clipped at ±20 nA rail`
                            : `${activeWave.rows}×${activeWave.cols} px · ${activeWave.scanSizeNm.toFixed(1)} nm FOV`
                        }
                        defects={[]}
                        selectedDefectId={null}
                        onSelectDefect={() => {}}
                        showAnnuli={false}
                        r1CoreNm={params.r1CoreNm}
                        r2InnerNm={params.r2InnerNm}
                        r3OuterNm={params.r3OuterNm}
                        probeMode={false}
                      />

                      {compareRetrace && retracePlane && retraceChannelMeta && (
                        <CafmCanvas
                          data={retracePlane}
                          size={activeWave.rows}
                          fovNm={activeWave.scanSizeNm}
                          colormap={channelColormap}
                          biasIndex={0}
                          title={`${retraceChannelMeta.canonicalName} (${retraceChannelMeta.unit})`}
                          subtitle={
                            retraceOffset && retraceOffset.quality >= 0.2
                              ? `Hysteresis offset: Δx ${retraceOffset.dxNm >= 0 ? '+' : ''}${retraceOffset.dxNm.toFixed(2)} nm, Δy ${retraceOffset.dyNm >= 0 ? '+' : ''}${retraceOffset.dyNm.toFixed(2)} nm`
                              : 'Opposite scan direction · piezo hysteresis check'
                          }
                          defects={[]}
                          selectedDefectId={null}
                          onSelectDefect={() => {}}
                          showAnnuli={false}
                          r1CoreNm={params.r1CoreNm}
                          r2InnerNm={params.r2InnerNm}
                          r3OuterNm={params.r3OuterNm}
                          probeMode={false}
                        />
                      )}
                    </div>
                    <figcaption className="fig-caption">
                      <strong>Figure 1.</strong> Decoded native layer{' '}
                      <span className="font-mono text-xs">{activeChannelMeta?.index}</span> (
                      {activeChannelMeta?.canonicalName}) from{' '}
                      <span className="font-mono text-xs">{activeWave.filename}</span>, robust-scaled
                      for display over {activeWave.scanSizeNm.toFixed(1)} × {activeWave.scanSizeNm.toFixed(1)} nm².
                    </figcaption>
                  </figure>
                </div>

                {/* Right: Ingest Config + Wave Note Metadata */}
                <div className="space-y-8 min-w-0">
                  <div className="space-y-4 pb-7 border-b border-[#E5E5E5]">
                    <div>
                      <h2 className="font-serif text-xl font-medium text-[#1A1A1A]">
                        Pipeline Ingest Configuration
                      </h2>
                      <p className="text-xs text-[#525252] mt-0.5">
                        Applies directly to the uploaded .ibw stack across all four analysis modules.
                      </p>
                    </div>

                    <div className="space-y-3.5 pt-1">
                      <div className="flex items-center justify-between gap-3">
                        <label htmlFor="ibw-channel-mode" className="text-xs text-[#1A1A1A]">
                          Current channel
                        </label>
                        <select
                          id="ibw-channel-mode"
                          value={ibwConfig.channelSelection}
                          onChange={(e) =>
                            onUpdateIbwConfig({
                              channelSelection: e.target.value as IbwChannelSelection,
                            })
                          }
                          className="text-xs font-mono bg-[#FFFFFF] border border-[#C9C6BE] px-2.5 py-1.5 text-[#1A1A1A]"
                        >
                          <option value="current_trace">Current (Trace) · Layer 6</option>
                          <option value="current_retrace">Current (Retrace) · Layer 7</option>
                          <option value="current_avg">Trace + Retrace Average</option>
                        </select>
                      </div>

                      <div className="flex items-center justify-between gap-3">
                        <label htmlFor="ibw-grid-size" className="text-xs text-[#1A1A1A]">
                          Analysis grid
                        </label>
                        <select
                          id="ibw-grid-size"
                          value={ibwConfig.targetGridSize ?? 128}
                          onChange={(e) =>
                            onUpdateIbwConfig({
                              targetGridSize: Number(e.target.value),
                            })
                          }
                          className="text-xs font-mono bg-[#FFFFFF] border border-[#C9C6BE] px-2.5 py-1.5 text-[#1A1A1A]"
                        >
                          <option value={128}>128 × 128 px (fast)</option>
                          <option value={256}>256 × 256 px (native .ibw)</option>
                        </select>
                      </div>

                      <div className="flex items-center justify-between gap-3">
                        <label htmlFor="ibw-bias-mode" className="text-xs text-[#1A1A1A]">
                          Bias schedule
                        </label>
                        <select
                          id="ibw-bias-mode"
                          value={ibwConfig.biasMode}
                          onChange={(e) =>
                            onUpdateIbwConfig({
                              biasMode: e.target.value as 'auto' | 'custom_sweep',
                            })
                          }
                          className="text-xs font-mono bg-[#FFFFFF] border border-[#C9C6BE] px-2.5 py-1.5 text-[#1A1A1A]"
                        >
                          <option value="auto">Auto (Wave Note / Dataset 1–4)</option>
                          <option value="custom_sweep">Custom Material Sweep</option>
                        </select>
                      </div>

                      {ibwConfig.biasMode === 'custom_sweep' && (
                        <div className="grid grid-cols-3 gap-3 pt-1">
                          <div>
                            <label htmlFor="custom-start-v" className="block text-[11px] text-[#525252] mb-1">
                              Start (V)
                            </label>
                            <input
                              id="custom-start-v"
                              type="number"
                              step={0.1}
                              value={ibwConfig.customStartV}
                              onChange={(e) =>
                                onUpdateIbwConfig({ customStartV: Number(e.target.value) })
                              }
                              className="w-full text-xs font-mono tabular-nums bg-[#FFFFFF] border border-[#C9C6BE] px-2 py-1"
                            />
                          </div>
                          <div>
                            <label htmlFor="custom-step-v" className="block text-[11px] text-[#525252] mb-1">
                              Step (V)
                            </label>
                            <input
                              id="custom-step-v"
                              type="number"
                              step={0.05}
                              value={ibwConfig.customStepV}
                              onChange={(e) =>
                                onUpdateIbwConfig({ customStepV: Number(e.target.value) })
                              }
                              className="w-full text-xs font-mono tabular-nums bg-[#FFFFFF] border border-[#C9C6BE] px-2 py-1"
                            />
                          </div>
                          <div>
                            <label htmlFor="custom-scans-v" className="block text-[11px] text-[#525252] mb-1">
                              Scans / V
                            </label>
                            <select
                              id="custom-scans-v"
                              value={ibwConfig.customScansPerBias}
                              onChange={(e) =>
                                onUpdateIbwConfig({
                                  customScansPerBias: Number(e.target.value) as 1 | 2,
                                })
                              }
                              className="w-full text-xs font-mono border border-[#C9C6BE] px-2 py-1 bg-[#FFFFFF]"
                            >
                              <option value={2}>2 (Repeat Pair)</option>
                              <option value={1}>1 (Single)</option>
                            </select>
                          </div>
                        </div>
                      )}
                    </div>

                    <div className="pt-3 flex items-center justify-between gap-3">
                      <span className="text-xs font-mono text-[#525252]">
                        {activeSource === 'ibw'
                          ? 'Active in all modules'
                          : 'Ready to activate'}
                      </span>
                      <button
                        type="button"
                        onClick={() => {
                          onSwitchSource('ibw');
                          onGoToExplorer();
                        }}
                        className="px-3.5 py-2 text-xs font-medium text-white bg-[#1E3A5F] hover:bg-[#152B47] transition-colors whitespace-nowrap"
                      >
                        Inspect ML Results →
                      </button>
                    </div>
                  </div>

                  {/* Decoded Wave Note Metadata */}
                  <div>
                    <div className="flex items-baseline justify-between mb-3">
                      <h2 className="font-serif text-lg font-medium text-[#1A1A1A]">
                        Wave Note Metadata (Latin-1)
                      </h2>
                      <span className="text-[11px] font-mono tabular-nums text-[#525252]">
                        {Object.keys(activeWave.noteMap).length} keys
                      </span>
                    </div>
                    <div className="max-h-[300px] overflow-y-auto">
                      <table className="booktabs">
                        <tbody>
                          {Object.entries(activeWave.noteMap).length > 0 ? (
                            Object.entries(activeWave.noteMap)
                              .slice(0, 60)
                              .map(([k, v]) => (
                                <tr key={k}>
                                  <td className="font-mono text-[#525252] whitespace-nowrap">{k}</td>
                                  <td className="font-mono text-[#1A1A1A] break-all">{v}</td>
                                </tr>
                              ))
                          ) : (
                            <tr>
                              <td className="py-4 text-[#525252] italic font-serif">
                                No key-value wave note lines found in this .ibw file.
                              </td>
                            </tr>
                          )}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          ) : (
            /* Empty IBW State: Architecture & Dataset Guide */
            <div className="grid grid-cols-1 lg:grid-cols-[1.15fr_0.85fr] gap-12 items-start">
              <div>
                <div className="mb-3">
                  <p className="kicker text-[10.5px]">Table 1</p>
                  <h2 className="font-serif text-xl font-medium text-[#1A1A1A] mt-0.5">
                    Asylum Research IBW 8-Channel Architecture
                  </h2>
                  <p className="text-xs text-[#525252] mt-1 prose-measure">
                    Each <code className="font-mono">256 × 256 × 8</code> file is parsed in native SI
                    units (meters and Amperes) with axis-2 label verification.
                  </p>
                </div>
                <div className="overflow-x-auto">
                  <table className="booktabs">
                    <thead>
                      <tr>
                        <th className="num">Layer</th>
                        <th>Channel</th>
                        <th>Unit</th>
                        <th>Pipeline Role</th>
                      </tr>
                    </thead>
                    <tbody>
                      {DEFAULT_ASYLUM_CHANNELS.map((ch, idx) => (
                        <tr key={ch.label}>
                          <td className="num text-[#525252]">{idx}</td>
                          <td className="font-medium text-[#1A1A1A] whitespace-nowrap">{ch.label}</td>
                          <td className="font-mono text-[#525252]">{ch.unit}</td>
                          <td className="text-[#525252]">
                            {ch.kind === 'current'
                              ? 'Primary I–V / dI/dV & ±20 nA saturation audit'
                              : ch.kind === 'zsensor'
                                ? 'Drift fallback (no piezo hysteresis) & Δh morphology'
                                : ch.kind === 'height'
                                  ? 'Topography cross-check'
                                  : 'Cantilever feedback error inspection'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div>
                <div className="mb-3">
                  <p className="kicker text-[10.5px]">Table 2</p>
                  <h2 className="font-serif text-xl font-medium text-[#1A1A1A] mt-0.5">
                    Auto-Recognized Hackathon Datasets
                  </h2>
                  <p className="text-xs text-[#525252] mt-1 prose-measure">
                    Uploading <code className="font-mono">MoS2_NNNN.ibw</code> automatically maps
                    discrete ±0.1 V steps, repeat-scan pairs, and physical scan area.
                  </p>
                </div>
                <table className="booktabs">
                  <thead>
                    <tr>
                      <th>Dataset</th>
                      <th className="num">Scan Area (nm²)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.values(HACKATHON_DATASET_PRESETS).map((ds) => (
                      <tr key={ds.id}>
                        <td>
                          <div className="font-medium text-[#1A1A1A]">{ds.label}</div>
                          <div className="text-[11.5px] text-[#525252] mt-0.5">{ds.description}</div>
                        </td>
                        <td className="num whitespace-nowrap">
                          {ds.fovNm} × {ds.fovNm}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}

      {/* Sub-Tab 2: Datasets 1-4 Reference Matrix & Physics Checklist */}
      {subTab === 'datasets' && (
        <div className="grid grid-cols-1 lg:grid-cols-[1.15fr_0.85fr] gap-12 items-start">
          <div>
            <p className="kicker text-[10.5px]">Table 1</p>
            <h2 className="font-serif text-xl font-medium text-[#1A1A1A] mt-0.5 mb-3">
              Dataset Ordering &amp; Bias Sweep Matrix
            </h2>
            <div className="overflow-x-auto">
              <table className="booktabs">
                <thead>
                  <tr>
                    <th>Dataset</th>
                    <th className="num">File Indices</th>
                    <th className="num">Area (nm²)</th>
                    <th className="num">Bias Sweep</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.values(HACKATHON_DATASET_PRESETS).map((ds) => {
                    const isMatched = ibwBundle?.detectedPresetId === ds.id;
                    return (
                      <tr key={ds.id} className={isMatched ? 'bg-[#EDF1F6]/70' : undefined}>
                        <td className="font-medium text-[#1A1A1A] whitespace-nowrap">
                          {ds.label.split(' ')[0]} {ds.label.split(' ')[1]}
                          {isMatched && (
                            <span className="ml-2 text-[#1E3A5F] font-mono text-[11px]">Loaded</span>
                          )}
                        </td>
                        <td className="num text-[#525252]">
                          {String(ds.fileStart).padStart(4, '0')}–{String(ds.fileEnd).padStart(4, '0')}
                        </td>
                        <td className="num">
                          {ds.fovNm} × {ds.fovNm}
                        </td>
                        <td className="num whitespace-nowrap">
                          {ds.startBiasV > 0 ? '+2.0 → −2.0 V' : '−2.0 → +2.0 V'} ({ds.stepV > 0 ? '+' : ''}{ds.stepV} V)
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div className="prose-measure space-y-4">
            <div>
              <p className="kicker text-[10.5px]">Verification Protocol</p>
              <h2 className="font-serif text-xl font-medium text-[#1A1A1A] mt-0.5">
                Automated IBW Quantitative Checks
              </h2>
            </div>
            <ol className="space-y-3.5 text-[14px] font-serif text-[#525252] leading-relaxed list-decimal pl-5">
              <li>
                <strong className="font-sans text-xs font-semibold text-[#1A1A1A] tracking-wide">
                  Axis Order &amp; Dimension Labels.
                </strong>{' '}
                Verifies <code className="font-mono text-xs text-[#1A1A1A]">(256, 256, 8)</code>{' '}
                Fortran-order wave planes against Igor axis-2 labels so transposed exports cannot
                scramble channels.
              </li>
              <li>
                <strong className="font-sans text-xs font-semibold text-[#1A1A1A] tracking-wide">
                  ±20 nA Amplifier Saturation Guard.
                </strong>{' '}
                Flags every scan and spectrum point where tip–sample current reaches the ±20 nA ORCA
                amplifier rail so <code className="font-mono text-xs text-[#1A1A1A]">dI/dV</code>{' '}
                slopes remain uncorrupted by clipping.
              </li>
              <li>
                <strong className="font-sans text-xs font-semibold text-[#1A1A1A] tracking-wide">
                  Repeat-Scan Noise &amp; Reproducibility.
                </strong>{' '}
                Aligns Scan 1 against Scan 2 at each voltage and computes empirical repeat noise{' '}
                <code className="font-mono text-xs text-[#1A1A1A]">σ_repeat = RMS(S1 − S2) / √2</code>.
              </li>
              <li>
                <strong className="font-sans text-xs font-semibold text-[#1A1A1A] tracking-wide">
                  Topography-Assisted Drift Lock.
                </strong>{' '}
                Uses <code className="font-mono text-xs text-[#1A1A1A]">ZSensor (Trace)</code> (zero
                piezo hysteresis) to maintain drift lock inside vanishing-current bandgap biases and
                pairs <code className="font-mono text-xs text-[#1A1A1A]">Δh (pm)</code> with I–V and
                dI/dV for unsupervised defect taxonomy.
              </li>
            </ol>
          </div>
        </div>
      )}

      {/* Sub-Tab 3: Reproducible Python (igor2) Repository */}
      {subTab === 'python' && output && <PythonRepoView output={output} params={params} />}
    </div>
  );
}
