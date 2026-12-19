import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { BUNDLED_DATASET_MAP, type RawScanAsset } from './data/manifest';
import { runCompletePipeline } from './pipeline/dsp';
import type { PipelineWorkerRequest, PipelineWorkerResponse } from './pipeline/pipeline.worker';
import type { ParsedIbwWave } from './pipeline/ibwParser';
import {
  assembleIbwStack,
  buildDemoIbwBundle,
  DEFAULT_IBW_INGEST_CONFIG,
  loadIbwFileList,
  type IbwIngestConfig,
  type IbwStackBundle,
} from './pipeline/ibwRunner';
import {
  loadAssetList,
  loadBundledDataset,
  type LoadedPngStack,
} from './pipeline/runner';
import {
  DEFAULT_PIPELINE_PARAMS,
  getParamsForFov,
  type BundledDatasetId,
  type ColormapName,
  type PipelineOutput,
  type PipelineParams,
  type ViewportLayerMode,
  type WorkspaceTab,
} from './pipeline/types';
import {
  buildSessionJson,
  buildSpectroscopyCsv,
  triggerFileDownload,
} from './utils/export';
import { ExplorerView } from './components/ExplorerView';
import { Header } from './components/Header';
import { IbwStudioView } from './components/IbwStudioView';
import {
  LogTransferView,
  type DatasetBenchmarkSnapshot,
} from './components/LogTransferView';
import { PhysicsView } from './components/PhysicsView';
import { RegistrationView } from './components/RegistrationView';
import { SpectroscopyView } from './components/SpectroscopyView';

interface ManualProbe {
  id: string;
  label: string;
  xNm: number;
  yNm: number;
}

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('ibw');
  const [activeSource, setActiveSource] = useState<'ibw' | 'png'>('png');
  const [activeBundledId, setActiveBundledId] = useState<BundledDatasetId>('dataset1');

  // Cached decoded bundled datasets for instant switching between Dataset 1, 3, and 4
  const pngCacheRef = useRef<Partial<Record<BundledDatasetId, LoadedPngStack>>>({});

  // PNG reference stack state (kept cleanly separate from raw IBW module)
  const [pngStack, setPngStack] = useState<LoadedPngStack | null>(null);
  const [isLoadingPng, setIsLoadingPng] = useState(false);
  const [pngProgress, setPngProgress] = useState<{ loaded: number; total: number }>({
    loaded: 0,
    total: 82,
  });
  const [pngError, setPngError] = useState<string | null>(null);

  // Dedicated raw .ibw binary stack state
  const [rawIbwWaves, setRawIbwWaves] = useState<ParsedIbwWave[] | null>(null);
  const [ibwConfig, setIbwConfig] = useState<IbwIngestConfig>(DEFAULT_IBW_INGEST_CONFIG);
  const [isLoadingIbw, setIsLoadingIbw] = useState(false);
  const [ibwProgress, setIbwProgress] = useState<{ loaded: number; total: number }>({
    loaded: 0,
    total: 0,
  });
  const [ibwError, setIbwError] = useState<string | null>(null);

  const [params, setParams] = useState<PipelineParams>(DEFAULT_PIPELINE_PARAMS);
  const [manualProbes, setManualProbes] = useState<ManualProbe[]>([]);
  const [biasIndex, setBiasIndex] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [layerMode, setLayerMode] = useState<ViewportLayerMode>('aligned');
  const [colormap, setColormap] = useState<ColormapName>('hot');
  const [showAnnuli, setShowAnnuli] = useState<boolean>(true);
  const [probeMode, setProbeMode] = useState<boolean>(false);
  const [selectedDefectId, setSelectedDefectId] = useState<string | null>(null);

  // Recorded cross-dataset transfer benchmarks (populated automatically as datasets run)
  const [benchmarks, setBenchmarks] = useState<Record<string, DatasetBenchmarkSnapshot>>({});

  // Optional comparison sweep state for forward-vs-reverse hysteresis overlay
  const [compareOutput, setCompareOutput] = useState<PipelineOutput | null>(null);
  const [compareLabel, setCompareLabel] = useState<string | null>(null);
  const [isLoadingCompare, setIsLoadingCompare] = useState(false);
  const [compareError, setCompareError] = useState<string | null>(null);

  const loadRequestIdRef = useRef(0);

  const handleSelectBundledDataset = useCallback(async (datasetId: BundledDatasetId) => {
    const reqId = ++loadRequestIdRef.current;
    setIsPlaying(false);
    setActiveBundledId(datasetId);
    setActiveSource('png');
    setPngError(null);
    setManualProbes([]);
    setBiasIndex(0);
    setLayerMode('aligned');

    const cached = pngCacheRef.current[datasetId];
    if (cached) {
      setPngStack(cached);
      setParams(getParamsForFov(cached.fovNm));
      setIsLoadingPng(false);
      return;
    }

    const totalAssets = BUNDLED_DATASET_MAP[datasetId].assets.length;
    setIsLoadingPng(true);
    setPngProgress({ loaded: 0, total: totalAssets });

    try {
      const loaded = await loadBundledDataset(datasetId, (loadedCount, total) => {
        if (loadRequestIdRef.current === reqId) {
          setPngProgress({ loaded: loadedCount, total });
        }
      });
      if (loadRequestIdRef.current !== reqId) return;
      pngCacheRef.current[datasetId] = loaded;
      setPngStack(loaded);
      setParams(getParamsForFov(loaded.fovNm));
      setPngError(null);
    } catch (err) {
      if (loadRequestIdRef.current !== reqId) return;
      setPngError(
        err instanceof Error ? err.message : 'Failed to decode reference PNG dataset'
      );
    } finally {
      if (loadRequestIdRef.current === reqId) {
        setIsLoadingPng(false);
      }
    }
  }, []);

  // Load initial bundled Dataset 1 silently in background so Explorer is always ready
  useEffect(() => {
    void handleSelectBundledDataset('dataset1');
  }, [handleSelectBundledDataset]);

  // Re-assemble raw IBW stack synchronously whenever rawIbwWaves or ibwConfig changes
  const ibwBundle: IbwStackBundle | null = useMemo(() => {
    if (!rawIbwWaves || rawIbwWaves.length === 0) return null;
    try {
      return assembleIbwStack(rawIbwWaves, ibwConfig);
    } catch {
      return null;
    }
  }, [rawIbwWaves, ibwConfig]);

  const activePairs = activeSource === 'ibw' && ibwBundle ? ibwBundle.pairs : pngStack?.pairs ?? null;
  const activeFovNm =
    activeSource === 'ibw' && ibwBundle ? ibwBundle.fovNm : pngStack?.fovNm ?? 85.0;
  const activeDatasetLabel =
    activeSource === 'ibw' && ibwBundle
      ? ibwBundle.detectedPresetLabel
      : pngStack?.label ?? BUNDLED_DATASET_MAP[activeBundledId].label;

  // Run pure TypeScript 4-module pipeline off-thread via Web Worker (with sync fallback)
  const [output, setOutput] = useState<PipelineOutput | null>(null);
  const [isComputingPipeline, setIsComputingPipeline] = useState(false);
  const workerRef = useRef<Worker | null>(null);
  const pipelineReqIdRef = useRef(0);
  const prevPairsRef = useRef(activePairs);

  useEffect(() => {
    if (typeof Worker === 'undefined') return;
    let worker: Worker | null = null;
    try {
      worker = new Worker(new URL('./pipeline/pipeline.worker.ts', import.meta.url), {
        type: 'module',
      });
      worker.addEventListener('message', (ev: MessageEvent<PipelineWorkerResponse>) => {
        const msg = ev.data;
        if (msg.requestId !== pipelineReqIdRef.current) return;
        if ('output' in msg) {
          setOutput(msg.output);
        }
        setIsComputingPipeline(false);
      });
      worker.addEventListener('error', () => {
        setIsComputingPipeline(false);
      });
      workerRef.current = worker;
    } catch {
      workerRef.current = null;
    }
    return () => {
      if (worker) worker.terminate();
      workerRef.current = null;
    };
  }, []);

  useEffect(() => {
    const reqId = ++pipelineReqIdRef.current;
    if (!activePairs || activePairs.length === 0) {
      setOutput(null);
      setIsComputingPipeline(false);
      prevPairsRef.current = activePairs;
      return;
    }

    const pairsChanged = prevPairsRef.current !== activePairs;
    prevPairsRef.current = activePairs;
    const delayMs = pairsChanged ? 0 : 80;

    const dispatch = () => {
      const worker = workerRef.current;
      if (worker) {
        setIsComputingPipeline(true);
        const payload: PipelineWorkerRequest = {
          requestId: reqId,
          pairs: activePairs,
          fovNm: activeFovNm,
          params,
          manualProbes,
        };
        worker.postMessage(payload);
      } else {
        const res = runCompletePipeline(activePairs, activeFovNm, params, manualProbes);
        if (pipelineReqIdRef.current === reqId) {
          setOutput(res);
          setIsComputingPipeline(false);
        }
      }
    };

    if (delayMs === 0) {
      dispatch();
      return;
    }
    const timer = window.setTimeout(dispatch, delayMs);
    return () => window.clearTimeout(timer);
  }, [activePairs, activeFovNm, params, manualProbes]);

  // Automatically record cross-dataset benchmark snapshot when output finishes computing
  useEffect(() => {
    if (!output) return;
    const key =
      activeSource === 'ibw' && ibwBundle
        ? `ibw_${ibwBundle.detectedPresetId ?? 'custom'}`
        : activeBundledId;
    const label =
      activeSource === 'ibw' && ibwBundle
        ? `${ibwBundle.detectedPresetLabel} (.ibw)`
        : BUNDLED_DATASET_MAP[activeBundledId]?.shortLabel ?? activeDatasetLabel;
    let maxDrift = 0;
    for (const f of output.frames) {
      maxDrift = Math.max(maxDrift, Math.hypot(f.drift.cumDxNm, f.drift.cumDyNm));
    }
    const primary = output.defects[0];
    const inGapSummary =
      primary && primary.inGapWindows.length > 0
        ? primary.inGapWindows
            .slice(0, 2)
            .map((w) => `[${w.startV.toFixed(1)}, ${w.endV.toFixed(1)} V]`)
            .join(', ')
        : '—';

    setBenchmarks((prev) => ({
      ...prev,
      [key]: {
        key,
        label,
        fovNm: output.fovNm,
        sweepOrder: output.sweepOrder,
        defectCount: output.defects.length,
        maxDriftNm: Number(maxDrift.toFixed(2)),
        maxCnr: primary?.maxCnr ?? 0,
        inGapSummary,
        jointClass: primary?.morphology.jointClassification ?? 'Unclassified',
        computeTimeMs: output.computeTimeMs,
      },
    }));
  }, [output, activeSource, ibwBundle, activeBundledId, activeDatasetLabel]);

  // Keep biasIndex & selectedDefectId valid when switching stacks or parameters
  useEffect(() => {
    if (!output) return;
    if (biasIndex >= output.frames.length) {
      setBiasIndex(0);
    }
    if (output.defects.length === 0) {
      setSelectedDefectId(null);
      return;
    }
    if (!selectedDefectId || !output.defects.some((d) => d.id === selectedDefectId)) {
      setSelectedDefectId(output.defects[0].id);
    }
  }, [output, selectedDefectId, biasIndex]);

  // Global keyboard shortcuts for bias stepping & playback on Explorer / Registration views
  useEffect(() => {
    if (!output || (activeTab !== 'explorer' && activeTab !== 'registration')) return;
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' ||
          target.tagName === 'TEXTAREA' ||
          target.tagName === 'SELECT' ||
          target.isContentEditable)
      ) {
        return;
      }
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        setIsPlaying(false);
        setBiasIndex((prev) => Math.max(0, prev - 1));
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        setIsPlaying(false);
        setBiasIndex((prev) => Math.min(output.frames.length - 1, prev + 1));
      } else if (e.code === 'Space' || e.key === ' ') {
        e.preventDefault();
        setIsPlaying((p) => !p);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [output, activeTab]);

  // Sweep playback timer
  useEffect(() => {
    if (!isPlaying || !output) return;
    const timer = window.setInterval(() => {
      setBiasIndex((prev) => (prev + 1) % output.frames.length);
    }, 320);
    return () => window.clearInterval(timer);
  }, [isPlaying, output]);

  const handleUpdateParams = (patch: Partial<PipelineParams>) => {
    setParams((prev) => ({ ...prev, ...patch }));
  };

  const handleResetParams = () => {
    setParams(getParamsForFov(activeFovNm));
    setManualProbes([]);
    setProbeMode(false);
    setBiasIndex(0);
    setLayerMode('aligned');
  };

  const handleResetWorkspace = () => {
    setIsPlaying(false);
    setRawIbwWaves(null);
    setIbwConfig(DEFAULT_IBW_INGEST_CONFIG);
    setIbwError(null);
    setIbwProgress({ loaded: 0, total: 0 });
    setManualProbes([]);
    setProbeMode(false);
    setBiasIndex(0);
    setLayerMode('aligned');
    setColormap('hot');
    setShowAnnuli(true);
    setCompareOutput(null);
    setCompareLabel(null);
    setCompareError(null);
    void handleSelectBundledDataset('dataset1');
  };

  const handleAddManualProbe = (xNm: number, yNm: number) => {
    const nextNum = manualProbes.length + 1;
    const id = `P${nextNum}`;
    setManualProbes((prev) => [...prev, { id, label: `Probe ${id}`, xNm, yNm }]);
    setSelectedDefectId(id);
    setProbeMode(false);
  };

  const handleRemoveManualProbe = (id: string) => {
    setManualProbes((prev) => prev.filter((p) => p.id !== id));
  };

  const handleSwitchSource = (src: 'ibw' | 'png') => {
    if (src === 'ibw' && !ibwBundle) return;
    setIsPlaying(false);
    setActiveSource(src);
    setManualProbes([]);
    setBiasIndex(0);
    setLayerMode('aligned');
    const nextFov = src === 'ibw' && ibwBundle ? ibwBundle.fovNm : pngStack?.fovNm ?? 85.0;
    setParams(getParamsForFov(nextFov));
  };

  const handleLoadDemoIbw = (preset: 'dataset1' | 'dataset3') => {
    setIbwError(null);
    setIsPlaying(false);
    try {
      const bundle = buildDemoIbwBundle(preset, ibwConfig);
      setRawIbwWaves(bundle.waves);
      setActiveSource('ibw');
      setParams(getParamsForFov(bundle.fovNm));
      setManualProbes([]);
      setBiasIndex(0);
      setLayerMode('aligned');
    } catch (err) {
      setIbwError(err instanceof Error ? err.message : 'Failed to build synthetic .ibw demo.');
    }
  };

  const handleUploadIbwFiles = async (files: FileList | File[]) => {
    setIbwError(null);
    setIsPlaying(false);
    setIsLoadingIbw(true);
    setIbwProgress({ loaded: 0, total: files.length });
    try {
      const bundle = await loadIbwFileList(files, ibwConfig, (loaded, total) =>
        setIbwProgress({ loaded, total })
      );
      setRawIbwWaves(bundle.waves);
      setActiveSource('ibw');
      setParams(getParamsForFov(bundle.fovNm));
      setManualProbes([]);
      setBiasIndex(0);
      setLayerMode('aligned');
    } catch (err) {
      setIbwError(err instanceof Error ? err.message : 'Failed to parse uploaded .ibw file(s).');
    } finally {
      setIsLoadingIbw(false);
    }
  };

  const handleUploadPngFiles = async (fileList: FileList) => {
    const assets: RawScanAsset[] = Array.from(fileList).map((f) => ({
      filename: f.name,
      url: URL.createObjectURL(f),
    }));
    setPngError(null);
    setIsPlaying(false);
    setIsLoadingPng(true);
    setPngProgress({ loaded: 0, total: assets.length });
    try {
      const loaded = await loadAssetList(assets, (loadedCount, total) =>
        setPngProgress({ loaded: loadedCount, total })
      );
      setPngStack(loaded);
      setActiveSource('png');
      setParams(getParamsForFov(loaded.fovNm));
      setBiasIndex(0);
      setManualProbes([]);
    } catch (err) {
      setPngError(
        err instanceof Error
          ? err.message
          : 'Uploaded PNG filenames must include bias voltage (e.g., pos1p500V or -0.5V).'
      );
    } finally {
      setIsLoadingPng(false);
      for (const a of assets) URL.revokeObjectURL(a.url);
    }
  };

  const handleLoadCompareBundled = async (datasetId: BundledDatasetId) => {
    setCompareError(null);
    setIsLoadingCompare(true);
    try {
      let loaded = pngCacheRef.current[datasetId];
      if (!loaded) {
        loaded = await loadBundledDataset(datasetId);
        pngCacheRef.current[datasetId] = loaded;
      }
      const res = runCompletePipeline(loaded.pairs, loaded.fovNm, getParamsForFov(loaded.fovNm));
      setCompareOutput(res);
      setCompareLabel(loaded.label);
    } catch (err) {
      setCompareError(err instanceof Error ? err.message : 'Failed to load comparison dataset.');
    } finally {
      setIsLoadingCompare(false);
    }
  };

  const handleLoadCompareIbw = async (files: FileList | File[]) => {
    setCompareError(null);
    setIsLoadingCompare(true);
    try {
      const bundle = await loadIbwFileList(files, ibwConfig);
      const res = runCompletePipeline(bundle.pairs, bundle.fovNm, getParamsForFov(bundle.fovNm));
      setCompareOutput(res);
      setCompareLabel(`${bundle.detectedPresetLabel} (.ibw)`);
    } catch (err) {
      setCompareError(err instanceof Error ? err.message : 'Failed to load comparison .ibw files.');
    } finally {
      setIsLoadingCompare(false);
    }
  };

  const handleClearCompare = () => {
    setCompareOutput(null);
    setCompareLabel(null);
    setCompareError(null);
  };

  const handleExportCsv = () => {
    if (!output) return;
    const prefix = activeSource === 'ibw' ? 'mos2_ibw' : `mos2_${activeBundledId}`;
    triggerFileDownload(`${prefix}_defect_spectra.csv`, buildSpectroscopyCsv(output), 'text/csv');
  };

  const handleExportJson = () => {
    if (!output) return;
    const prefix = activeSource === 'ibw' ? 'mos2_ibw' : `mos2_${activeBundledId}`;
    const json = buildSessionJson({
      output,
      datasetLabel: activeDatasetLabel,
      activeSource,
      params,
      manualProbes,
      ibwConfig: activeSource === 'ibw' ? ibwConfig : undefined,
    });
    triggerFileDownload(`${prefix}_session.json`, json, 'application/json');
  };

  const pngFrameCount = pngStack
    ? pngStack.pairs.reduce((acc, p) => acc + (p.scan2 ? 2 : 1), 0)
    : 82;

  return (
    <div className="min-h-screen flex flex-col bg-[#FAF9F6] text-[#1A1A1A]">
      <Header
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        onExportCsv={handleExportCsv}
        onExportJson={handleExportJson}
        canExport={Boolean(output)}
        isUpdating={isComputingPipeline}
      />

      <main className="flex-1">
        {activeTab === 'ibw' ? (
          <IbwStudioView
            ibwBundle={ibwBundle}
            activeSource={activeSource}
            onSwitchSource={handleSwitchSource}
            activeBundledId={activeBundledId}
            onSelectBundledDataset={handleSelectBundledDataset}
            isLoadingPng={isLoadingPng}
            ibwConfig={ibwConfig}
            onUpdateIbwConfig={(patch) => setIbwConfig((prev) => ({ ...prev, ...patch }))}
            onUploadIbwFiles={handleUploadIbwFiles}
            onLoadDemoIbw={handleLoadDemoIbw}
            onResetWorkspace={handleResetWorkspace}
            isLoadingIbw={isLoadingIbw}
            ibwProgress={ibwProgress}
            ibwError={ibwError}
            output={output}
            params={params}
            colormap={colormap}
            onGoToExplorer={() => setActiveTab('explorer')}
            pngFrameCount={pngFrameCount}
            pngLabel={pngStack?.label ?? BUNDLED_DATASET_MAP[activeBundledId].label}
          />
        ) : pngError && activeSource === 'png' ? (
          <div className="max-w-xl mx-auto my-20 px-6">
            <div className="border-t-2 border-[#1A1A1A] pt-5">
              <div className="kicker">Ingest Error</div>
              <h1 className="text-2xl font-medium text-[#1A1A1A] mt-1.5">Dataset Loading Error</h1>
              <p className="font-serif text-[15px] text-[#525252] mt-2 leading-relaxed">{pngError}</p>
              <button
                type="button"
                onClick={() => void handleSelectBundledDataset('dataset1')}
                className="mt-5 px-4 py-2 text-xs font-medium text-white bg-[#1E3A5F] hover:bg-[#152B47] transition-colors"
              >
                Reload Bundled Dataset
              </button>
            </div>
          </div>
        ) : !output || (isLoadingPng && activeSource === 'png') ? (
          <div className="max-w-lg mx-auto my-24 px-6">
            <div className="border-t border-[#1A1A1A] pt-5">
              <div className="kicker">Preparing Workspace</div>
              <h1 className="text-2xl font-medium text-[#1A1A1A] mt-1">
                Decoding &amp; Registering cAFM Bias Stack
              </h1>
              <p className="text-xs text-[#525252] mt-2 font-mono tabular-nums">
                Frame {pngProgress.loaded} of {pngProgress.total} · Running registration and spectroscopy pipeline
              </p>
              <div className="mt-4 w-full h-[2px] bg-[#E5E5E5] overflow-hidden">
                <div
                  className="h-full bg-[#1E3A5F] transition-all duration-150"
                  style={{
                    width: `${Math.round((pngProgress.loaded / Math.max(1, pngProgress.total)) * 100)}%`,
                  }}
                />
              </div>
            </div>
          </div>
        ) : (
          <>
            {activeSource === 'png' && (
              <div className="bg-[#F6EBD8]/70 border-b border-[#E2C99E]">
                <div className="max-w-[1360px] mx-auto px-5 sm:px-8 py-2 flex flex-wrap items-center justify-between gap-2 text-[11.5px] text-[#6B3F09]">
                  <span>
                    <strong className="font-medium">Reference PNG mode:</strong> per-frame auto-scaled{' '}
                    <code className="font-mono text-[11px]">hot</code> colormap images are for qualitative
                    visual &amp; tracking inspection only. Load raw{' '}
                    <code className="font-mono text-[11px]">.ibw</code> files (or the synthetic demo) for
                    quantitative I–V / dI/dV in nA.
                  </span>
                  <button
                    type="button"
                    onClick={() => setActiveTab('ibw')}
                    className="font-mono text-[11px] underline underline-offset-2 text-[#1E3A5F] hover:text-[#152B47] whitespace-nowrap"
                  >
                    Open IBW Studio →
                  </button>
                </div>
              </div>
            )}
            {activeTab === 'explorer' && (
              <ExplorerView
                output={output}
                params={params}
                onUpdateParams={handleUpdateParams}
                onResetParams={handleResetParams}
                biasIndex={biasIndex}
                onChangeBiasIndex={(idx) => {
                  setIsPlaying(false);
                  setBiasIndex(idx);
                }}
                isPlaying={isPlaying}
                onTogglePlay={() => setIsPlaying((p) => !p)}
                layerMode={layerMode}
                onChangeLayerMode={setLayerMode}
                colormap={colormap}
                onChangeColormap={setColormap}
                showAnnuli={showAnnuli}
                onToggleAnnuli={() => setShowAnnuli((s) => !s)}
                probeMode={probeMode}
                onToggleProbeMode={() => setProbeMode((p) => !p)}
                selectedDefectId={selectedDefectId}
                onSelectDefect={setSelectedDefectId}
                onAddManualProbe={handleAddManualProbe}
                onRemoveManualProbe={handleRemoveManualProbe}
                onUploadFiles={handleUploadPngFiles}
                onOpenIbwStudio={() => setActiveTab('ibw')}
                datasetLabel={activeDatasetLabel}
                activeSource={activeSource}
                activeBundledId={activeBundledId}
                onSelectBundledDataset={handleSelectBundledDataset}
                isLoadingPng={isLoadingPng}
              />
            )}
            {activeTab === 'registration' && (
              <RegistrationView
                output={output}
                params={params}
                biasIndex={biasIndex}
                onChangeBiasIndex={(idx) => {
                  setIsPlaying(false);
                  setBiasIndex(idx);
                }}
                colormap={colormap}
              />
            )}
            {activeTab === 'spectroscopy' && (
              <SpectroscopyView
                output={output}
                datasetLabel={activeDatasetLabel}
                params={params}
                onUpdateParams={handleUpdateParams}
                selectedDefectId={selectedDefectId}
                onSelectDefect={setSelectedDefectId}
                biasIndex={biasIndex}
                onChangeBiasIndex={setBiasIndex}
                colormap={colormap}
                compareOutput={compareOutput}
                compareLabel={compareLabel}
                isLoadingCompare={isLoadingCompare}
                compareError={compareError}
                onLoadCompareBundled={handleLoadCompareBundled}
                onLoadCompareIbw={handleLoadCompareIbw}
                onClearCompare={handleClearCompare}
              />
            )}
            {activeTab === 'physics' && (
              <PhysicsView
                output={output}
                params={params}
                onUpdateParams={handleUpdateParams}
                selectedDefectId={selectedDefectId}
                onSelectDefect={setSelectedDefectId}
                biasIndex={biasIndex}
                onChangeBiasIndex={setBiasIndex}
              />
            )}
            {activeTab === 'log_transfer' && (
              <LogTransferView
                output={output}
                params={params}
                selectedDefectId={selectedDefectId}
                onSelectDefect={setSelectedDefectId}
                biasIndex={biasIndex}
                onChangeBiasIndex={setBiasIndex}
                activeSource={activeSource}
                activeBundledId={activeBundledId}
                onSelectBundledDataset={handleSelectBundledDataset}
                isLoadingPng={isLoadingPng}
                benchmarks={benchmarks}
                onOpenIbwStudio={() => setActiveTab('ibw')}
              />
            )}
          </>
        )}
      </main>

      <footer className="border-t border-[#E5E5E5] mt-16">
        <div className="max-w-[1360px] mx-auto px-5 sm:px-8 py-6 flex flex-wrap items-baseline justify-between gap-4 text-xs text-[#525252]">
          <span className="font-serif italic text-[13px]">
            MoS₂ cAFM Lab — Defect-Induced Electronic States via Conductive Atomic Force Microscopy
          </span>
          <span className="font-mono tabular-nums text-[11px] text-[#6E6E6E]">
            Client-side DSP · Asylum Research .ibw v5 &amp; reference PNG stacks
          </span>
        </div>
      </footer>
    </div>
  );
}
