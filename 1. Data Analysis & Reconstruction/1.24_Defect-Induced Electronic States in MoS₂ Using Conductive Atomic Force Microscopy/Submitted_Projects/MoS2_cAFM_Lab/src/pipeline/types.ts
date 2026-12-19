export type ColormapName = 'hot' | 'inferno' | 'viridis' | 'grayscale';
export type MasterProjectionMode = 'std' | 'range' | 'pca' | 'dog';
export type ViewportLayerMode = 'aligned' | 'raw1' | 'raw2' | 'master' | 'topography';
export type WorkspaceTab = 'ibw' | 'explorer' | 'registration' | 'spectroscopy' | 'physics' | 'log_transfer';

export type BundledDatasetId = 'dataset1' | 'dataset3' | 'dataset4';

export interface ParsedScanMeta {
  filename: string;
  url: string;
  scanIndex: number;
  biasV: number;
  scanOrderInBias: 1 | 2;
}

export interface DecodedScanFrame {
  meta: ParsedScanMeta;
  size: number; // e.g. 128
  /** Normalized scalar current field in [0, 1] for stable phase correlation & visualization */
  data: Float32Array;
  /** Real physical current in nanoamperes (nA) when decoded directly from raw .ibw files */
  physicalDataNa?: Float32Array;
  /** Paired topography channel (ZSensor or Height in nm) when decoded from raw .ibw files */
  topoDataNm?: Float32Array;
  /** Fraction of pixels hitting ±20 nA amplifier rail */
  saturatedFraction?: number;
  isSaturated?: boolean;
}

export interface BiasPairInput {
  biasV: number;
  scan1: DecodedScanFrame;
  scan2: DecodedScanFrame | null;
}

export interface DriftSample {
  biasV: number;
  /** Intra-voltage shift of Scan 2 relative to Scan 1 (in nm) */
  intraDxNm: number;
  intraDyNm: number;
  intraPeakQuality: number;
  /** Repeat-scan empirical noise sigma = RMS(Scan1 - Scan2_aligned) / sqrt(2) */
  repeatNoiseStd: number;
  /** Cumulative inter-voltage drift offset applied to align frame to reference (in nm) */
  cumDxNm: number;
  cumDyNm: number;
  /** Step-to-step correlation confidence in [0, 1] */
  interConfidence: number;
  /** True when frame contrast was too low and drift was linearly interpolated */
  interpolated: boolean;
  /** Source channel that locked registration for this bias */
  registrationSource: 'current' | 'topography' | 'interpolated';
}

export interface AlignedBiasFrame {
  biasV: number;
  size: number;
  /** Raw Scan 1 (optionally destriped) */
  raw1: Float32Array;
  /** Raw Scan 2 (or copy of raw1 if single scan) */
  raw2: Float32Array;
  /** Intra-voltage aligned & averaged, inter-voltage registered frame [0, 1] */
  aligned: Float32Array;
  /** Inter-voltage registered individual Scan 1 & Scan 2 (present when repeat scan exists) */
  alignedScan1?: Float32Array;
  alignedScan2?: Float32Array;
  /** Registered physical current frame in nA (present for raw .ibw stacks) */
  physicalAlignedNa?: Float32Array;
  /** Inter-voltage registered individual Scan 1 & Scan 2 in nA */
  physicalAlignedScan1Na?: Float32Array;
  physicalAlignedScan2Na?: Float32Array;
  /** Registered topography frame in nm (present for raw .ibw stacks) */
  topoAlignedNm?: Float32Array;
  saturatedFraction?: number;
  isSaturated?: boolean;
  drift: DriftSample;
}

export interface MasterMaps {
  size: number;
  std: Float32Array;
  range: Float32Array;
  pca: Float32Array;
  dog: Float32Array;
  pcaExplainedVarianceRatio: number;
}

export interface TrackPoint {
  biasV: number;
  xNm: number;
  yNm: number;
  xPx: number;
  yPx: number;
  refined: boolean; // true if locally refined in high-CNR frame, false if held/interpolated
  localPeakContrast: number;
}

export interface SpectrumPoint {
  biasV: number;
  iDefect: number;
  iBg: number;
  sigmaBg: number;
  iDiff: number;
  /** Per-defect I_diff extracted separately from Scan 1 and Scan 2 (when both scans exist) */
  iDiffScan1?: number;
  iDiffScan2?: number;
  /** Half-spread / standard error of the mean across repeat scans: 0.5 * |iDiffScan1 - iDiffScan2| */
  repeatErr?: number;
  cnr: number;
  reliable: boolean;
  /** Whole-frame amplifier saturation flag (>= 0.5% pixels at ±19.5 nA) */
  isSaturated?: boolean;
  /** Fraction of defect core pixels (r <= r1) hitting ±19.5 nA amplifier rail */
  coreSaturatedFraction?: number;
  /** Fraction of background annulus pixels (r2 <= r <= r3) hitting ±19.5 nA amplifier rail */
  bgSaturatedFraction?: number;
  /** True when either core or background annulus contains saturated rail pixels */
  localSaturated?: boolean;
  /** Savitzky-Golay smoothed I_diff(V) */
  iDiffSmooth: number;
  /** Numerical dI_diff/dV proportional to local density of states (LDOS) */
  dIdV: number;
  /** Normalized conductance (dI/dV) / (|I/V| + eps) */
  normConductance: number;
}

export interface InGapPeak {
  biasV: number;
  magnitude: number;
  polarity: 'positive' | 'negative';
  label: string;
}

export interface InGapWindow {
  startV: number;
  endV: number;
  peakV: number;
  peakCnr: number;
  peakDidV: number;
  meanIDiff: number;
  polarityInverted: boolean;
  confidence: 'high' | 'moderate' | 'tentative';
  mechanism: string;
}

export interface DefectMorphology {
  fwhmNm: number;
  fovFraction: number;
  aspectRatio: number;
  eccentricity: number;
  radialDecayPerNm: number;
  posBiasPolarity: 'dark_suppressed' | 'bright_enhanced' | 'neutral';
  negBiasPolarity: 'dark_suppressed' | 'bright_enhanced' | 'neutral';
  rectificationRatio: number;
  edgeProximity: 'interior' | 'near_border';
  morphologyClass: string;
  jointClassification: string;
}

export interface DefectTrack {
  id: string;
  label: string;
  isManualProbe: boolean;
  masterXNm: number;
  masterYNm: number;
  masterXPx: number;
  masterYPx: number;
  estimatedRadiusNm: number;
  masterScore: number;
  color: string;
  overlappingNeighborIds: string[];
  track: TrackPoint[];
  spectrum: SpectrumPoint[];
  reliableCount: number;
  unreliableRanges: Array<{ startV: number; endV: number }>;
  inGapPeaks: InGapPeak[];
  inGapWindows: InGapWindow[];
  morphology: DefectMorphology;
  maxCnr: number;
  meanCnr: number;
  /** Contrast sign inversion detected between positive and negative bias */
  contrastInversion: boolean;
  /** Stack-averaged local height contrast (core minus annulus, in nm) from IBW topography */
  topoDeltaNm?: number;
  topoSignature?: 'protrusion' | 'depression' | 'flat' | 'unavailable';
  clusterId: number;
  clusterLabel: string;
  pcaCoords: [number, number];
}

export interface TerraceSample {
  id: string;
  label: string;
  xNm: number;
  yNm: number;
  clusterId: number;
  clusterLabel: string;
  pcaCoords: [number, number];
  spectrum: number[];
}

export interface ClusterSummary {
  clusterId: number;
  label: string;
  color: string;
  memberCount: number;
  centroidPeakBiasV: number;
  description: string;
}

export interface PipelineParams {
  destripe: boolean;
  registrationMinQuality: number;
  masterProjection: MasterProjectionMode;
  detectionThresholdSigma: number;
  minDefectSeparationNm: number;
  r1CoreNm: number;
  r2InnerNm: number;
  r3OuterNm: number;
  cnrThreshold: number;
  savgolWindow: 5 | 7 | 9;
  clusterK: 2 | 3 | 4 | 5;
  /** Lower bound (V) of sub-gap window searched for in-gap / mid-gap defect states */
  subGapMinV: number;
  /** Upper bound (V) of sub-gap window searched for in-gap / mid-gap defect states */
  subGapMaxV: number;
  /** Automatically estimate sub-gap bounds from pristine terrace I_bg(V) onset when physical nA is available */
  autoSubGapWindow: boolean;
}

export interface PipelineOutput {
  size: number;
  fovNm: number;
  frameCount: number;
  biasCount: number;
  currentUnit: 'nA' | 'norm';
  hasTopography: boolean;
  saturatedFrameCount: number;
  meanRepeatNoise: number;
  sweepOrder: 'descending' | 'ascending' | 'single';
  /** Active sub-gap window [minV, maxV] used for in-gap state detection */
  activeSubGapWindow: [number, number];
  frames: AlignedBiasFrame[];
  masterMaps: MasterMaps;
  defects: DefectTrack[];
  terraceSamples: TerraceSample[];
  clusters: ClusterSummary[];
  pcaVarianceExplained: [number, number];
  /** Mean silhouette score in [-1, 1] for the joint clustering (null when k < 2 or n <= k) */
  clusterSilhouette: number | null;
  computeTimeMs: number;
}

export const DEFAULT_PIPELINE_PARAMS: PipelineParams = {
  destripe: true,
  registrationMinQuality: 0.14,
  masterProjection: 'std',
  detectionThresholdSigma: 2.6,
  minDefectSeparationNm: 14.0,
  r1CoreNm: 4.5,
  r2InnerNm: 8.5,
  r3OuterNm: 15.0,
  cnrThreshold: 2.0,
  savgolWindow: 5,
  clusterK: 3,
  subGapMinV: -1.75,
  subGapMaxV: 0.90,
  autoSubGapWindow: false,
};

/**
 * Returns FOV-scaled default pipeline parameters.
 * High-magnification 10 nm scans (Datasets 3 & 4) feature broad ~4 nm defects
 * spanning 35–45% of the FOV, requiring proportionally wider annulus radii
 * so the background ring samples pristine MoS2 terrace outside the defect halo.
 */
export function getParamsForFov(fovNm: number): PipelineParams {
  if (fovNm <= 20) {
    const scale10 = fovNm / 10.0;
    return {
      ...DEFAULT_PIPELINE_PARAMS,
      detectionThresholdSigma: 2.2,
      minDefectSeparationNm: Number(Math.max(2.0, 3.2 * scale10).toFixed(1)),
      r1CoreNm: Number(Math.max(0.8, 1.4 * scale10).toFixed(1)),
      r2InnerNm: Number(Math.max(1.8, 2.7 * scale10).toFixed(1)),
      r3OuterNm: Number(Math.max(3.0, 4.4 * scale10).toFixed(1)),
      cnrThreshold: 1.8,
      clusterK: 2,
    };
  }
  const scale = fovNm / 85.0;
  return {
    ...DEFAULT_PIPELINE_PARAMS,
    minDefectSeparationNm: Number(Math.max(3.5, 14.0 * scale).toFixed(1)),
    r1CoreNm: Number(Math.max(1.2, 4.5 * scale).toFixed(1)),
    r2InnerNm: Number(Math.max(2.4, 8.5 * scale).toFixed(1)),
    r3OuterNm: Number(Math.max(4.0, 15.0 * scale).toFixed(1)),
  };
}
