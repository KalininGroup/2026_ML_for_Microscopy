// Cliente de la API de MicroRestore (reto 1.27).
// Usa solo las cuatro rutas públicas. No necesita claves privadas.

export type Modality = 'afm_height' | 'pfm_amplitude' | 'topography' | 'kpfm' | 'haadf_stem'
export type MaskType =
  | 'scan_lines'
  | 'random_lines'
  | 'large_region'
  | 'small_holes'
  | 'dropped_pixels'
  | 'early_stop'
  | 'custom'
export type MapName = 'masked_image' | 'mean_image' | 'std_image' | 'mask_image' | 'abs_error_image'
export type ImageInput = string | Blob | Array<number | null> | Array<Array<number | null>>

export interface MaskParams {
  fraction?: number
  percentage?: number
  percent?: number
  porcentaje?: number
  seed?: number
  width?: number
  height?: number
  x?: number
  y?: number
  radius?: number
  line_width?: number
  gap_width?: number
}

export type MaskKind = 'scan_lines' | 'random_lines' | 'lakes' | 'blobs' | 'dropped_pixels' | 'cutoff'
export type Dataset = Exclude<Modality, 'haadf_stem'> | 'stem'

export interface Sample {
  id: string
  modality: Modality
  name: string
  thumbnail: string
  synthetic: false
  dataset: Dataset
  mask_kind: MaskKind
  mask_type: Exclude<MaskType, 'custom'>
  missing_fraction: number
}

export interface Catalog {
  collection: 'official'
  samples: Record<Modality, Sample[]>
  total: number
  synthetic: false
  source_sha256: string
}

export interface Metrics {
  rmse: number | null
  rmse_normalized: number | null
  ssim: number | null
  nll: number | null
  coverage_1sigma: number | null
  coverage_2sigma: number | null
  error_std_corr: number | null
}
export type MetricKey = keyof Metrics

export interface CurvePoint {
  sigma: number
  expected: number
  observed: number
}

export interface Scale {
  min: number
  max: number
}

export type PredictionInput = (
  | { sample_id: string; image?: never }
  | { image: ImageInput; sample_id?: never }
) & {
  mask_type?: MaskType
  mask_params?: MaskParams
  mask?: ImageInput
  modality?: Modality
  has_ground_truth?: boolean
  ground_truth?: ImageInput
  format?: 'matrix' | 'base64' | 'both'
  // structured: extrapola escaneos detenidos y respeta redes periódicas (más lento, ~3 s).
  method?: 'local' | 'structured'
}

// Petición que devuelve imágenes PNG (por defecto).
export type ImageRequest = PredictionInput & { format?: 'base64' | 'both' }

// Resumen de regiones fiables según σ relativa al rango de las mediciones (ver backend/algorithms/reliability.js).
export interface Reliability {
  status: 'ok' | 'caution' | 'unreliable'
  fractions: { reliable: number; caution: number; unreliable: number }
  thresholds: { caution: number; unreliable: number }
  expected_error: { reliable: number; caution: number; unreliable: number }
  hidden: number
}

export interface Prediction<T = string> {
  sample_id: string | null
  mask_kind?: MaskKind
  dataset?: Dataset
  modality: Modality | null
  synthetic: false | null
  width: 256
  height: 256
  method: 'local' | 'structured' | 'hybrid'
  gemini_model: string | null
  mask_type: MaskType
  mask_params: MaskParams
  missing: number
  missing_fraction: number
  has_ground_truth: boolean
  calibrated: boolean
  format: 'base64' | 'matrix' | 'both'
  mime_type: 'image/png' | null
  masked_image: T
  mean_image: T
  std_image: T
  mask_image: T
  abs_error_image?: T
  // Solo con format 'both': las mismas matrices normalizadas que devuelve format 'matrix'.
  matrices?: Partial<Record<MapName, number[][]>>
  calibration: Calibration | null
  // Solo con method 'structured': qué estrategia eligió la validación interna.
  strategy?: Strategy | null
  reliability?: Reliability
  min: number
  max: number
  scales: Partial<Record<MapName, Scale>>
  metrics: Metrics
  calibration_curve: CurvePoint[]
  sigma_floor: number | null
}

export interface Calibration {
  method: string
  factor: number
  samples: number
  trials: number
  applied: boolean
}

export interface Strategy {
  kind: 'local' | 'fourier' | 'blend' | 'cutoff' | 'flat'
  fourier_weight?: number
  fourier_stage?: number
  orient?: 'bottom' | 'top' | 'left' | 'right'
  model?: string
}

export interface CaseItem extends Prediction<string> {
  rank: number
  validation: 'observed_holdout'
  sample_id: string
  held_pixels: number
  abs_error_image: string
  mask_type: Exclude<MaskType, 'custom'>
}

export interface CasesResponse {
  validation: 'observed_holdout'
  order: 'worst' | 'best'
  total: number
  mask_params: MaskParams
  cases: CaseItem[]
}

export interface CasesQuery {
  order?: 'worst' | 'best'
  limit?: number
  modality?: Modality
  mask_type?: Exclude<MaskType, 'custom'>
}

export interface Summary {
  metrics: Metrics
  valid_counts: Record<MetricKey, number>
  calibration_curve: CurvePoint[]
}

export interface BenchmarkGroup extends Summary {
  modality: Modality
  mask_type: Exclude<MaskType, 'custom'>
  count: number
  masked_pixels_per_image: number
  held_pixels: number
}

export interface Benchmark extends Summary {
  method: 'local'
  synthetic: false
  validation: 'observed_holdout'
  generated_at: string
  mask_params: MaskParams
  held_pixels: number
  observed_pixels: number
  sample_count: number
  case_count: number
  groups: BenchmarkGroup[]
  cases?: Array<{ sample_id: string; modality: Modality; mask_type: Exclude<MaskType, 'custom'>; metrics: Metrics }>
  aggregation: Record<string, string>
  // Resultados de las 122 imágenes oficiales puntuadas por el servidor del reto (null si no hay).
  official?: Official | null
  // Validación con las seis formas de pérdida y su incertidumbre fuera de muestra (null si no hay).
  masked_validation?: MaskedValidation | null
}

export interface Stat {
  value: number
  lo: number
  hi: number
}

export interface UncertaintyStats {
  corr: Stat | null
  crps: Stat | null
  nll: Stat | null
  calib_error: Stat | null
  cov50: Stat | null
  cov80: Stat | null
  cov90: Stat | null
  cov95: Stat | null
  sharpness: Stat | null
  images: number
}

export interface PhysicsStats {
  gradient_ratio: Stat | null
  roughness_ratio: Stat | null
  edge_preservation: Stat | null
  fourier_peak_recovery?: Stat | null
  fourier_peak_intensity?: Stat | null
}

export interface MaskedValidation {
  protocol: { runs: number; images: number; masks: string[]; fractions: Record<string, number>; folds: number; description: string; leakage: string; limitation: string }
  methods: string[]
  nrmse: {
    global: Record<string, Stat | null>
    by_modality: Record<string, Record<string, Stat | null>>
    by_mask: Record<string, Record<string, Stat | null>>
  }
  physics: Record<string, Record<string, PhysicsStats>>
  uncertainty: {
    variants: Record<
      string,
      {
        global: UncertaintyStats
        risk_coverage: Array<{ coverage: number; nrmse: number }>
        by_modality: Record<string, UncertaintyStats>
        by_mask: Record<string, UncertaintyStats>
      }
    >
  }
  reliability: { thresholds: { caution: number; unreliable: number }; expected_error: { reliable: number; caution: number; unreliable: number } }
}

export type OfficialMetric = 'nrmse' | 'nmae' | 'psnr' | 'ssim' | 'pearson' | 'crps' | 'calib_error' | 'coverage_90' | 'unc_err_corr'
export type OfficialScores = Record<OfficialMetric, number> & { n?: number }

export interface OfficialMethod {
  generated_at: string
  overall: Record<OfficialMetric, number>
  datasets: Record<string, { images: number; overall: OfficialScores; by_group: Record<string, OfficialScores> }>
}

export interface Official {
  source: string
  space: string
  image_count: number
  metrics: OfficialMetric[]
  final_method: string
  methods: Record<string, OfficialMethod>
}

export class ApiError extends Error {
  status: number
  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

export interface MicroRestore {
  samples(signal?: AbortSignal): Promise<Catalog>
  benchmark(signal?: AbortSignal): Promise<Benchmark>
  cases(query?: CasesQuery, signal?: AbortSignal): Promise<CasesResponse>
  predict(input: PredictionInput & { format: 'matrix' }, signal?: AbortSignal): Promise<Prediction<number[][]>>
  predict(input: ImageRequest, signal?: AbortSignal): Promise<Prediction<string>>
}

export function createMicroRestore(baseUrl = 'http://127.0.0.1:3000'): MicroRestore {
  const base = baseUrl.replace(/\/+$/, '').replace(/\/api$/, '')

  async function request<T>(path: string, body?: FormData | object | null, signal?: AbortSignal): Promise<T> {
    const options: RequestInit = { signal, credentials: 'omit' }
    if (body) {
      options.method = 'POST'
      if (body instanceof FormData) {
        options.body = body
      } else {
        options.headers = { 'Content-Type': 'application/json' }
        options.body = JSON.stringify(body)
      }
    }
    const response = await fetch(`${base}/api/${path}`, options)
    const json = (await response.json().catch(() => null)) as (T & { error?: string }) | null
    if (!response.ok || !json) {
      throw new ApiError(
        json?.error || `La API respondió con estado ${response.status}. Revisa el dominio del backend.`,
        response.status,
      )
    }
    return json
  }

  function predict(input: PredictionInput, signal?: AbortSignal) {
    // Con archivos se utiliza multipart. El navegador crea el boundary.
    if (Object.values(input).some((value) => value instanceof Blob)) {
      const form = new FormData()
      for (const [key, value] of Object.entries(input)) {
        if (value == null) continue
        if (value instanceof Blob) form.set(key, value)
        else form.set(key, typeof value === 'string' ? value : JSON.stringify(value))
      }
      return request('predict', form, signal)
    }
    return request('predict', input, signal)
  }

  return {
    samples: (signal) => request<Catalog>('samples?collection=official', null, signal),
    benchmark: (signal) => request<Benchmark>('benchmark', null, signal),
    cases: (query = {}, signal) => {
      const params = new URLSearchParams()
      for (const [key, value] of Object.entries(query)) if (value !== undefined) params.set(key, String(value))
      const qs = params.toString()
      return request<CasesResponse>(qs ? `cases?${qs}` : 'cases', null, signal)
    },
    predict: predict as MicroRestore['predict'],
  }
}

// Sirve también para la miniatura, que ya incluye el prefijo.
export function pngSrc(value: string): string
export function pngSrc(value: string | null | undefined): string | null
export function pngSrc(value: string | null | undefined): string | null {
  if (!value) return null
  return value.startsWith('data:') ? value : `data:image/png;base64,${value}`
}
