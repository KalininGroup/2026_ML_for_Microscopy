import type { MaskType, MetricKey } from './microrestore'
import { tr } from './i18n'

export type RealMaskType = Exclude<MaskType, 'custom'>

export const MODALITY_LABELS: Record<string, string> = {
  afm_height: 'AFM Height',
  pfm_amplitude: 'PFM Amplitude',
  topography: 'Topography',
  kpfm: 'KPFM',
  haadf_stem: 'HAADF-STEM',
}

// Los textos son getters para que cambien al cambiar de idioma.
export const MASK_LABELS: Record<RealMaskType, string> = {
  get scan_lines() { return tr('Líneas de barrido', 'Scan lines') },
  get random_lines() { return tr('Líneas aleatorias', 'Random lines') },
  get large_region() { return tr('Región grande', 'Large region') },
  get small_holes() { return tr('Huecos pequeños', 'Small holes') },
  get dropped_pixels() { return tr('Píxeles perdidos', 'Dropped pixels') },
  get early_stop() { return tr('Barrido interrumpido', 'Early-stopped scan') },
}

export const MASK_TYPES = Object.keys(MASK_LABELS) as RealMaskType[]

export const MASK_HINTS: Record<RealMaskType, string> = {
  get scan_lines() { return tr('Filas distribuidas regularmente.', 'Evenly spaced rows.') },
  get random_lines() { return tr('Filas perdidas al azar.', 'Rows lost at random.') },
  get large_region() { return tr('Un rectángulo completo sin datos.', 'A whole rectangle with no data.') },
  get small_holes() { return tr('Huecos circulares dispersos.', 'Scattered circular holes.') },
  get dropped_pixels() { return tr('Píxeles sueltos sin medir.', 'Isolated unmeasured pixels.') },
  get early_stop() { return tr('Las últimas filas del barrido no se midieron.', 'The last rows of the scan were never measured.') },
}

interface MetricInfo {
  label: string
  hint: string
  digits?: number
  percent?: boolean
}

export const METRIC_INFO: Record<MetricKey, MetricInfo> = {
  rmse: { label: 'RMSE', get hint() { return tr('Error cuadrático medio en los huecos. Menor es mejor.', 'Root-mean-square error in the gaps. Lower is better.') }, digits: 4 },
  rmse_normalized: {
    get label() { return tr('Error normalizado', 'Normalized error') },
    get hint() { return tr('RMSE dividido por el rango de la imagen. Comparable entre imágenes y modalidades. Menor es mejor.', 'RMSE divided by the image range. Comparable across images and modalities. Lower is better.') },
    percent: true,
  },
  ssim: { label: 'SSIM', get hint() { return tr('Similitud estructural con el original (0–1). Mayor es mejor.', 'Structural similarity to the original (0–1). Higher is better.') }, digits: 3 },
  nll: { label: 'NLL', get hint() { return tr('Log-verosimilitud negativa gaussiana. Puede ser negativa; menor es mejor.', 'Gaussian negative log-likelihood. It can be negative; lower is better.') }, digits: 2 },
  coverage_1sigma: { get label() { return tr('Cobertura 1σ', '1σ coverage') }, get hint() { return tr('Fracción de huecos con error ≤ 1σ. Ideal ≈ 68 %.', 'Fraction of gap pixels with error ≤ 1σ. Ideal ≈ 68 %.') }, percent: true },
  coverage_2sigma: { get label() { return tr('Cobertura 2σ', '2σ coverage') }, get hint() { return tr('Fracción de huecos con error ≤ 2σ. Ideal ≈ 95 %.', 'Fraction of gap pixels with error ≤ 2σ. Ideal ≈ 95 %.') }, percent: true },
  error_std_corr: {
    get label() { return tr('Corr. error–σ', 'Error–σ corr.') },
    get hint() { return tr('Correlación entre error absoluto e incertidumbre. Mayor indica que σ señala dónde falla.', 'Correlation between absolute error and uncertainty. Higher means σ points to where it fails.') },
    digits: 2,
  },
}

export const METRIC_KEYS = Object.keys(METRIC_INFO) as MetricKey[]

export function formatMetric(key: MetricKey, value: number | null | undefined): string {
  if (value === null || value === undefined) return tr('Sin referencia', 'No reference')
  const info = METRIC_INFO[key]
  if (info.percent) return `${(value * 100).toFixed(1)} %`
  return value.toFixed(info.digits ?? 3)
}
