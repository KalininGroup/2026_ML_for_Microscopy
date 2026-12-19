import type { BenchmarkGroup, MetricKey, OfficialMethod, OfficialMetric, OfficialScores } from './microrestore'
import { tr } from './i18n'

// Ayudas para colorear el dashboard. t = 0 es "bueno" y t = 1 es "malo".
const clamp = (x: number) => Math.max(0, Math.min(1, x))

export const IDEAL: Partial<Record<MetricKey, number>> = { coverage_1sigma: 0.6827, coverage_2sigma: 0.9545 }

// Cuánto se aleja un valor de lo deseable, entre 0 y 1.
// `row` son los valores de la misma modalidad para comparar sus grupos de máscaras.
export function badness(key: MetricKey, value: number | null | undefined, row: Array<number | null | undefined> = []): number | null {
  if (value == null) return null
  const ideal = IDEAL[key]
  if (ideal !== undefined) return clamp(Math.abs(value - ideal) / 0.2)
  if (key === 'ssim' || key === 'error_std_corr') return clamp(1 - value)
  if (key === 'rmse_normalized') return clamp(value / 0.2)
  // rmse, nll: menor es mejor, comparado dentro de la fila
  const vals = row.filter((v): v is number => v != null)
  const min = Math.min(...vals)
  const max = Math.max(...vals)
  return max === min ? 0 : clamp((value - min) / (max - min))
}

// Sobre fondo oscuro: verde azulado = bien, naranja = mal. El número siempre se muestra en la celda.
export function cellColor(t: number | null): string {
  if (t == null) return 'transparent'
  return `hsl(${Math.round(175 - 150 * t)} 62% 22%)`
}

export function groupBenchmark(groups: BenchmarkGroup[]) {
  const modalities = [...new Set(groups.map((g) => g.modality))]
  const maskTypes = [...new Set(groups.map((g) => g.mask_type))]
  const byKey = new Map(groups.map((g) => [`${g.modality}|${g.mask_type}`, g]))
  return { modalities, maskTypes, get: (m: string, t: string) => byKey.get(`${m}|${t}`) }
}

// ---------------------------------------------------------------- resultados oficiales

export const OFFICIAL_INFO: Record<OfficialMetric, { label: string; hint: string; better: 'low' | 'high' | 'target'; digits: number }> = {
  nrmse: { label: 'NRMSE', get hint() { return tr('Error cuadrático medio / rango de la imagen', 'Root-mean-square error / image range') }, better: 'low', digits: 3 },
  nmae: { label: 'NMAE', get hint() { return tr('Error absoluto medio / rango', 'Mean absolute error / range') }, better: 'low', digits: 3 },
  psnr: { label: 'PSNR', get hint() { return tr('Relación señal-ruido de pico (dB)', 'Peak signal-to-noise ratio (dB)') }, better: 'high', digits: 1 },
  ssim: { label: 'SSIM', get hint() { return tr('Similitud estructural en los huecos', 'Structural similarity in the gaps') }, better: 'high', digits: 3 },
  pearson: { label: 'Pearson', get hint() { return tr('Correlación con los valores reales', 'Correlation with the true values') }, better: 'high', digits: 3 },
  crps: { label: 'CRPS', get hint() { return tr('Exactitud e incertidumbre en un número', 'Accuracy and uncertainty in one number') }, better: 'low', digits: 4 },
  calib_error: { get label() { return tr('Error de calibración', 'Calibration error') }, get hint() { return tr('Diferencia media entre cobertura real y anunciada (50/80/90/95 %)', 'Mean gap between actual and nominal coverage (50/80/90/95 %)') }, better: 'low', digits: 3 },
  coverage_90: { get label() { return tr('Cobertura 90 %', '90 % coverage') }, get hint() { return tr('Píxeles con el valor real dentro de ±1,645σ (ideal 0,90)', 'Pixels whose true value lies within ±1.645σ (ideal 0.90)') }, better: 'target', digits: 3 },
  unc_err_corr: { get label() { return tr('Corr. σ–error', 'σ–error corr.') }, get hint() { return tr('¿σ crece donde crece el error?', 'Does σ grow where the error grows?') }, better: 'high', digits: 3 },
}

export const OFFICIAL_METHODS: Array<{ id: string; label: string; detail: string }> = [
  { id: 'structured', label: 'MicroRestore', get detail() { return tr('AR / Fourier / biarmónica / traslaciones + σ calibrada por imagen (final)', 'AR / Fourier / biharmonic / shifts + per-image calibrated σ (final)') } },
  { id: 'sigma_model', get label() { return tr('MicroRestore + modelo de σ', 'MicroRestore + σ model') }, get detail() { return tr('Misma media; σ corregida por un modelo global (descartado: peor calibración)', 'Same mean; σ corrected by a global model (discarded: worse calibration)') } },
  { id: 'structured_v2', get label() { return tr('MicroRestore v2', 'MicroRestore v2') }, get detail() { return tr('Versión anterior: AR / Fourier + σ calibrada', 'Previous version: AR / Fourier + calibrated σ') } },
  { id: 'calibrated', get label() { return tr('Interpolación local calibrada', 'Calibrated local interpolation') }, get detail() { return tr('Interpolación local + σ calibrada', 'Local interpolation + calibrated σ') } },
  { id: 'raw', get label() { return tr('Interpolación local sin calibrar', 'Uncalibrated local interpolation') }, get detail() { return tr('Interpolación local, σ bruta', 'Local interpolation, raw σ') } },
]

export const OFFICIAL_DATASETS: Record<string, string> = {
  afm_height: 'AFM Height',
  pfm_amplitude: 'PFM Amplitude',
  topography: 'Topography',
  kpfm: 'KPFM',
  stem: 'HAADF-STEM',
}

export const OFFICIAL_MASKS: Record<string, string> = {
  get scan_lines() { return tr('Líneas de barrido', 'Scan lines') },
  get random_lines() { return tr('Líneas aleatorias', 'Random lines') },
  get lakes() { return tr('Región grande', 'Large region') },
  get blobs() { return tr('Huecos pequeños', 'Small holes') },
  get dropped_pixels() { return tr('Píxeles perdidos', 'Dropped pixels') },
  get cutoff() { return tr('Barrido interrumpido', 'Early-stopped scan') },
}

export function formatOfficial(key: OfficialMetric, v: number | undefined): string {
  const text = v == null || !Number.isFinite(v) ? '—' : v.toFixed(OFFICIAL_INFO[key].digits)
  return tr(text.replace('.', ','), text)
}

// t entre 0 (mejor de la columna) y 1 (peor), según la dirección de la métrica.
export function officialBadness(key: OfficialMetric, value: number, column: number[]): number {
  const info = OFFICIAL_INFO[key]
  const score = (v: number) => (info.better === 'target' ? Math.abs(v - 0.9) : info.better === 'low' ? v : -v)
  const vals = column.map(score)
  const min = Math.min(...vals), max = Math.max(...vals)
  return max === min ? 0 : clamp((score(value) - min) / (max - min))
}

// Promedio por tipo de máscara sobre los datasets (cada dataset pesa igual).
export function byMask(method: OfficialMethod): Record<string, OfficialScores> {
  const acc: Record<string, OfficialScores[]> = {}
  for (const d of Object.values(method.datasets)) for (const [k, v] of Object.entries(d.by_group)) (acc[k] ??= []).push(v)
  return Object.fromEntries(
    Object.entries(acc).map(([k, list]) => [
      k,
      Object.fromEntries((Object.keys(OFFICIAL_INFO) as OfficialMetric[]).map((m) => [m, list.reduce((a, v) => a + v[m], 0) / list.length])) as OfficialScores,
    ]),
  )
}
