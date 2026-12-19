import type { Prediction } from './microrestore'
import { MASK_LABELS } from './labels'
import { tr } from './i18n'

export type WarningLevel = 'info' | 'warn' | 'danger'
export interface Warning {
  level: WarningLevel
  text: string
}

// Convierte los datos de la respuesta en avisos claros, no técnicos.
export function buildWarnings(r: Prediction): Warning[] {
  const out: Warning[] = []
  if (r.mask_kind) {
    out.push({
      level: 'info',
      text: tr('Los organizadores del reto 1.27 conservan la referencia completa. El servidor oficial evalúa la media y la desviación estándar de los píxeles faltantes. Esta vista solo muestra la reconstrucción local.', 'The challenge 1.27 organizers keep the full reference. The official server scores the mean and standard deviation of the missing pixels. This view only shows the local reconstruction.'),
    })
  }
  if (r.calibrated) {
    out.push({
      level: 'info',
      text: tr('La calibración interna copia la forma de los huecos sobre zonas medidas y ajusta σ según el error observado. Una validación independiente permite comprobar su precisión.', 'Internal calibration copies the shape of the gaps onto measured areas and scales σ to the observed error. An independent validation lets you check its accuracy.'),
    })
  } else {
    out.push({
      level: 'warn',
      text: tr('La incertidumbre de esta reconstrucción no está calibrada. Úsala para comparar zonas de una misma imagen.', 'The uncertainty of this reconstruction is not calibrated. Use it to compare areas within the same image.'),
    })
  }
  const s = r.strategy
  if (s?.kind === 'cutoff' && s.model === 'shift') {
    out.push({ level: 'info', text: tr('Se detectó un escaneo detenido sobre una estructura que se repite: la zona sin medir se rellena copiando y promediando las traslaciones de la red medidas arriba. La media conserva la red pero no el ruido; σ crece con la distancia a la última línea medida.', 'A stopped scan over a repeating structure was detected: the unmeasured area is filled by copying and averaging the lattice translations measured above. The mean keeps the lattice but not the noise; σ grows with distance from the last measured line.') })
  } else if (s?.kind === 'cutoff') {
    out.push({ level: 'info', text: tr('Se detectó un escaneo detenido: la zona sin medir se predice continuando el barrido. La media tiende al valor promedio y σ crece con la distancia a la última línea medida.', 'A stopped scan was detected: the unmeasured area is predicted by continuing the scan. The mean drifts toward the average value and σ grows with distance from the last measured line.') })
  } else if (s && (s.kind === 'fourier' || s.kind === 'blend')) {
    out.push({ level: 'info', text: tr(`La imagen tiene estructura periódica: el relleno usa la red detectada en Fourier (peso ${Math.round((s.fourier_weight ?? 0) * 100)} %) además de la interpolación local.`, `The image has a periodic structure: the fill uses the lattice detected with Fourier (weight ${Math.round((s.fourier_weight ?? 0) * 100)} %) in addition to local interpolation.`) })
  }
  const rel = r.reliability;
  if (rel && rel.status !== 'ok') {
    const pct = (x: number) => (x * 100).toFixed(0)
    const bad = rel.fractions.unreliable, mid = rel.fractions.caution
    out.push({
      level: rel.status === 'unreliable' ? 'danger' : 'warn',
      text: tr(
        `Zonas no fiables: el ${pct(bad)} % de los huecos tiene σ ≥ ${pct(rel.thresholds.unreliable)} % del rango (error esperado ≈ ${pct(rel.expected_error.unreliable)} % del rango) y otro ${pct(mid)} % exige cautela. Trata esas zonas como hipótesis, no como medida.`,
        `Unreliable areas: ${pct(bad)} % of the gaps have σ ≥ ${pct(rel.thresholds.unreliable)} % of the range (expected error ≈ ${pct(rel.expected_error.unreliable)} % of the range) and another ${pct(mid)} % calls for caution. Treat those areas as hypotheses, not measurements.`,
      ),
    })
  }
  if (r.missing_fraction > 0.4) {
    out.push({
      level: 'danger',
      text: tr(`Falta el ${(r.missing_fraction * 100).toFixed(0)} % de la imagen. La reconstrucción es muy especulativa.`, `${(r.missing_fraction * 100).toFixed(0)} % of the image is missing. The reconstruction is highly speculative.`),
    })
  }
  if (r.mask_type === 'large_region' || r.mask_type === 'early_stop') {
    out.push({
      level: 'warn',
      text: tr(`Con «${MASK_LABELS[r.mask_type]}» el algoritmo extrapola lejos del dato visible: puede perderse la forma de granos, bordes de dominio o el período de una red.`, `With “${MASK_LABELS[r.mask_type]}” the algorithm extrapolates far from visible data: grain shapes, domain walls or a lattice period may be lost.`),
    })
  }
  if (!r.has_ground_truth) {
    if (!r.mask_kind) out.push({ level: 'info', text: tr('Para medir el error real hace falta una imagen completa de referencia.', 'Measuring the real error requires a full reference image.') })
    return out
  }
  const m = r.metrics
  if (m.coverage_2sigma != null && m.coverage_2sigma < 0.85) {
    out.push({
      level: 'danger',
      text: tr(`Solo el ${(m.coverage_2sigma * 100).toFixed(0)} % de los huecos cae dentro de 2σ (ideal ≈ 95 %): la incertidumbre está subestimada.`, `Only ${(m.coverage_2sigma * 100).toFixed(0)} % of gap pixels fall within 2σ (ideal ≈ 95 %): uncertainty is underestimated.`),
    })
  }
  if (m.coverage_2sigma != null && m.coverage_2sigma > 0.99) {
    out.push({ level: 'info', text: tr('La incertidumbre parece sobrestimada (cobertura 2σ cercana al 100 %).', 'Uncertainty looks overestimated (2σ coverage close to 100 %).') })
  }
  return out
}
