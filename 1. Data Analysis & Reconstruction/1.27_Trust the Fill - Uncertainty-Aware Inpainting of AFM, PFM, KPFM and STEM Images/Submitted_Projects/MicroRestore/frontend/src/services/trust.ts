// Lógica del trust filter. Trabaja con las matrices de POST /api/predict (format: 'matrix').
// Las matrices vienen normalizadas a [0, 1]; con scales[mapa] se recuperan las unidades:
//   valor_real = min + valor * (max - min)
import type { Prediction, Scale } from './microrestore'

export type Matrix = Prediction<number[][]>

// Con format 'both' la respuesta trae los PNG y, aparte, las matrices normalizadas.
export function matrixFrom(result: Prediction): Matrix | null {
  const m = result.matrices
  if (!m?.masked_image || !m.mean_image || !m.std_image || !m.mask_image) return null
  return {
    ...result,
    format: 'matrix',
    masked_image: m.masked_image,
    mean_image: m.mean_image,
    std_image: m.std_image,
    mask_image: m.mask_image,
    abs_error_image: m.abs_error_image,
  }
}

export function toUnits(value: number, scale?: Scale): number {
  return scale ? scale.min + value * (scale.max - scale.min) : value
}

// Valores de σ (en unidades reales) de los píxeles faltantes, ordenados de menor a mayor.
export function missingSigmas(matrix: Matrix): number[] {
  const { std_image: std, mask_image: mask, scales } = matrix
  const out: number[] = []
  for (let y = 0; y < mask.length; y++) {
    for (let x = 0; x < mask[y].length; x++) {
      if (mask[y][x] > 0.5) out.push(toUnits(std[y][x], scales.std_image))
    }
  }
  return out.sort((a, b) => a - b)
}

// Umbral de σ que deja confiable al `keepPercent` % de los huecos con menor σ.
export function thresholdFor(sortedSigmas: number[], keepPercent: number): number {
  if (!sortedSigmas.length) return 0
  if (keepPercent >= 100) return Infinity
  const k = Math.floor((sortedSigmas.length * keepPercent) / 100)
  return k <= 0 ? -Infinity : sortedSigmas[k - 1]
}

export interface TrustStats {
  missing: number
  trusted: number
  rejected: number
  trustedFraction: number
  meanErrorTrusted: number | null
  meanErrorRejected: number | null
}

// Resumen del filtro. Si hay error real (abs_error_image) compara el error medio
// de las zonas confiables contra las descartadas: así se ve si σ señala dónde falla.
export function trustStats(matrix: Matrix, threshold: number): TrustStats {
  const { std_image: std, mask_image: mask, abs_error_image: err, scales } = matrix
  let missing = 0
  let trusted = 0
  let errTrusted = 0
  let errRejected = 0
  for (let y = 0; y < mask.length; y++) {
    for (let x = 0; x < mask[y].length; x++) {
      if (mask[y][x] <= 0.5) continue
      missing++
      const ok = toUnits(std[y][x], scales.std_image) <= threshold
      if (ok) trusted++
      if (err) {
        const e = toUnits(err[y][x], scales.abs_error_image)
        if (ok) errTrusted += e
        else errRejected += e
      }
    }
  }
  const rejected = missing - trusted
  return {
    missing,
    trusted,
    rejected,
    trustedFraction: missing ? trusted / missing : 0,
    meanErrorTrusted: err && trusted ? errTrusted / trusted : null,
    meanErrorRejected: err && rejected ? errRejected / rejected : null,
  }
}
