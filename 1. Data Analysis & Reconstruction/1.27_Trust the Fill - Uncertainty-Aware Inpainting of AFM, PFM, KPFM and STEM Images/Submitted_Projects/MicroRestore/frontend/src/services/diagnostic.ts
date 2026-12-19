import { toUnits, type Matrix } from './trust'

// Para una distribución gaussiana, el error absoluto medio es σ·√(2/π) ≈ 0.798σ.
// Si σ está bien calibrada, los puntos (σ medio, error medio) caen sobre esa recta.
export const GAUSSIAN_SLOPE = Math.sqrt(2 / Math.PI)

export interface ErrorBin {
  sigma: number
  error: number
  count: number
}

export interface ErrorVsSigma {
  bins: ErrorBin[]
  ratio: number | null
}

// Agrupa los píxeles faltantes por cuantiles de σ y calcula el error medio de cada grupo.
export function errorVsSigma(matrix: Matrix, bins = 10): ErrorVsSigma | null {
  const { std_image: std, abs_error_image: err, mask_image: mask, scales } = matrix
  if (!err) return null
  const pts: Array<[number, number]> = []
  for (let y = 0; y < mask.length; y++) {
    for (let x = 0; x < mask[y].length; x++) {
      if (mask[y][x] > 0.5) {
        pts.push([toUnits(std[y][x], scales.std_image), toUnits(err[y][x], scales.abs_error_image)])
      }
    }
  }
  if (!pts.length) return null
  pts.sort((a, b) => a[0] - b[0])
  const n = Math.min(bins, pts.length)
  const out: ErrorBin[] = []
  let totalSigma = 0
  let totalErr = 0
  for (let b = 0; b < n; b++) {
    const from = Math.floor((pts.length * b) / n)
    const to = Math.floor((pts.length * (b + 1)) / n)
    let sSum = 0
    let eSum = 0
    for (let i = from; i < to; i++) {
      sSum += pts[i][0]
      eSum += pts[i][1]
    }
    const count = to - from
    totalSigma += sSum
    totalErr += eSum
    out.push({ sigma: sSum / count, error: eSum / count, count })
  }
  const expected = GAUSSIAN_SLOPE * (totalSigma / pts.length)
  return {
    bins: out,
    // > 1: el error real supera lo que σ anuncia (σ subestimada). < 1: σ sobrestimada.
    ratio: expected > 0 ? totalErr / pts.length / expected : null,
  }
}
