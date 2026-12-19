import { SIZE } from './masks.js';

/**
 * El error se mide solo dentro de la máscara. Para PSNR, el rango corresponde
 * a la referencia completa. Sin referencia solo se puede resumir la dispersión.
 */
export function evaluate(reference, mean, sigma, mask) {
  const hasReference = reference != null;
  if ([mean, sigma, mask, ...(hasReference ? [reference] : [])].some(a => a?.length !== SIZE))
    throw new RangeError('Se esperan matrices de 256 × 256 píxeles.');
  let lo = Infinity, hi = -Infinity, n = 0, meanSigma = 0, mae = 0, covered = 0;
  let maxError = 0, maxSigma = 0;

  for (let i = 0; i < SIZE; i++) {
    if (hasReference) {
      if (!Number.isFinite(reference[i])) throw new RangeError('La referencia debe estar completa.');
      lo = Math.min(lo, reference[i]);
      hi = Math.max(hi, reference[i]);
    }
    if (mask[i] === 0) continue;
    if (mask[i] !== 1 || !Number.isFinite(mean[i]) || !Number.isFinite(sigma[i]) || sigma[i] < 0)
      throw new RangeError('Comprueba la máscara, la media y las desviaciones.');
    n++;
    meanSigma += (sigma[i] - meanSigma) / n;
    maxSigma = Math.max(maxSigma, sigma[i]);
    if (!hasReference) continue;
    const error = Math.abs(reference[i] - mean[i]);
    if (!Number.isFinite(error)) throw new RangeError('El error excede el rango numérico.');
    mae += (error - mae) / n;
    maxError = Math.max(maxError, error);
    if (error <= 2 * sigma[i]) covered++;
  }
  if (!n) throw new RangeError('Se requieren píxeles ocultos para evaluar.');
  if (!hasReference)
    return { mae: null, rmse: null, psnrDb: null, meanSigma, coverage2Sigma: null, correlation: null };

  // Dividir por el máximo antes de elevar al cuadrado protege escalas diminutas.
  let squared = 0, varE = 0, varS = 0, covariance = 0;
  for (let i = 0; i < SIZE; i++) {
    if (!mask[i]) continue;
    const error = Math.abs(reference[i] - mean[i]);
    const de = (error - mae) / (maxError || 1);
    const ds = (sigma[i] - meanSigma) / (maxSigma || 1);
    squared += (error / (maxError || 1)) ** 2;
    varE += de * de;
    varS += ds * ds;
    covariance += de * ds;
  }
  const rmse = maxError * Math.sqrt(squared / n);
  const range = hi - lo;
  const psnrDb = range > 0 && Number.isFinite(range) && rmse > 0
    ? 20 * (Math.log10(range) - Math.log10(rmse)) : null;
  const denominator = Math.sqrt(varE) * Math.sqrt(varS);
  const correlation = denominator ? Math.max(-1, Math.min(1, covariance / denominator)) : null;
  return { mae, rmse, psnrDb, meanSigma, coverage2Sigma: covered / n, correlation };
}
