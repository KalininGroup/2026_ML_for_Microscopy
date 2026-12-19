import { useMemo } from 'react'
import type { Metrics } from '../services/microrestore'
import { errorVsSigma } from '../services/diagnostic'
import { formatMetric } from '../services/labels'
import type { Matrix } from '../services/trust'
import type { Warning } from '../services/warnings'
import Alert from './Alert'
import ErrorSigmaChart from './ErrorSigmaChart'
import { muted, small, statBox, statGrid, statLabel, statValue } from './ui'
import { tr } from '../services/i18n'

function verdict(ratio: number | null): Warning | null {
  if (ratio === null) return null
  if (ratio > 1.25)
    return { level: 'danger', text: tr(`El error real es ${ratio.toFixed(1)} veces el que anuncia σ: la incertidumbre está subestimada, no te fíes de ella.`, `The real error is ${ratio.toFixed(1)} times what σ announces: uncertainty is underestimated, do not rely on it.`) }
  if (ratio < 0.8)
    return { level: 'info', text: tr(`El error real es solo el ${(ratio * 100).toFixed(0)} % del que anuncia σ: la incertidumbre es conservadora (sobrestimada).`, `The real error is only ${(ratio * 100).toFixed(0)} % of what σ announces: uncertainty is conservative (overestimated).`) }
  return { level: 'info', text: tr('El error real es coherente con el que anuncia σ.', 'The real error is consistent with what σ announces.') }
}

export default function ErrorDiagnostic({ matrix, metrics }: { matrix: Matrix; metrics: Metrics }) {
  const diag = useMemo(() => errorVsSigma(matrix), [matrix])
  const v = diag ? verdict(diag.ratio) : null

  return (
    <section aria-label={tr('Diagnóstico: error frente a incertidumbre', 'Diagnostic: error vs. uncertainty')}>
      {!diag ? (
        <p className={muted}>{tr('Sin imagen de referencia no se puede medir el error real, así que no hay diagnóstico.', 'Without a reference image the real error cannot be measured, so there is no diagnostic.')}</p>
      ) : (
        <div className="grid gap-6 md:grid-cols-[340px_1fr]">
          <ErrorSigmaChart bins={diag.bins} />
          <div className="flex flex-col gap-2.5">
            <p className={small}>
              {tr('Comprueba si σ señala dónde se equivoca la reconstrucción. Los puntos deben subir hacia la derecha y acercarse a la línea discontinua.', 'Checks whether σ points to where the reconstruction is wrong. The points should rise to the right and approach the dashed line.')}
            </p>
            <dl className={statGrid}>
              <div className={statBox}>
                <dt className={statLabel}>{tr('Corr. error–σ', 'Error–σ corr.')}</dt>
                <dd className={statValue}>{formatMetric('error_std_corr', metrics.error_std_corr)}</dd>
              </div>
              <div className={statBox}>
                <dt className={statLabel}>{tr('Error real / error esperado', 'Real error / expected error')}</dt>
                <dd className={statValue}>{diag.ratio === null ? '—' : diag.ratio.toFixed(2)}</dd>
              </div>
            </dl>
            {v && <Alert level={v.level}>{v.text}</Alert>}
          </div>
        </div>
      )}
    </section>
  )
}
