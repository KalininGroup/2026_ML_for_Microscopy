import type { Metrics } from '../services/microrestore'
import { METRIC_INFO, METRIC_KEYS, formatMetric } from '../services/labels'
import { tr } from '../services/i18n'
import { muted, small } from './ui'

export default function MetricsPanel({ metrics, hasGroundTruth }: { metrics: Metrics; hasGroundTruth: boolean }) {
  return (
    <section aria-label={tr('Métricas', 'Metrics')}>
      {!hasGroundTruth && (
        <p className={`mb-3 ${muted} ${small}`}>{tr('No hay imagen original completa, así que el error real no se puede medir.', 'There is no full original image, so the real error cannot be measured.')}</p>
      )}
      <dl className="m-0 grid grid-cols-[repeat(auto-fill,minmax(190px,1fr))] gap-3">
        {METRIC_KEYS.map((key) => {
          const info = METRIC_INFO[key]
          const value = metrics[key]
          return (
            <div key={key} className="rounded-lg border border-ink-700 bg-ink-950/60 p-3" title={info.hint}>
              <dt className="text-[0.8rem] font-medium text-ink-300">{info.label}</dt>
              <dd
                className={`m-0 mt-1 mb-1.5 font-mono tabular-nums ${value == null ? 'text-[0.95rem] text-ink-400' : 'text-2xl font-medium text-signal'}`}
              >
                {formatMetric(key, value)}
              </dd>
              <p className={`${muted} ${small}`}>{info.hint}</p>
            </div>
          )
        })}
      </dl>
    </section>
  )
}
