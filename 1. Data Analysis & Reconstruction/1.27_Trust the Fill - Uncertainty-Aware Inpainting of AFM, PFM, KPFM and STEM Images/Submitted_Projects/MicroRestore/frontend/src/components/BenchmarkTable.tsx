import type { BenchmarkGroup, MetricKey } from '../services/microrestore'
import { MODALITY_LABELS, MASK_LABELS, METRIC_INFO, formatMetric } from '../services/labels'
import { badness, cellColor, groupBenchmark } from '../services/benchmark'
import { focusRing, muted, small } from './ui'
import { tr } from '../services/i18n'

interface Props {
  groups: BenchmarkGroup[]
  metric: MetricKey
  selected: BenchmarkGroup | null
  onSelect: (g: BenchmarkGroup) => void
}

const th = 'border border-ink-700 bg-ink-800 px-2 py-2 font-display font-semibold text-ink-100'

export default function BenchmarkTable({ groups, metric, selected, onSelect }: Props) {
  const { modalities, maskTypes, get } = groupBenchmark(groups)

  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-[0.85rem] tabular-nums">
        <caption className={`pb-2 text-left ${muted} ${small}`}>
          {METRIC_INFO[metric].hint} {tr('Pulsa una celda para ver su curva de calibración.', 'Click a cell to see its calibration curve.')}
        </caption>
        <thead>
          <tr>
            <th scope="col" className={th}>
              {tr('Modalidad', 'Modality')}
            </th>
            {maskTypes.map((t) => (
              <th key={t} scope="col" className={th}>
                {MASK_LABELS[t] ?? t}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {modalities.map((m) => {
            const row = maskTypes.map((t) => get(m, t)?.metrics[metric])
            return (
              <tr key={m}>
                <th scope="row" className={`${th} text-left whitespace-nowrap`}>
                  {MODALITY_LABELS[m] ?? m}
                </th>
                {maskTypes.map((t, i) => {
                  const g = get(m, t)
                  const isSel = selected?.modality === m && selected?.mask_type === t
                  return (
                    <td
                      key={t}
                      className="border border-ink-700 p-0 text-center"
                      style={{ background: cellColor(badness(metric, row[i], row)) }}
                    >
                      {g ? (
                        <button
                          type="button"
                          aria-pressed={isSel}
                          onClick={() => onSelect(g)}
                          title={tr(`${g.count} imágenes`, `${g.count} images`)}
                          className={`min-h-10 w-full cursor-pointer font-mono text-ink-50 ${focusRing} ${
                            isSel ? 'font-bold outline-2 -outline-offset-2 outline-signal' : 'hover:bg-white/5'
                          }`}
                        >
                          {formatMetric(metric, row[i])}
                        </button>
                      ) : (
                        '—'
                      )}
                    </td>
                  )
                })}
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}
