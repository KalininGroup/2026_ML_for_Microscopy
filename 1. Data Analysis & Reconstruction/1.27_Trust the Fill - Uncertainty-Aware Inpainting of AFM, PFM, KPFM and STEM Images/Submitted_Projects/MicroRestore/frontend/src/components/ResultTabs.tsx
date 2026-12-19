import { useMemo, useState, type KeyboardEvent } from 'react'
import type { Prediction } from '../services/microrestore'
import { matrixFrom } from '../services/trust'
import { buildWarnings } from '../services/warnings'
import ResultGrid from './ResultGrid'
import TrustPanel from './TrustPanel'
import MetricsPanel from './MetricsPanel'
import TrustFilter from './TrustFilter'
import ErrorDiagnostic from './ErrorDiagnostic'
import { tr } from '../services/i18n'
import { focusRing } from './ui'

type Tab = 'maps' | 'trust' | 'metrics' | 'filter' | 'diagnostic'

const TABS: Array<{ id: Tab; label: string; hint: string }> = [
  { id: 'maps', get label() { return tr('Mapas', 'Maps') }, get hint() { return tr('Entrada, media, σ, error y máscara', 'Input, mean, σ, error and mask') } },
  { id: 'trust', get label() { return tr('Confianza', 'Confidence') }, get hint() { return tr('Avisos sobre cuánto fiarse', 'Warnings about how far to trust it') } },
  { id: 'metrics', get label() { return tr('Métricas', 'Metrics') }, get hint() { return tr('Error y calibración en los huecos', 'Error and calibration in the gaps') } },
  { id: 'filter', get label() { return tr('Filtro σ', 'σ filter') }, get hint() { return tr('Descartar los huecos menos fiables', 'Discard the least reliable gaps') } },
  { id: 'diagnostic', get label() { return tr('Diagnóstico', 'Diagnostics') }, get hint() { return tr('¿σ predice el error real?', 'Does σ predict the real error?') } },
]

interface Props {
  result: Prediction
  busy: boolean
  onDownload: () => void
}

// Respuesta de la reconstrucción repartida en pestañas, para no tener que hacer scroll.
export default function ResultTabs({ result, busy, onDownload }: Props) {
  const [chosen, setTab] = useState<Tab>('maps')
  const matrix = useMemo(() => matrixFrom(result), [result])
  // Sin referencia (muestras del reto) no hay error real con el que comparar σ.
  const tabs = matrix?.has_ground_truth && matrix.abs_error_image ? TABS : TABS.filter((t) => t.id !== 'diagnostic')
  const tab = tabs.some((t) => t.id === chosen) ? chosen : 'maps'
  const alerts = buildWarnings(result).filter((w) => w.level !== 'info').length

  function key(e: KeyboardEvent<HTMLDivElement>) {
    const i = tabs.findIndex((t) => t.id === tab)
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault()
      const next = tabs[(i + (e.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length]
      setTab(next.id)
      document.getElementById(`tab-${next.id}`)?.focus()
    }
  }

  return (
    <section className="flex flex-col rounded-xl border border-white/10 bg-ink-900/80 lg:h-full" aria-label={tr('Resultado', 'Result')}>
      <div className="flex flex-wrap items-center gap-2 border-b border-white/10 px-3 pt-3">
        <div role="tablist" aria-label={tr('Secciones del resultado', 'Result sections')} className="flex flex-wrap gap-1" onKeyDown={key}>
          {tabs.map((t) => {
            const on = t.id === tab
            return (
              <button
                key={t.id}
                id={`tab-${t.id}`}
                type="button"
                role="tab"
                aria-selected={on}
                aria-controls={`panel-${t.id}`}
                tabIndex={on ? 0 : -1}
                title={t.hint}
                onClick={() => setTab(t.id)}
                className={`relative -mb-px flex cursor-pointer items-center gap-2 rounded-t-md border-b-2 px-3.5 py-2 font-display text-sm font-semibold tracking-wide transition-colors ${focusRing} ${
                  on ? 'border-signal text-signal' : 'border-transparent text-ink-300 hover:text-ink-100'
                }`}
              >
                {t.label}
                {t.id === 'trust' && alerts > 0 && (
                  <span className="grid min-w-4.5 place-items-center rounded-full bg-heat-500 px-1 font-mono text-[0.65rem] leading-4.5 text-ink-950">
                    {alerts}
                  </span>
                )}
              </button>
            )
          })}
        </div>
        <div className="ml-auto flex items-center gap-2 pb-2">
          {busy && <span className="font-mono text-xs text-signal">{tr('Reconstruyendo…', 'Reconstructing…')}</span>}
          <button
            type="button"
            onClick={onDownload}
            className={`cursor-pointer rounded-md border border-ink-600 px-3 py-1.5 text-xs text-ink-200 transition-colors hover:border-signal hover:text-signal ${focusRing}`}
          >
            {tr('Descargar JSON', 'Download JSON')}
          </button>
        </div>
      </div>

      <div
        id={`panel-${tab}`}
        role="tabpanel"
        aria-labelledby={`tab-${tab}`}
        className={`min-h-0 flex-1 p-4 lg:overflow-y-auto ${busy ? 'pointer-events-none opacity-50' : ''}`}
      >
        {tab === 'maps' && <ResultGrid result={result} />}
        {tab === 'trust' && <TrustPanel result={result} />}
        {tab === 'metrics' && <MetricsPanel metrics={result.metrics} hasGroundTruth={result.has_ground_truth} />}
        {tab === 'filter' &&
          (matrix ? <TrustFilter matrix={matrix} /> : <p className="text-sm text-ink-300">{tr('Esta respuesta no trae las matrices necesarias.', 'This response does not include the required matrices.')}</p>)}
        {tab === 'diagnostic' &&
          (matrix ? (
            <ErrorDiagnostic matrix={matrix} metrics={result.metrics} />
          ) : (
            <p className="text-sm text-ink-300">{tr('Esta respuesta no trae las matrices necesarias.', 'This response does not include the required matrices.')}</p>
          ))}
      </div>
    </section>
  )
}
