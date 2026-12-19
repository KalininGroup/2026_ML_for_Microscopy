import { useEffect, useState } from 'react'
import { api, API_URL } from '../services/api'
import type { Benchmark as BenchmarkData, BenchmarkGroup, MetricKey } from '../services/microrestore'
import type { LoadState } from '../services/types'
import { locale, tr, useLang } from '../services/i18n'
import { MODALITY_LABELS, MASK_LABELS, METRIC_INFO, METRIC_KEYS, formatMetric } from '../services/labels'
import Dashboard from './Dashboard'
import OfficialResults from './OfficialResults'
import MaskedValidation from './MaskedValidation'
import BenchmarkTable from './BenchmarkTable'
import CalibrationChart from './CalibrationChart'
import { btn, control, focusRing, h2, muted, panel, small } from './ui'

type Tab = 'dashboard' | 'official' | 'masked' | 'matrix' | 'calibration'

export default function Benchmark() {
  useLang()
  const [data, setData] = useState<BenchmarkData | null>(null)
  const [state, setState] = useState<LoadState>('loading')
  const [outdated, setOutdated] = useState(false)
  const [metric, setMetric] = useState<MetricKey>('coverage_2sigma')
  const [selected, setSelected] = useState<BenchmarkGroup | null>(null)
  const [tab, setTab] = useState<Tab>('dashboard')

  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    api
      .benchmark(controller.signal)
      .then((d) => {
        if (controller.signal.aborted) return
        if (d.validation !== 'observed_holdout' || d.synthetic !== false || d.case_count !== 122 ||
            d.sample_count !== 122 || !Number.isFinite(d.held_pixels) || !d.groups?.length || !d.metrics || !d.calibration_curve?.length) {
          setOutdated(true)
          setState('error')
          return
        }
        setData(d)
        setState('ready')
      })
      .catch(() => {
        if (!controller.signal.aborted) setState('error')
      })
    return () => controller.abort()
  }, [attempt])

  function retry() {
    setOutdated(false)
    setState('loading')
    setAttempt((n) => n + 1)
  }

  if (state === 'loading') return <section className={`${panel} ${muted}`}>{tr('Cargando benchmark…', 'Loading benchmark…')}</section>
  if (state === 'error' || !data)
    return (
      <section className={`${panel} border-heat-600`} role="alert">
        <h2 className={`${h2} text-heat-600`}>{tr('No se pudo cargar el benchmark', 'Could not load the benchmark')}</h2>
        <p className="mb-3 break-words">
          {outdated
            ? tr('Actualiza el backend para consultar la validación local de las 122 imágenes del reto.', 'Update the backend to see the local validation of the 122 challenge images.')
            : import.meta.env.DEV
              ? tr(`No hubo respuesta de ${API_URL}. ¿Está corriendo el backend?`, `No response from ${API_URL}. Is the backend running?`)
              : tr('No hubo respuesta del servicio. Inténtalo de nuevo en unos segundos.', 'The service did not respond. Try again in a few seconds.')}
        </p>
        <button type="button" className={btn} onClick={retry}>
          {tr('Reintentar', 'Retry')}
        </button>
      </section>
    )

  // La intensidad de las cinco modalidades puede expresarse en unidades distintas.
  const metrics = METRIC_KEYS.filter((key) => key !== 'rmse' && data.metrics[key] != null)
  const curve = selected ? selected.calibration_curve : data.calibration_curve
  const curveTitle = selected
    ? `${MODALITY_LABELS[selected.modality] ?? selected.modality} · ${MASK_LABELS[selected.mask_type] ?? selected.mask_type}`
    : tr('Todas las modalidades y máscaras originales', 'All modalities and original masks')

  const tabs: Array<{ id: Tab; label: string; hint: string }> = [
    { id: 'dashboard', label: 'Dashboard', hint: tr('Resumen visual de todos los resultados en una pantalla', 'Visual summary of all results on one screen') },
    ...(data.official ? [{ id: 'official' as Tab, label: tr('Resultados oficiales', 'Official results'), hint: tr('122 imágenes reales del reto', '122 real challenge images') }] : []),
    ...(data.masked_validation ? [{ id: 'masked' as Tab, label: tr('Validación por máscara', 'Validation by mask'), hint: tr('Seis tipos de pérdida con incertidumbre fuera de muestra', 'Six loss types with out-of-sample uncertainty') }] : []),
    { id: 'matrix', label: tr('Validación local', 'Local validation'), hint: tr(`${data.sample_count} muestras con el 10 % de las mediciones reservado`, `${data.sample_count} samples with 10 % of the measurements held out`) },
    { id: 'calibration', label: tr('Calibración', 'Calibration'), hint: tr('Cobertura observada frente a esperada', 'Observed vs. expected coverage') },
  ]
  const current = tabs.some((t) => t.id === tab) ? tab : tabs[0].id

  return (
    <section className="flex flex-col rounded-xl border border-white/10 bg-ink-900/80 lg:h-[calc(100dvh-5.75rem)]" aria-label="Benchmark">
      <div role="tablist" aria-label={tr('Secciones del benchmark', 'Benchmark sections')} className="flex flex-wrap gap-1 border-b border-white/10 px-3 pt-3">
        {tabs.map((t) => {
          const on = t.id === current
          return (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={on}
              title={t.hint}
              onClick={() => setTab(t.id)}
              className={`-mb-px cursor-pointer rounded-t-md border-b-2 px-3.5 py-2 font-display text-sm font-semibold tracking-wide transition-colors ${focusRing} ${
                on ? 'border-signal text-signal' : 'border-transparent text-ink-300 hover:text-ink-100'
              }`}
            >
              {t.label}
            </button>
          )
        })}
      </div>

      <div role="tabpanel" className="min-h-0 flex-1 p-4 lg:overflow-y-auto">
        {current === 'dashboard' && <Dashboard data={data} />}

        {current === 'official' && data.official && <OfficialResults official={data.official} />}

        {current === 'masked' && data.masked_validation && <MaskedValidation data={data.masked_validation} />}

        {current === 'matrix' && (
          <div className="flex flex-col gap-4">
            <p className={`${muted} ${small}`}>
              {tr('Ocultamos el 10 % de los píxeles medidos de cada muestra y comprobamos la reconstrucción solo en esos puntos', 'We hide 10 % of the measured pixels of each sample and check the reconstruction only at those points')} (
              {data.held_pixels.toLocaleString(locale())} {tr('píxeles, interpolación local). La puntuación oficial la calcula el servidor del reto con la referencia completa.', 'pixels, local interpolation). The official score is computed by the challenge server with the full reference.')}
            </p>
            <dl className="m-0 grid grid-cols-2 gap-2 md:grid-cols-3 xl:grid-cols-6">
              {metrics.map((key) => {
                const value = data.metrics[key]
                return (
                  <div key={key} className="rounded-lg border border-white/10 bg-ink-950/50 px-3 py-2" title={METRIC_INFO[key].hint}>
                    <dt className="truncate text-[0.68rem] text-ink-300">{METRIC_INFO[key].label}</dt>
                    <dd className={`m-0 font-mono tabular-nums ${value == null ? 'text-sm text-ink-400' : 'text-lg font-medium text-signal'}`}>
                      {formatMetric(key, value)}
                    </dd>
                  </div>
                )
              })}
            </dl>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className={`${muted} ${small}`}>
                {tr('Modalidad × máscara original · clic en una celda para ver su curva de calibración', 'Modality × original mask · click a cell to see its calibration curve')}
              </p>
              <label className={small}>
                {tr('Métrica', 'Metric')}{' '}
                <select className={control} value={metric} onChange={(e) => setMetric(e.target.value as MetricKey)}>
                  {metrics.map((k) => (
                    <option key={k} value={k}>
                      {METRIC_INFO[k].label}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <BenchmarkTable
              groups={data.groups}
              metric={metric}
              selected={selected}
              onSelect={(g) => {
                setSelected(g)
                setTab('calibration')
              }}
            />
            <p className={`${muted} text-[0.72rem]`}>
              {tr('Verde azulado = mejor, naranja = peor. La cobertura se compara con el 68 % y el 95 %. El error normalizado se expresa como porcentaje del rango visible. La NLL se compara dentro de cada fila. SSIM requiere la referencia completa y queda fuera de esta validación.', 'Teal = better, orange = worse. Coverage is compared with 68 % and 95 %. Normalized error is expressed as a percentage of the visible range. NLL is compared within each row. SSIM needs the full reference and is left out of this validation.')}
            </p>
          </div>
        )}

        {current === 'calibration' && (
          <div className="mx-auto flex max-w-3xl flex-col gap-3">
            <div className="flex items-center justify-between gap-2">
              <h2 className="font-display text-base font-semibold text-ink-100">{tr('Cobertura observada frente a esperada', 'Observed vs. expected coverage')}</h2>
              {selected && (
                <button type="button" className={btn} onClick={() => setSelected(null)}>
                  {tr('Ver global', 'Show global')}
                </button>
              )}
            </div>
            <CalibrationChart curve={curve} title={curveTitle} />
          </div>
        )}
      </div>
    </section>
  )
}
