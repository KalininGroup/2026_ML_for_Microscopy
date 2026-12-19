import { useEffect, useState } from 'react'
import { tr, locale } from '../services/i18n'
import { api, pngSrc } from '../services/api'
import type { CaseItem, CasesResponse, Catalog, Modality, Sample } from '../services/microrestore'
import { MODALITY_LABELS, MASK_LABELS, MASK_TYPES, formatMetric, type RealMaskType } from '../services/labels'
import { btn, control, focusRing, h2, muted, panel, small } from './ui'

type Order = 'worst' | 'best'

interface Props {
  catalog: Catalog | null
  onOpen: (sample: Sample) => void
}

function Thumb({ src, label, tone }: { src: string | null; label: string; tone: 'neutral' | 'cool' | 'hot' }) {
  const frame = { neutral: 'border-ink-600', cool: 'border-signal/50', hot: 'border-heat-500/50' }[tone]
  return (
    <figure className="m-0">
      <div className={`aspect-square overflow-hidden rounded-md border bg-ink-950 ${frame}`}>
        {src && <img src={src} alt={label} width="128" height="128" className="block size-full [image-rendering:pixelated]" />}
      </div>
      <figcaption className={`mt-1 text-center ${muted} text-xs`}>{label}</figcaption>
    </figure>
  )
}

function CaseCard({ item, order, catalog, onOpen }: Props & { item: CaseItem; order: Order }) {
  const original = catalog && item.modality
    ? catalog.samples[item.modality]?.find((s) => s.id === item.sample_id && s.mask_type === item.mask_type)
    : undefined
  const mask = item.mask_type
  const bad = order === 'worst'
  return (
    <article className={`rounded-xl border bg-ink-900/80 p-4 ${bad ? 'border-heat-600/40' : 'border-signal/40'}`}>
      <header className="mb-3 flex flex-wrap items-center gap-x-3 gap-y-1">
        <span
          className={`rounded-full px-2.5 py-0.5 font-mono text-xs font-medium ${bad ? 'bg-heat-600/15 text-heat-600' : 'bg-signal/15 text-signal'}`}
        >
          {bad ? tr('Mayor error', 'Highest error') : tr('Menor error', 'Lowest error')} #{item.rank}
        </span>
        <h3 className="font-display text-base font-semibold text-ink-50">{MODALITY_LABELS[item.modality ?? ''] ?? item.modality}</h3>
        <span className={`min-w-0 wrap-anywhere ${muted} ${small}`}>
          {MASK_LABELS[mask]} · {item.sample_id} · {item.held_pixels.toLocaleString(locale())} {tr('píxeles evaluados', 'pixels evaluated')}
        </span>
      </header>

      <div className="grid grid-cols-4 gap-2">
        <Thumb tone="neutral" label={tr('Entrada', 'Input')} src={pngSrc(item.masked_image)} />
        <Thumb tone="cool" label={tr('Media', 'Mean')} src={pngSrc(item.mean_image)} />
        <Thumb tone="hot" label="σ" src={pngSrc(item.std_image)} />
        <Thumb tone="hot" label={tr('Error', 'Error')} src={pngSrc(item.abs_error_image)} />
      </div>

      <dl className="mt-3 grid grid-cols-3 gap-2 text-sm">
        {(['rmse_normalized', 'coverage_1sigma', 'coverage_2sigma'] as const).map((key) => (
          <div key={key} className="rounded-md border border-ink-700 bg-ink-950/60 px-2.5 py-1.5">
            <dt className="text-xs text-ink-300">{{ rmse_normalized: tr('Error norm.', 'Norm. error'), coverage_1sigma: tr('Cobertura 1σ', '1σ coverage'), coverage_2sigma: tr('Cobertura 2σ', '2σ coverage') }[key]}</dt>
            <dd className="m-0 font-mono text-ink-100 tabular-nums">{formatMetric(key, item.metrics[key])}</dd>
          </div>
        ))}
      </dl>

      <button
        type="button"
        className={`${btn} mt-3 w-full`}
        disabled={!original}
        onClick={() => { if (original) onOpen(original) }}
      >
        {original ? tr('Abrir en el visor', 'Open in viewer') : tr('Catálogo no disponible', 'Catalog unavailable')}
      </button>
    </article>
  )
}

export default function Gallery({ catalog, onOpen }: Props) {
  const [order, setOrder] = useState<Order>('worst')
  const [modality, setModality] = useState<Modality | ''>('')
  const [maskType, setMaskType] = useState<RealMaskType | ''>('')
  const key = `${order}|${modality}|${maskType}`
  const [loaded, setLoaded] = useState<{ key: string; data?: CasesResponse; error?: string } | null>(null)

  useEffect(() => {
    const ctrl = new AbortController()
    api
      .cases(
        { order, limit: 3, ...(modality ? { modality } : {}), ...(maskType ? { mask_type: maskType } : {}) },
        ctrl.signal,
      )
      .then((data) => {
        if (ctrl.signal.aborted) return
        if (data.validation !== 'observed_holdout' || !data.cases?.length ||
            data.cases.some((item) => item.validation !== 'observed_holdout' || item.synthetic !== false ||
              !item.abs_error_image || !Number.isFinite(item.held_pixels))) {
          throw new Error(tr('Actualiza el backend para consultar los casos de validación de las 122 muestras.', 'Update the backend to query the validation cases of the 122 samples.'))
        }
        setLoaded({ key, data })
      })
      .catch((e: unknown) => {
        if (ctrl.signal.aborted) return
        setLoaded({ key, error: e instanceof Error ? e.message : tr('No se pudo cargar la galería.', 'Could not load the gallery.') })
      })
    return () => ctrl.abort()
  }, [key, order, modality, maskType])

  const current = loaded?.key === key ? loaded : null

  return (
    <section aria-labelledby="gallery-title">
      <div className={panel}>
        <h2 id="gallery-title" className={h2}>
          {tr('Galería de resultados', 'Results gallery')}
        </h2>
        <p className={`mb-4 max-w-[70ch] ${muted} ${small}`}>
                    {tr(
            'Los casos se ordenan por el error normalizado en el 10 % de las mediciones que reservamos para validación. El mapa de error solo muestra esos puntos. Al abrir la muestra en el visor se recuperan todas las mediciones disponibles y se reconstruyen únicamente los huecos originales. La puntuación oficial se calcula por separado.',
            'Cases are ranked by normalized error on the 10 % of measurements we held back for validation. The error map only shows those points. Opening a sample in the viewer restores all available measurements and reconstructs only the original gaps. The official score is computed separately.',
          )}
        </p>
        <div className="flex flex-wrap items-end gap-4">
          <div role="group" aria-label={tr('Orden', 'Order')} className="flex gap-1 rounded-lg border border-ink-700 bg-ink-950/60 p-1">
            {(['worst', 'best'] as const).map((o) => (
              <button
                key={o}
                type="button"
                aria-pressed={order === o}
                onClick={() => setOrder(o)}
                className={`cursor-pointer rounded-md px-3.5 py-1.5 text-sm font-medium ${focusRing} ${
                  order === o ? 'bg-signal/15 text-signal ring-1 ring-signal/50 ring-inset' : 'text-ink-300 hover:text-ink-100'
                }`}
              >
                {o === 'worst' ? tr('Mayor error', 'Highest error') : tr('Mejores resultados', 'Best results')}
              </button>
            ))}
          </div>
          <label className={small}>
            <span className="mb-1 block text-ink-200">{tr('Modalidad', 'Modality')}</span>
            <select className={control} value={modality} onChange={(e) => setModality(e.target.value as Modality | '')}>
              <option value="">{tr('Todas', 'All')}</option>
              {Object.entries(MODALITY_LABELS).map(([id, label]) => (
                <option key={id} value={id}>
                  {label}
                </option>
              ))}
            </select>
          </label>
          <label className={small}>
            <span className="mb-1 block text-ink-200">{tr('Dato faltante', 'Missing data')}</span>
            <select className={control} value={maskType} onChange={(e) => setMaskType(e.target.value as RealMaskType | '')}>
              <option value="">{tr('Todos', 'All')}</option>
              {MASK_TYPES.map((t) => (
                <option key={t} value={t}>
                  {MASK_LABELS[t]}
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>

      {!current && <p className={`${panel} ${muted}`}>{tr('Cargando casos…', 'Loading cases…')}</p>}
      {current?.error && (
        <p className={`${panel} border-heat-600 text-heat-600`} role="alert">
          {current.error}
        </p>
      )}
      {current?.data && (
        <>
          <p className={`mb-3 ${muted} ${small}`}>
            {tr(`Mostrando ${current.data.cases.length} de ${current.data.total} casos.`, `Showing ${current.data.cases.length} of ${current.data.total} cases.`)}
          </p>
          <div className="grid gap-4 lg:grid-cols-2 xl:grid-cols-3">
            {current.data.cases.map((c) => (
              <CaseCard key={`${c.sample_id}-${c.mask_type}`} item={c} order={order} catalog={catalog} onOpen={onOpen} />
            ))}
          </div>
        </>
      )}
    </section>
  )
}
