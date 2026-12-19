import { useState, type Dispatch, type SetStateAction } from 'react'
import type { Prediction, Scale } from '../services/microrestore'
import { pngSrc } from '../services/api'
import { RESET_VIEW, zoomAt, type MapView, type Point } from '../services/view'
import ZoomViewport, { type Tone } from './ZoomViewport'
import { MASK_LABELS, MODALITY_LABELS, formatMetric, type RealMaskType } from '../services/labels'
import { tr } from '../services/i18n'
import { focusRing } from './ui'

function fmt(v: number): string {
  return Math.abs(v) >= 100 || (v !== 0 && Math.abs(v) < 0.001) ? v.toExponential(2) : v.toFixed(4)
}

interface Sync {
  view: MapView
  hover: Point | null
  onView: Dispatch<SetStateAction<MapView>>
  onHover: (p: Point | null) => void
  width: string
}

interface PanelProps extends Sync {
  title: string
  caption: string
  src: string | null
  name: string
  tone: Tone
  scale?: Scale
  legend?: boolean
}

// Tres mapas por fila (dos si no hay mapa de error); en escritorio el lado se limita para que dos filas quepan en la pantalla.
const ITEM_3 = 'w-full sm:w-[calc((100%-2rem)/3)] lg:w-[min(calc((100%-2rem)/3),calc((100dvh-18.5rem)/2))]'
const ITEM_2 = 'w-full sm:w-[calc((100%-1rem)/2)] lg:w-[min(calc((100%-1rem)/2),calc((100dvh-18.5rem)/2))]'

const TITLE_TONE: Record<Tone, string> = {
  neutral: 'text-ink-50',
  cool: 'text-signal',
  hot: 'text-heat-400',
}

function MapPanel({ title, caption, src, scale, legend, name, tone, width, view, hover, onView, onHover }: PanelProps) {
  return (
    <figure className={`m-0 ${width}`}>
      <div className="relative">
        <ZoomViewport src={src} alt={title} tone={tone} view={view} hover={hover} onView={onView} onHover={onHover} />
        <span
          className={`pointer-events-none absolute bottom-2 left-2 rounded-md bg-ink-950/85 px-2 py-0.5 font-display text-xs font-semibold ${TITLE_TONE[tone]}`}
        >
          {title}
        </span>
        {src && (
          <a
            className={`absolute top-2 right-2 rounded-md bg-ink-950/85 px-1.5 py-0.5 font-mono text-[0.65rem] text-ink-200 hover:text-signal ${focusRing}`}
            href={src}
            download={`${name}.png`}
            aria-label={tr(`Descargar ${title} en PNG`, `Download ${title} as PNG`)}
            title={tr('Descargar PNG', 'Download PNG')}
          >
            PNG ↓
          </a>
        )}
      </div>
      <figcaption className="mt-1.5 h-4">
        {legend && scale ? (
          <span className="grid grid-cols-[auto_1fr_auto] items-center gap-x-2 font-mono text-[0.65rem] text-ink-300">
            <span>{fmt(scale.min)}</span>
            <i aria-hidden="true" className="h-1.5 rounded-full bg-linear-to-r from-heat-900 via-heat-500 to-heat-300" />
            <span>{fmt(scale.max)}</span>
          </span>
        ) : (
          <span className="block truncate text-[0.7rem] text-ink-400">{caption}</span>
        )}
      </figcaption>
    </figure>
  )
}

const STRATEGY: Record<string, string> = {
  get local() { return tr('Interpolación local', 'Local interpolation') },
  get fourier() { return tr('Relleno Fourier', 'Fourier fill') },
  get blend() { return tr('Local + Fourier', 'Local + Fourier') },
  get shift() { return tr('Traslaciones de la red', 'Lattice translations') },
  get cutoff() { return tr('Extrapolación del barrido', 'Scan extrapolation') },
  get flat() { return tr('Imagen plana', 'Flat image') },
}

function Chip({ label, value, tone = 'text-ink-50' }: { label: string; value: string; tone?: string }) {
  return (
    <div className="flex items-baseline gap-1.5 rounded-md border border-white/10 bg-ink-950/60 px-2.5 py-1">
      <dt className="text-[0.68rem] text-ink-400">{label}</dt>
      <dd className={`m-0 font-mono text-xs whitespace-nowrap ${tone}`}>{value}</dd>
    </div>
  )
}

// Resumen del caso en una sola franja, encima de los mapas.
function Summary({ result }: { result: Prediction }) {
  const m = result.metrics
  const kind = result.strategy?.kind === 'cutoff' && result.strategy.model === 'shift' ? 'shift' : result.strategy?.kind ?? ''
  const strategy = (kind === 'shift' && result.strategy?.kind === 'cutoff' ? `${STRATEGY.cutoff} · ` : '') +
    (STRATEGY[kind] ?? (result.method === 'local' ? tr('Interpolación local', 'Local interpolation') : result.method))
  return (
    <dl className="m-0 flex flex-wrap items-center gap-1.5" aria-label={tr('Resumen del resultado', 'Result summary')}>
      <Chip label={tr('Modalidad', 'Modality')} value={MODALITY_LABELS[result.modality ?? ''] ?? tr('Sin especificar', 'Unspecified')} />
      <Chip
        label={tr('Máscara', 'Mask')}
        value={`${result.mask_type === 'custom' ? tr('Propia', 'Custom') : MASK_LABELS[result.mask_type as RealMaskType]}${result.mask_kind ? ` (${result.mask_kind})` : ''}`}
      />
      <Chip label={tr('Faltante', 'Missing')} value={`${(result.missing_fraction * 100).toFixed(1)} %`} />
      <Chip label={tr('Estrategia', 'Strategy')} value={strategy} tone="text-violet" />
      {result.has_ground_truth && <Chip label={tr('Error norm.', 'Norm. error')} value={formatMetric('rmse_normalized', m.rmse_normalized)} tone="text-signal" />}
      {result.has_ground_truth && <Chip label={tr('Cobertura 2σ', '2σ coverage')} value={formatMetric('coverage_2sigma', m.coverage_2sigma)} tone="text-signal" />}
      <Chip
        label="σ"
        value={result.calibrated ? tr('calibrada', 'calibrated') : tr('sin calibrar', 'uncalibrated')}
        tone={result.calibrated ? 'text-signal' : 'text-heat-400'}
      />
      {result.synthetic && <Chip label={tr('Muestra', 'Sample')} value={tr('sintética', 'synthetic')} tone="text-ink-300" />}
    </dl>
  )
}

const tool = `grid h-7 min-w-7 cursor-pointer place-items-center rounded-md border border-ink-600 bg-ink-800 px-2 text-sm text-ink-100 transition-colors hover:enabled:border-signal hover:enabled:text-signal disabled:cursor-not-allowed disabled:opacity-40 ${focusRing}`

export default function ResultGrid({ result }: { result: Prediction }) {
  const s = result.scales
  const base = `${result.sample_id ?? 'imagen'}-${result.mask_kind ?? result.mask_type}`
  const showError = result.has_ground_truth && Boolean(result.abs_error_image)
  const [view, setView] = useState<MapView>(RESET_VIEW)
  const [hover, setHover] = useState<Point | null>(null)
  const sync: Sync = { view, hover, onView: setView, onHover: setHover, width: showError ? ITEM_3 : ITEM_2 }
  const px = hover ? { x: Math.min(255, Math.floor(hover.x * 256)), y: Math.min(255, Math.floor(hover.y * 256)) } : null

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Summary result={result} />
        <div className="flex items-center gap-1.5" title={tr('Ctrl + rueda: zoom · arrastrar: mover · doble clic: restablecer. Los mapas se mueven juntos.', 'Ctrl + wheel: zoom · drag: pan · double-click: reset. The maps move together.')}>
          <button type="button" className={tool} onClick={() => setView((v) => zoomAt(v, v.k / 1.5, 0.5, 0.5))} aria-label={tr('Alejar', 'Zoom out')}>
            −
          </button>
          <span className="w-12 text-center font-mono text-xs text-signal tabular-nums">×{view.k.toFixed(1)}</span>
          <button type="button" className={tool} onClick={() => setView((v) => zoomAt(v, v.k * 1.5, 0.5, 0.5))} aria-label={tr('Acercar', 'Zoom in')}>
            +
          </button>
          <button type="button" className={`${tool} text-xs`} onClick={() => setView(RESET_VIEW)} disabled={view.k === 1}>
            {tr('Restablecer', 'Reset')}
          </button>
          <span className="w-24 text-right font-mono text-[0.7rem] text-ink-300 tabular-nums" aria-live="off">
            {px ? `x ${px.x} · y ${px.y}` : 'x – · y –'}
          </span>
        </div>
      </div>

      <div className="flex flex-wrap justify-center gap-x-4 gap-y-3">
        <MapPanel {...sync} tone="neutral" title={tr('Entrada con huecos', 'Input with gaps')} caption={tr('Lo medido; los huecos en negro.', 'What was measured; gaps in black.')} src={pngSrc(result.masked_image)} name={`${base}-entrada`} />
        <MapPanel {...sync} tone="cool" title={tr('Reconstrucción (media)', 'Reconstruction (mean)')} caption={tr('Valor más probable en cada píxel.', 'Most likely value at each pixel.')} src={pngSrc(result.mean_image)} name={`${base}-media`} />
        <MapPanel
          {...sync}
          tone="hot"
          title={tr('Incertidumbre (σ)', 'Uncertainty (σ)')}
          caption={tr('Claro = más incierto.', 'Bright = more uncertain.')}
          src={pngSrc(result.std_image)}
          scale={s.std_image}
          legend
          name={`${base}-sigma`}
        />
        {showError && (
          <MapPanel
            {...sync}
            tone="hot"
            title={tr('Error absoluto', 'Absolute error')}
            caption={tr('Diferencia con el original, solo en los huecos.', 'Difference from the original, gaps only.')}
            src={pngSrc(result.abs_error_image)}
            scale={s.abs_error_image}
            legend
            name={`${base}-error`}
          />
        )}
        <MapPanel {...sync} tone="neutral" title={tr('Máscara', 'Mask')} caption={tr('Blanco = dato faltante.', 'White = missing data.')} src={pngSrc(result.mask_image)} name={`${base}-mascara`} />
      </div>
    </div>
  )
}
