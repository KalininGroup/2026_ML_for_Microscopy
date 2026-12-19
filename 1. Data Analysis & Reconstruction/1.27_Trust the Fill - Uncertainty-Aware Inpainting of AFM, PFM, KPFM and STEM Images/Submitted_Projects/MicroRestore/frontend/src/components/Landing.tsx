import type { View } from '../services/types'
import { tr } from '../services/i18n'
import FieldCanvas from './FieldCanvas'
import { focusRing } from './ui'

export default function Landing({ onView }: { onView: (v: View) => void }) {
  // Resultados del servidor oficial del reto (122 imágenes, método structured). Ver WRITEUP.md.
  const STATS = [
    { value: '122', label: tr('imágenes reales evaluadas', 'real images evaluated'), tone: 'text-ink-50' },
    { value: tr('89 %', '89 %'), label: tr('de píxeles dentro de ±1,645σ (ideal 90 %)', 'of pixels within ±1.645σ (ideal 90 %)'), tone: 'text-signal' },
    { value: tr('0,055', '0.055'), label: tr('error normalizado medio (NRMSE)', 'mean normalized error (NRMSE)'), tone: 'text-ink-50' },
    { value: '6', label: tr('tipos de datos faltantes', 'types of missing data'), tone: 'text-heat-400' },
  ]
  const STEPS = [
    { n: '01', title: tr('Entrada con huecos', 'Input with gaps'), text: tr('Líneas saltadas, escaneos detenidos, suciedad en la punta.', 'Skipped lines, stopped scans, dirt on the tip.'), dot: 'bg-ink-400' },
    { n: '02', title: tr('Media reconstruida', 'Reconstructed mean'), text: tr('El valor más probable en cada píxel que falta; lo medido no se toca.', 'The most likely value at each missing pixel; measured data is left untouched.'), dot: 'bg-signal' },
    { n: '03', title: tr('Incertidumbre σ', 'Uncertainty σ'), text: tr('Cuánto fiarse de cada píxel, calibrada con datos reales.', 'How far to trust each pixel, calibrated on real data.'), dot: 'bg-heat-500' },
  ]
  return (
    <section className="flex min-h-[calc(100dvh-3.75rem)] flex-col justify-center gap-10 py-10 lg:py-6">
      <div className="grid items-center gap-10 lg:grid-cols-[1.05fr_1fr] lg:gap-14">
        <div>
          <p className="inline-flex items-center gap-2 rounded-full border border-violet/40 bg-violet/10 px-3 py-1 font-mono text-xs tracking-wide text-ink-100">
            <span aria-hidden="true" className="size-1.5 rounded-full bg-violet" />
            {tr('Reto', 'Challenge')} 1.27 · Trust the Fill · AFM · PFM · KPFM · STEM
          </p>

          <h1 className="mt-6 font-display text-4xl leading-[1.04] font-bold tracking-tight text-balance text-ink-50 md:text-6xl">
            {tr('Reconstruye lo que falta. ', "Rebuild what's missing. ")}<span className="text-signal">{tr('Cuantifica la fiabilidad de la reconstrucción.', 'Quantify how reliable the reconstruction is.')}</span>
          </h1>

          <p className="mt-6 max-w-[54ch] text-lg leading-relaxed text-ink-200">
            {tr(
              'Rellena las zonas sin medir de una imagen de microscopía y marca, píxel a píxel, dónde la reconstrucción es sólida y dónde es una conjetura.',
              'Fill in the unmeasured areas of a microscopy image and flag, pixel by pixel, where the reconstruction is solid and where it is a guess.',
            )}
          </p>

          <dl className="mt-6 flex flex-wrap gap-x-8 gap-y-3 text-sm">
            <div className="flex items-center gap-2.5">
              <span aria-hidden="true" className="h-2.5 w-10 rounded-full bg-linear-to-r from-signal-dim to-signal" />
              <dt className="text-ink-100">{tr('Media reconstruida', 'Reconstructed mean')}</dt>
            </div>
            <div className="flex items-center gap-2.5">
              <span aria-hidden="true" className="h-2.5 w-10 rounded-full bg-linear-to-r from-heat-700 via-heat-500 to-heat-300" />
              <dt className="text-ink-100">{tr('Incertidumbre σ', 'Uncertainty σ')}</dt>
            </div>
          </dl>

          <div className="mt-8 flex flex-wrap gap-3">
            <button
              type="button"
              onClick={() => onView('viewer')}
              className={`cursor-pointer rounded-lg bg-signal px-6 py-3 font-display text-base font-semibold text-ink-950 transition-[filter] hover:brightness-110 ${focusRing}`}
            >
              {tr('Abrir la herramienta →', 'Open the tool →')}
            </button>
            <button
              type="button"
              onClick={() => onView('gallery')}
              className={`cursor-pointer rounded-lg border border-ink-600 bg-ink-900/70 px-6 py-3 font-display text-base font-semibold text-ink-100 transition-colors hover:border-ink-300 ${focusRing}`}
            >
              {tr('Ver resultados', 'See results')}
            </button>
          </div>
        </div>

        <figure className="m-0 overflow-hidden rounded-2xl border border-white/10 bg-ink-900/70">
          <div className="flex items-center gap-2 border-b border-white/10 px-4 py-2.5">
            <span aria-hidden="true" className="size-2.5 rounded-full bg-ink-600" />
            <span aria-hidden="true" className="size-2.5 rounded-full bg-ink-600" />
            <span aria-hidden="true" className="size-2.5 rounded-full bg-ink-600" />
            <span className="ml-2 font-mono text-xs text-ink-300">{tr('campo 256 × 256 · σ por píxel', '256 × 256 field · σ per pixel')}</span>
          </div>
          <div className="bg-ink-950/80 p-3">
            <FieldCanvas className="block h-64 w-full rounded-lg md:h-80 lg:h-[min(46vh,24rem)]" />
          </div>
          <figcaption className="grid grid-cols-3 gap-px border-t border-white/10 bg-white/10 text-xs">
            <span className="flex items-center gap-2 bg-ink-900 px-4 py-2.5 text-ink-200">
              <i aria-hidden="true" className="size-2.5 rounded-sm bg-signal/60" /> {tr('Medido', 'Measured')}
            </span>
            <span className="flex items-center gap-2 bg-ink-900 px-4 py-2.5 text-ink-200">
              <i aria-hidden="true" className="size-2.5 rounded-sm border border-dashed border-ink-400" /> {tr('Sin medir', 'Unmeasured')}
            </span>
            <span className="flex items-center gap-2 bg-ink-900 px-4 py-2.5 text-ink-200">
              <i aria-hidden="true" className="size-2.5 rounded-sm bg-heat-500" /> {tr('Reconstruido + σ', 'Reconstructed + σ')}
            </span>
          </figcaption>
        </figure>
      </div>

      <div className="grid gap-4 lg:grid-cols-[1.05fr_1fr] lg:gap-14">
        <dl className="grid grid-cols-2 gap-3 md:grid-cols-4">
          {STATS.map((s) => (
            <div key={s.label} className="rounded-xl border border-white/10 bg-ink-900/60 px-4 py-3">
              <dd className={`m-0 font-display text-3xl font-bold tabular-nums ${s.tone}`}>{s.value}</dd>
              <dt className="mt-1 text-xs leading-snug text-ink-300">{s.label}</dt>
            </div>
          ))}
        </dl>
        <ol className="m-0 grid list-none gap-3 p-0 md:grid-cols-3">
          {STEPS.map((s) => (
            <li key={s.n} className="rounded-xl border border-white/10 bg-ink-900/60 px-4 py-3">
              <p className="flex items-center gap-2 font-mono text-xs text-ink-300">
                <span aria-hidden="true" className={`size-2 rounded-full ${s.dot}`} />
                {s.n}
              </p>
              <p className="mt-1 font-display text-sm font-semibold text-ink-50">{s.title}</p>
              <p className="mt-0.5 text-xs leading-snug text-ink-300">{s.text}</p>
            </li>
          ))}
        </ol>
      </div>
    </section>
  )
}
