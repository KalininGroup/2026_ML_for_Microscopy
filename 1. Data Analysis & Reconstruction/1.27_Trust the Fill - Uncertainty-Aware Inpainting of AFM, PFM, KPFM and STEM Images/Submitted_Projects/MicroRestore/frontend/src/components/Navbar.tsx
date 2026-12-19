import type { View } from '../services/types'
import { setLang, tr, useLang, type Lang } from '../services/i18n'
import { focusRing } from './ui'

const LINKS: Array<{ id: View; es: string; en: string }> = [
  { id: 'home', es: 'Inicio', en: 'Home' },
  { id: 'viewer', es: 'Reconstrucción', en: 'Reconstruction' },
  { id: 'benchmark', es: 'Benchmark', en: 'Benchmark' },
  { id: 'gallery', es: 'Galería', en: 'Gallery' },
]

// Banderas dibujadas en SVG: los emoji de bandera no se ven en Windows.
function Flag({ lang }: { lang: Lang }) {
  return (
    <svg viewBox="0 0 24 16" className="h-3.5 w-5 shrink-0 rounded-[2px]" aria-hidden="true">
      {lang === 'en' ? (
        <>
          <rect width="24" height="16" fill="#012169" />
          <path d="M0 0 L24 16 M24 0 L0 16" stroke="#fff" strokeWidth="3.2" />
          <path d="M0 0 L24 16 M24 0 L0 16" stroke="#C8102E" strokeWidth="1.2" />
          <path d="M12 0 V16 M0 8 H24" stroke="#fff" strokeWidth="5.4" />
          <path d="M12 0 V16 M0 8 H24" stroke="#C8102E" strokeWidth="3.2" />
        </>
      ) : (
        <>
          <rect width="24" height="16" fill="#AA151B" />
          <rect y="4" width="24" height="8" fill="#F1BF00" />
        </>
      )}
    </svg>
  )
}

function LanguageSwitch() {
  const lang = useLang()
  return (
    <div role="group" aria-label={tr('Idioma', 'Language')} className="flex gap-1 rounded-lg border border-ink-700 bg-ink-900/80 p-1">
      {(['en', 'es'] as const).map((l) => (
        <button
          key={l}
          type="button"
          aria-pressed={lang === l}
          title={l === 'en' ? 'English' : 'Español'}
          onClick={() => setLang(l)}
          className={`flex cursor-pointer items-center gap-1.5 rounded-md px-2 py-1.5 font-mono text-xs font-semibold transition-colors ${focusRing} ${
            lang === l ? 'bg-signal/15 text-signal ring-1 ring-signal/50 ring-inset' : 'text-ink-300 hover:text-ink-100'
          }`}
        >
          <Flag lang={l} />
          {l.toUpperCase()}
        </button>
      ))}
    </div>
  )
}

interface Props {
  view: View
  onView: (view: View) => void
}

// Marca: una cuadrícula de 3×3 píxeles a la que le falta uno (frío) y otro es incierto (cálido).
function Mark() {
  return (
    <svg viewBox="0 0 24 24" className="size-8" aria-hidden="true">
      {[0, 1, 2].flatMap((r) =>
        [0, 1, 2].map((c) => {
          const missing = r === 1 && c === 1
          const hot = r === 1 && c === 2
          return (
            <rect
              key={`${r}${c}`}
              x={1 + c * 7.5}
              y={1 + r * 7.5}
              width="6"
              height="6"
              rx="1.2"
              className={missing ? 'fill-none stroke-signal/70 [stroke-dasharray:2_1.6]' : hot ? 'fill-heat-500' : 'fill-signal'}
              style={missing ? undefined : { opacity: 0.35 + ((r * 3 + c) % 4) * 0.2 }}
            />
          )
        }),
      )}
    </svg>
  )
}

export default function Navbar({ view, onView }: Props) {
  useLang()
  return (
    <header className="sticky top-0 z-30 border-b border-ink-700/80 bg-ink-950/75 backdrop-blur-md">
      <nav className="mx-auto flex max-w-350 flex-wrap items-center gap-x-8 gap-y-2 px-5 py-2.5" aria-label="Principal">
        <button type="button" onClick={() => onView('home')} className={`flex cursor-pointer items-center gap-3 rounded-md text-left ${focusRing}`}>
          <Mark />
          <div className="leading-tight">
            <p className="font-display text-xl font-bold tracking-wide text-ink-50">MicroRestore</p>
            <p className="hidden text-xs text-ink-300 md:block">{tr('Reconstrucción con incertidumbre por píxel', 'Reconstruction with per-pixel uncertainty')}</p>
          </div>
        </button>

        <ul className="ml-auto flex max-w-full flex-wrap gap-1 rounded-lg border border-ink-700 bg-ink-900/80 p-1">
          {LINKS.map(({ id, es, en }) => {
            const active = view === id
            return (
              <li key={id}>
                <button
                  type="button"
                  aria-current={active ? 'page' : undefined}
                  onClick={() => onView(id)}
                  className={`cursor-pointer rounded-md px-2 py-1.5 font-display text-xs sm:px-4 sm:text-sm font-semibold tracking-wide transition-colors ${focusRing} ${
                    active
                      ? 'bg-signal/15 text-signal ring-1 ring-signal/50 ring-inset'
                      : 'text-ink-300 hover:text-ink-100'
                  }`}
                >
                  {tr(es, en)}
                </button>
              </li>
            )
          })}
        </ul>

        <LanguageSwitch />

      </nav>
    </header>
  )
}
