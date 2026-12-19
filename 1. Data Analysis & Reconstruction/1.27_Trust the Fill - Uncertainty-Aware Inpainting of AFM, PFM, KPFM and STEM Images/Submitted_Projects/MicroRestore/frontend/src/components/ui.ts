// Clases de Tailwind compartidas. Los colores salen de los tokens de index.css.
export const focusRing = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-signal'

export const panel =
  'relative mb-4 rounded-xl border border-white/10 bg-ink-900/80 p-5 shadow-[inset_0_1px_0_0_rgb(255_255_255/0.05),0_24px_48px_-28px_rgb(0_0_0/0.9)] backdrop-blur-sm'
export const h2 = 'mb-3 font-display text-lg font-semibold tracking-wide text-ink-100'
export const muted = 'text-ink-300'
export const small = 'text-[0.82rem]'

export const btn = `cursor-pointer rounded-md border border-ink-600 bg-ink-800 px-3.5 py-2 text-sm text-ink-100 transition-colors hover:enabled:border-signal hover:enabled:text-signal disabled:cursor-not-allowed disabled:opacity-50 ${focusRing}`
export const btnPrimary = `w-full cursor-pointer rounded-md bg-signal px-4 py-2.5 font-display text-base font-semibold text-ink-950 transition-[filter] hover:enabled:brightness-110 disabled:cursor-not-allowed disabled:opacity-45 ${focusRing}`
export const linkBtn = `cursor-pointer text-signal underline decoration-signal/40 underline-offset-2 hover:decoration-signal ${focusRing}`

export const field = 'mb-4 flex flex-col gap-1.5'
export const fieldLabel = 'text-sm font-medium text-ink-100'
export const control = `rounded-md border border-ink-600 bg-ink-950 p-2 text-ink-100 ${focusRing}`

export const statGrid = 'm-0 grid grid-cols-[repeat(auto-fill,minmax(190px,1fr))] gap-2.5'
export const statBox = 'rounded-lg border border-ink-700 bg-ink-950/60 px-3 py-2'
export const statLabel = 'text-xs font-medium text-ink-300'
export const statValue = 'm-0 font-mono text-[0.95rem] font-medium text-ink-100 tabular-nums'
