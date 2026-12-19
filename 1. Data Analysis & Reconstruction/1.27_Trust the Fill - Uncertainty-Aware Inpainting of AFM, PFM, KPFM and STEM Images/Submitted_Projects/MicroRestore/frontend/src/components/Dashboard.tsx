import type { ReactNode } from 'react'
import type { Benchmark, OfficialMetric, OfficialScores, Stat } from '../services/microrestore'
import { OFFICIAL_DATASETS, OFFICIAL_MASKS, byMask, cellColor, formatOfficial } from '../services/benchmark'
import { MODALITY_LABELS } from '../services/labels'
import { tr } from '../services/i18n'

// Panel de resumen tipo póster: lo que se muestra en el video en una sola pantalla.
// Todo sale de /api/benchmark (oficial + validación por máscara); las imágenes de ejemplo
// las genera `npm run dashboard:images` en backend/.

const num = (v: number | null | undefined, d = 3) => {
  if (v == null || !Number.isFinite(v)) return '—'
  const text = v.toFixed(d)
  return tr(text.replace('.', ','), text)
}

const METHOD_NAMES: Record<string, string> = {
  get structured() { return 'MicroRestore' },
  get local() { return tr('Interp. local', 'Local interp.') },
  get biharmonic() { return tr('Biarmónica', 'Biharmonic') },
  get linear() { return tr('Lineal', 'Linear') },
  get nearest() { return tr('Vecino cercano', 'Nearest') },
}

// Encabezados cortos para el mapa de calor (el nombre completo va en el título).
const SHORT_MASKS: Record<string, string> = {
  get scan_lines() { return tr('Barrido', 'Scan') },
  get random_lines() { return tr('Aleatorias', 'Random') },
  get lakes() { return tr('Región', 'Region') },
  get blobs() { return tr('Huecos', 'Holes') },
  get dropped_pixels() { return tr('Píxeles', 'Pixels') },
  get cutoff() { return tr('Corte', 'Cut-off') },
}

// Nombres de máscara de la validación (tipos) → nombres del reto (kinds).
const TYPE_TO_KIND: Record<string, string> = {
  scan_lines: 'scan_lines', random_lines: 'random_lines', large_region: 'lakes',
  small_holes: 'blobs', dropped_pixels: 'dropped_pixels', early_stop: 'cutoff',
}

function Card({ title, kicker, tone = 'signal', children }: { title: string; kicker?: string; tone?: 'signal' | 'heat' | 'violet'; children: ReactNode }) {
  const color = tone === 'heat' ? 'text-heat-400' : tone === 'violet' ? 'text-violet' : 'text-signal'
  return (
    <section className="flex min-w-0 flex-col rounded-xl border border-white/10 bg-ink-950/45">
      <header className="border-b border-white/10 px-3.5 py-2.5">
        {kicker && <p className={`font-mono text-[0.62rem] tracking-widest uppercase ${color}`}>{kicker}</p>}
        <h3 className="font-display text-sm font-semibold text-ink-50">{title}</h3>
      </header>
      <div className="flex-1 p-3.5">{children}</div>
    </section>
  )
}

function Kpi({ label, value, hint, delta, good }: { label: string; value: string; hint: string; delta?: string; good?: boolean }) {
  return (
    <div className="rounded-lg border border-signal/25 bg-signal/5 px-3 py-2.5" title={hint}>
      <dt className="text-[0.68rem] font-medium tracking-wide text-ink-300 uppercase">{label}</dt>
      <dd className="m-0 font-mono text-2xl font-semibold text-signal tabular-nums">{value}</dd>
      {delta && <p className={`font-mono text-[0.68rem] ${good ? 'text-signal' : 'text-heat-400'}`}>{delta}</p>}
    </div>
  )
}

// Barras verticales simples con etiqueta de valor e intervalo opcional.
function Bars({ items, digits = 3, max, lowerIsBetter = true }: { items: Array<{ label: string; value: number; lo?: number; hi?: number; highlight?: boolean; bad?: boolean }>; digits?: number; max?: number; lowerIsBetter?: boolean }) {
  const W = 360, H = 190, pad = { l: 8, r: 8, t: 22, b: 40 }
  const top = max ?? Math.max(...items.map((i) => i.hi ?? i.value)) * 1.12
  const bw = (W - pad.l - pad.r) / items.length
  const y = (v: number) => H - pad.b - (v / top) * (H - pad.t - pad.b)
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block h-auto w-full" role="img" aria-label={items.map((i) => `${i.label} ${num(i.value, digits)}`).join(', ')}>
      <line x1={pad.l} x2={W - pad.r} y1={y(0)} y2={y(0)} className="stroke-ink-600" />
      {items.map((it, k) => {
        const x = pad.l + k * bw + bw * 0.18, w = bw * 0.64
        const fill = it.bad ? 'fill-heat-500' : it.highlight ? 'fill-signal' : 'fill-ink-600'
        return (
          <g key={it.label}>
            <rect x={x} y={y(it.value)} width={w} height={Math.max(1, y(0) - y(it.value))} rx="3" className={fill} opacity={it.highlight || it.bad ? 1 : 0.85} />
            {it.lo != null && it.hi != null && (
              <g className="stroke-ink-200" strokeWidth="1.2">
                <line x1={x + w / 2} x2={x + w / 2} y1={y(it.lo)} y2={y(it.hi)} />
                <line x1={x + w / 2 - 4} x2={x + w / 2 + 4} y1={y(it.lo)} y2={y(it.lo)} />
                <line x1={x + w / 2 - 4} x2={x + w / 2 + 4} y1={y(it.hi)} y2={y(it.hi)} />
              </g>
            )}
            <text x={x + w / 2} y={y(it.hi ?? it.value) - 6} textAnchor="middle" className={`font-mono text-[10px] ${it.highlight ? 'fill-signal' : it.bad ? 'fill-heat-400' : 'fill-ink-200'}`}>
              {num(it.value, digits)}
            </text>
            <text x={x + w / 2} y={H - pad.b + 14} textAnchor="middle" className="fill-ink-300 text-[9.5px]">
              {it.label.split(' ').slice(0, 2).join(' ')}
            </text>
            {it.label.split(' ').length > 2 && (
              <text x={x + w / 2} y={H - pad.b + 26} textAnchor="middle" className="fill-ink-300 text-[9.5px]">
                {it.label.split(' ').slice(2).join(' ')}
              </text>
            )}
          </g>
        )
      })}
      <text x={W - pad.r} y={12} textAnchor="end" className="fill-ink-400 text-[9px]">
        {lowerIsBetter ? tr('menor es mejor', 'lower is better') : tr('mayor es mejor', 'higher is better')}
      </text>
    </svg>
  )
}

// Cobertura observada frente a esperada en 50/80/90/95 %. Sobre la diagonal = σ prudente.
function CoverageChart({ points }: { points: Array<{ expected: number; observed: number }> }) {
  const W = 320, H = 240, pad = { l: 34, r: 12, t: 10, b: 30 }
  const x = (v: number) => pad.l + v * (W - pad.l - pad.r)
  const y = (v: number) => H - pad.b - v * (H - pad.t - pad.b)
  const all = [{ expected: 0, observed: 0 }, ...points, { expected: 1, observed: 1 }]
  const path = all.map((p, i) => `${i ? 'L' : 'M'}${x(p.expected).toFixed(1)} ${y(p.observed).toFixed(1)}`).join(' ')
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="block h-auto w-full" role="img" aria-label={tr('Cobertura observada frente a esperada', 'Observed vs. expected coverage')}>
      {[0, 0.2, 0.4, 0.6, 0.8, 1].map((t) => (
        <g key={t}>
          <line x1={x(0)} x2={x(1)} y1={y(t)} y2={y(t)} className="stroke-white/8" />
          <line x1={x(t)} x2={x(t)} y1={y(0)} y2={y(1)} className="stroke-white/8" />
          <text x={pad.l - 6} y={y(t) + 3} textAnchor="end" className="fill-ink-400 font-mono text-[9px]">{Math.round(t * 100)}</text>
          <text x={x(t)} y={H - pad.b + 13} textAnchor="middle" className="fill-ink-400 font-mono text-[9px]">{Math.round(t * 100)}</text>
        </g>
      ))}
      <polygon points={`${x(0)},${y(0)} ${x(1)},${y(1)} ${x(0)},${y(1)}`} className="fill-signal/5" />
      <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} className="stroke-ink-400" strokeDasharray="4 3" />
      <path d={path} fill="none" className="stroke-signal" strokeWidth="2.2" />
      {points.map((p) => (
        <g key={p.expected}>
          <circle cx={x(p.expected)} cy={y(p.observed)} r="3.5" className="fill-signal" />
          <text x={x(p.expected) - 6} y={y(p.observed) - 7} textAnchor="end" className="fill-ink-100 font-mono text-[9px]">
            {Math.round(p.observed * 100)}
          </text>
        </g>
      ))}
      <text x={x(0.04)} y={y(0.92)} className="fill-signal text-[9.5px]">{tr('Incertidumbre conservadora', 'Conservative uncertainty')}</text>
      <text x={x(0.98)} y={y(0.1)} textAnchor="end" className="fill-heat-400 text-[9.5px]">{tr('Exceso de confianza', 'Overconfident')}</text>
      <text x={(W + pad.l) / 2} y={H - 3} textAnchor="middle" className="fill-ink-300 text-[9.5px]">{tr('Cobertura esperada (%)', 'Expected coverage (%)')}</text>
      <text x={9} y={y(0.5)} textAnchor="middle" transform={`rotate(-90 9 ${y(0.5)})`} className="fill-ink-300 text-[9.5px]">{tr('Observada (%)', 'Observed (%)')}</text>
    </svg>
  )
}

// Tira de imágenes: entrada → media → σ.
function Strip({ name, caption, warn }: { name: string; caption: string; warn?: boolean }) {
  const frames: Array<[string, string]> = [
    ['input', tr('Entrada (huecos)', 'Input (gaps)')],
    ['mean', tr('Media reconstruida', 'Reconstructed mean')],
    ['sigma', tr('Incertidumbre σ', 'Uncertainty σ')],
  ]
  return (
    <figure className="m-0">
      <div className="grid grid-cols-[1fr_auto_1fr_auto_1fr] items-center gap-1">
        {frames.map(([suffix, label], k) => (
          <div key={suffix} className="contents">
            {k > 0 && <span aria-hidden="true" className="font-mono text-ink-400">→</span>}
            <div className="min-w-0 text-center">
              <img
                src={`${import.meta.env.BASE_URL}dashboard/${name}-${suffix}.png`}
                alt={`${label} · ${caption}`}
                className={`aspect-square w-full rounded-md border [image-rendering:pixelated] ${suffix === 'sigma' && warn ? 'border-heat-500/70' : 'border-ink-700'}`}
              />
              <span className="mt-0.5 block text-[0.62rem] leading-tight text-ink-300">{label}</span>
            </div>
          </div>
        ))}
      </div>
      <figcaption className="mt-1.5 text-[0.7rem] text-ink-400">{caption}</figcaption>
    </figure>
  )
}

export default function Dashboard({ data }: { data: Benchmark }) {
  const official = data.official
  const v = data.masked_validation
  const final = official?.methods[official.final_method]
  const v1 = official?.methods.calibrated
  const model = v ? v.uncertainty.variants['modelo × escala/modalidad'] ?? Object.values(v.uncertainty.variants).at(-1) : undefined

  // KPIs oficiales (servidor del reto) con la mejora frente al método base.
  const delta = (k: OfficialMetric, better: 'low' | 'high') => {
    if (!final || !v1) return undefined
    const d = final.overall[k] - v1.overall[k]
    const rel = (Math.abs(d) / Math.abs(v1.overall[k])) * 100
    const good = better === 'low' ? d < 0 : d > 0
    return { text: `${d < 0 ? '▼' : '▲'} ${num(rel, 1)} % ${tr('vs. método base', 'vs. baseline')}`, good }
  }

  // NRMSE por método en la validación interna (con intervalos bootstrap).
  const methodBars = v
    ? [...v.methods]
        .reverse()
        .map((m) => ({ id: m, s: v.nrmse.global[m] }))
        .filter((x): x is { id: string; s: Stat } => !!x.s)
        .map(({ id, s }) => ({ label: METHOD_NAMES[id] ?? id, value: s.value, lo: s.lo, hi: s.hi, highlight: id === 'structured' }))
    : []

  // SSIM y NRMSE por tipo de pérdida (oficial, media de los 5 datasets).
  const masks = final ? byMask(final) : {}
  const maskOrder = Object.keys(OFFICIAL_MASKS)
  const ssimBars = Object.entries(masks)
    .sort(([a], [b]) => maskOrder.indexOf(a) - maskOrder.indexOf(b))
    .map(([k, s]) => ({ label: SHORT_MASKS[k] ?? k, value: s.ssim, bad: s.ssim < 0.6, highlight: s.ssim >= 0.9 }))
    .sort((a, b) => b.value - a.value)
  const worst = Object.entries(masks).sort(([, a], [, b]) => b.nrmse - a.nrmse)[0]

  // Mapa de cobertura 90 % (dataset × máscara). Ideal 0,90.
  const datasets = final ? Object.keys(final.datasets) : []

  const covPoints = model
    ? ([[0.5, model.global.cov50], [0.8, model.global.cov80], [0.9, model.global.cov90], [0.95, model.global.cov95]] as Array<[number, Stat | null]>)
        .filter(([, s]) => s)
        .map(([e, s]) => ({ expected: e, observed: s!.value }))
    : []

  const stem = final?.datasets.stem
  const stemPhysics = v?.physics.structured?.haadf_stem
  const nrmseOfficial = final?.overall.nrmse

  return (
    <div className="flex flex-col gap-4">
      <header className="flex flex-wrap items-end justify-between gap-3 rounded-xl border border-white/10 bg-gradient-to-r from-violet/10 via-ink-950/40 to-signal/10 px-4 py-3">
        <div>
          <p className="font-mono text-[0.66rem] tracking-widest text-violet uppercase">{tr('Reto 1.27 · Trust the Fill', 'Challenge 1.27 · Trust the Fill')}</p>
          <h2 className="font-display text-xl font-semibold text-ink-50">{tr('MicroRestore — informe de evaluación', 'MicroRestore — evaluation report')}</h2>
          <p className="text-xs text-ink-300">
            {official?.image_count ?? data.sample_count} {tr('imágenes reales · 5 modalidades · 6 tipos de dato faltante', 'real images · 5 modalities · 6 missing-data types')}
          </p>
        </div>
        <p className="max-w-md text-[0.7rem] text-ink-400">
          {tr(
            'Puntuación oficial: calculada por el servidor del reto con la referencia oculta. Validación interna: se ocultan zonas medidas y se comparan con su valor real.',
            'Official score: computed by the challenge server with the hidden reference. Internal validation: measured areas are hidden and compared with their true value.',
          )}
        </p>
      </header>

      <div className="grid gap-4 xl:grid-cols-3">
        {/* ------------------------------------------------ columna 1: rendimiento */}
        <div className="flex min-w-0 flex-col gap-4">
          <Card kicker={tr('Puntuación oficial', 'Official score')} title={tr('Rendimiento global', 'Global performance')}>
            {final ? (
              <dl className="m-0 grid grid-cols-2 gap-2">
                <Kpi label="NRMSE" value={num(final.overall.nrmse)} hint={tr('Error / rango de la imagen', 'Error / image range')} delta={delta('nrmse', 'low')?.text} good={delta('nrmse', 'low')?.good} />
                <Kpi label="SSIM" value={num(final.overall.ssim)} hint={tr('Similitud estructural', 'Structural similarity')} delta={delta('ssim', 'high')?.text} good={delta('ssim', 'high')?.good} />
                <Kpi label="CRPS" value={num(final.overall.crps, 4)} hint={tr('Exactitud + incertidumbre', 'Accuracy + uncertainty')} delta={delta('crps', 'low')?.text} good={delta('crps', 'low')?.good} />
                <Kpi label={tr('Cobertura 90 %', '90 % coverage')} value={num(final.overall.coverage_90)} hint={tr('Ideal 0,90', 'Ideal 0.90')} />
              </dl>
            ) : (
              <p className="text-xs text-ink-400">{tr('Sin resultados oficiales en el backend.', 'No official results in the backend.')}</p>
            )}
          </Card>

          {methodBars.length > 0 && (
            <Card kicker={tr('Validación interna · 714 ejecuciones', 'Internal validation · 714 runs')} title={tr('NRMSE por método', 'NRMSE by method')}>
              <Bars items={methodBars} digits={3} />
            </Card>
          )}

          <Card kicker={tr('Huecos estrechos', 'Narrow gaps')} title={tr('Líneas aleatorias y píxeles perdidos', 'Random lines and dropped pixels')}>
            <Strip name="random-lines" caption={`AFM Height · ${tr('líneas aleatorias', 'random lines')} · SSIM ${num(masks.random_lines?.ssim)}`} />
          </Card>
        </div>

        {/* ------------------------------------------------ columna 2: calibración */}
        <div className="flex min-w-0 flex-col gap-4">
          {covPoints.length > 0 && (
            <Card kicker={tr('Fiabilidad', 'Reliability')} title={tr('Calibración de la incertidumbre', 'Uncertainty calibration')}>
              <CoverageChart points={covPoints} />
            </Card>
          )}

          {final && (
            <Card kicker={tr('Puntuación oficial', 'Official score')} title={tr('Cobertura 90 % por modalidad × máscara', '90 % coverage by modality × mask')}>
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-[0.7rem]">
                  <thead>
                    <tr className="text-ink-300">
                      <th scope="col" className="px-1.5 py-1 text-left font-medium" />
                      {maskOrder.map((k) => (
                        <th key={k} scope="col" title={OFFICIAL_MASKS[k]} className="px-1 py-1 text-center leading-tight font-medium">{SHORT_MASKS[k] ?? k}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {datasets.map((d) => (
                      <tr key={d}>
                        <th scope="row" className="px-1.5 py-1 text-left font-medium whitespace-nowrap text-ink-100">{OFFICIAL_DATASETS[d] ?? d}</th>
                        {maskOrder.map((k) => {
                          const s: OfficialScores | undefined = final.datasets[d].by_group[k]
                          return (
                            <td
                              key={k}
                              title={s ? `NRMSE ${formatOfficial('nrmse', s.nrmse)} · SSIM ${formatOfficial('ssim', s.ssim)} · n=${s.n ?? '?'}` : ''}
                              className="border border-ink-950 px-1 py-1.5 text-center font-mono text-ink-50 tabular-nums"
                              style={{ background: cellColor(s ? Math.min(1, Math.abs(s.coverage_90 - 0.9) / 0.08) : null) }}
                            >
                              {s ? num(s.coverage_90, 2) : '—'}
                            </td>
                          )
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          )}

          <Card kicker={tr('Red atómica', 'Atomic lattice')} title={tr('Entrada → media → σ', 'Input → mean → σ')}>
            <Strip name="stem-region" caption={`HAADF-STEM · ${tr('región grande', 'large region')}`} />
          </Card>
        </div>

        {/* ------------------------------------------------ columna 3: límites */}
        <div className="flex min-w-0 flex-col gap-4">
          <div className="flex items-center gap-2 rounded-lg border border-heat-500/50 bg-heat-500/10 px-3 py-2 font-display text-sm font-semibold text-heat-400" role="note">
            <span aria-hidden="true">⚠</span>
            {tr('Limitaciones: extrapolación lejana y ruido de alta frecuencia', 'Limitations: far extrapolation and high-frequency noise')}
          </div>

          <Card tone="heat" kicker={tr('Limitaciones', 'Limitations')} title={tr('Barrido interrumpido', 'Early-stopped scan')}>
            <div className="flex flex-col gap-3">
              <Strip name="stem-cutoff" warn caption={`HAADF-STEM · ${tr('30 % inferior sin medir · la red se continúa', 'bottom 30 % missing · lattice is continued')}`} />
              <Strip name="topo-cutoff" warn caption={`Topography · ${tr('granos: se pierden los bordes', 'grains: boundaries are lost')}${worst ? ` · NRMSE ${num(worst[1].nrmse)}` : ''}`} />
            </div>
          </Card>

          {ssimBars.length > 0 && (
            <Card tone="heat" kicker={tr('Puntuación oficial', 'Official score')} title={tr('SSIM por tipo de pérdida', 'SSIM by loss type')}>
              <Bars items={ssimBars} digits={2} max={1} lowerIsBetter={false} />
            </Card>
          )}

          <Card tone="heat" title={tr('Conclusiones', 'Conclusions')}>
            <ul className="m-0 list-disc space-y-1.5 pl-4 text-xs text-ink-200">
              {worst && (
                <li>
                  {tr('Mayor error: ', 'Highest error: ')}<strong>{OFFICIAL_MASKS[worst[0]]}</strong> (NRMSE {num(worst[1].nrmse)} {tr('frente a', 'vs')} {num(nrmseOfficial)} {tr('global', 'overall')}).
                </li>
              )}
              {stem && (
                <li>
                  {tr('HAADF-STEM: incertidumbre bien escalada (cobertura 90 %: ', 'HAADF-STEM: well-scaled uncertainty (90 % coverage: ')}{num(stem.overall.coverage_90, 2)}{tr(') y baja correlación con el error (', ') and low correlation with error (')}{num(stem.overall.unc_err_corr, 2)}{tr('), dominado por ruido de conteo.', '), dominated by counting noise.')}
                </li>
              )}
              {stemPhysics?.roughness_ratio && (
                <li>
                  {tr('Rugosidad reconstruida en HAADF-STEM: ', 'Reconstructed HAADF-STEM roughness: ')}{num(stemPhysics.roughness_ratio.value, 2)}{tr(' de la medida; la media es más suave que la señal original.', ' of the measured value; the mean is smoother than the original signal.')}
                </li>
              )}
              {v && (
                <li>
                  {tr('Mejores resultados: ', 'Best results: ')}{MODALITY_LABELS.afm_height} NRMSE {num(v.nrmse.by_modality.afm_height?.structured?.value)}, {tr('líneas aleatorias y píxeles perdidos con SSIM ≈ ', 'random lines and dropped pixels with SSIM ≈ ')}{num(masks[TYPE_TO_KIND.random_lines]?.ssim, 2)}.
                </li>
              )}
              {final && (
                <li>
                  {tr('Error de calibración oficial: ', 'Official calibration error: ')}{num(final.overall.calib_error)}
                  {v1 ? ` (${tr('método base', 'baseline')}: ${num(v1.overall.calib_error)})` : ''}.
                </li>
              )}
            </ul>
          </Card>
        </div>
      </div>
    </div>
  )
}
