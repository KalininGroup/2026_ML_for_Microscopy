import type { MaskedValidation as Data, Stat } from '../services/microrestore'
import { MASK_LABELS, MODALITY_LABELS, type RealMaskType } from '../services/labels'
import { tr } from '../services/i18n'

const METHOD_LABELS = (id: string): string =>
  ({
    nearest: tr('Vecino más cercano', 'Nearest neighbour'),
    linear: tr('Lineal', 'Linear'),
    biharmonic: tr('Biarmónica', 'Biharmonic'),
    local: tr('Interpolación local', 'Local interpolation'),
    structured: 'MicroRestore',
  })[id] ?? id

const MODEL = 'modelo × escala/modalidad'
const f = (s: Stat | null | undefined, d = 3) => (s ? s.value.toFixed(d) : '—')
const ci = (s: Stat | null | undefined, d = 3) => (s ? `${s.lo.toFixed(d)} – ${s.hi.toFixed(d)}` : '')

function Box({ title, note, children }: { title: string; note?: string; children: React.ReactNode }) {
  return (
    <section className="min-w-0 rounded-xl border border-white/10 bg-ink-950/40">
      <h3 className="border-b border-white/10 px-3 py-2 font-display text-sm font-semibold text-ink-100">{title}</h3>
      <div className="overflow-x-auto">{children}</div>
      {note && <p className="border-t border-white/5 px-3 py-2 text-[0.7rem] text-ink-400">{note}</p>}
    </section>
  )
}

const th = 'px-2 py-1.5 text-right font-medium whitespace-nowrap'
const td = 'px-2 py-1.5 text-right font-mono text-ink-50 tabular-nums'

// NRMSE por categoría y método. El mejor de cada fila se resalta; el intervalo va en el título de la celda.
function NrmseTable({ rows, label, methods }: { rows: Array<[string, Record<string, Stat | null>]>; label: (id: string) => string; methods: string[] }) {
  return (
    <table className="w-full border-collapse text-xs">
      <thead>
        <tr className="text-ink-300">
          <th scope="col" className="px-3 py-1.5 text-left font-medium" />
          {methods.map((m) => (
            <th key={m} scope="col" className={th}>
              {METHOD_LABELS(m)}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map(([id, v]) => {
          const best = Math.min(...methods.map((m) => v[m]?.value ?? Infinity))
          return (
            <tr key={id} className="border-t border-white/5">
              <th scope="row" className="px-3 py-1.5 text-left font-medium whitespace-nowrap text-ink-100">
                {label(id)}
              </th>
              {methods.map((m) => (
                <td
                  key={m}
                  title={`IC 95 %: ${ci(v[m])}`}
                  className={`${td} ${v[m]?.value === best ? 'font-semibold text-signal' : ''}`}
                >
                  {f(v[m])}
                </td>
              ))}
            </tr>
          )
        })}
      </tbody>
    </table>
  )
}

// Curva riesgo-cobertura: error de los píxeles conservados al descartar los de mayor σ.
function RiskCoverage({ base, model }: { base: Array<{ coverage: number; nrmse: number }>; model: Array<{ coverage: number; nrmse: number }> }) {
  const W = 360, H = 190, pad = { l: 44, r: 10, t: 10, b: 30 }
  const max = Math.max(...base.map((p) => p.nrmse), ...model.map((p) => p.nrmse)) * 1.08
  const x = (c: number) => pad.l + ((c - 0.1) / 0.9) * (W - pad.l - pad.r)
  const y = (v: number) => H - pad.b - (v / max) * (H - pad.t - pad.b)
  const line = (pts: typeof base) => pts.map((p, i) => `${i ? 'L' : 'M'}${x(p.coverage).toFixed(1)} ${y(p.nrmse).toFixed(1)}`).join(' ')
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="mx-auto block h-auto w-full max-w-md" role="img" aria-label={tr('Curva riesgo-cobertura', 'Risk-coverage curve')}>
      {[0, 0.25, 0.5, 0.75, 1].map((k) => (
        <g key={k}>
          <line x1={pad.l} x2={W - pad.r} y1={y(max * k)} y2={y(max * k)} className="stroke-white/10" />
          <text x={pad.l - 6} y={y(max * k) + 3} textAnchor="end" className="fill-ink-400 font-mono text-[9px]">
            {(max * k).toFixed(3)}
          </text>
        </g>
      ))}
      {[0.1, 0.3, 0.5, 0.7, 1].map((c) => (
        <text key={c} x={x(c)} y={H - 14} textAnchor="middle" className="fill-ink-400 font-mono text-[9px]">
          {Math.round(c * 100)} %
        </text>
      ))}
      <text x={(W + pad.l) / 2} y={H - 2} textAnchor="middle" className="fill-ink-300 text-[9px]">
        {tr('Píxeles conservados (de menor a mayor σ)', 'Pixels kept (lowest to highest σ)')}
      </text>
      <path d={line(base)} fill="none" className="stroke-ink-400" strokeWidth="1.5" strokeDasharray="4 3" />
      <path d={line(model)} fill="none" className="stroke-signal" strokeWidth="2" />
    </svg>
  )
}

export default function MaskedValidation({ data }: { data: Data }) {
  const { protocol: p, uncertainty: u, reliability: r } = data
  const modalities = Object.keys(data.nrmse.by_modality)
  const base = u.variants.base, model = u.variants[MODEL]
  const pct = (x: number) => `${(x * 100).toFixed(0)} %`
  const physicsMethods = ['structured', 'linear', 'biharmonic']

  return (
    <div className="flex flex-col gap-4">
      <p className="max-w-[90ch] text-xs text-ink-300">
        {tr(
          `Ocultamos cada una de las seis formas de pérdida sobre mediciones reales de las ${p.images} imágenes (${p.runs} ejecuciones, proporciones como las del reto) y reconstruimos con el mismo método que se entrega. Error normalizado por el rango de las mediciones; intervalos bootstrap por imagen en el título de cada celda. La incertidumbre se evalúa fuera de muestra (${p.folds} pliegues por imagen, sin fugas entre máscaras de una misma imagen). La puntuación oficial la calcula el servidor del reto con la referencia completa.`,
          `We hide each of the six loss shapes on real measurements of the ${p.images} images (${p.runs} runs, with challenge-like proportions) and reconstruct with the same method we deliver. Error is normalized by the measurement range; per-image bootstrap intervals are in each cell's tooltip. Uncertainty is evaluated out of sample (${p.folds} image-grouped folds, no leakage between masks of one image). The official score is computed by the challenge server with the full reference.`,
        )}
      </p>

      <div className="grid gap-4 xl:grid-cols-2">
        <Box title={tr('Error (NRMSE) por tipo de pérdida · menor es mejor', 'Error (NRMSE) by loss type · lower is better')}>
          <NrmseTable rows={p.masks.map((m) => [m, data.nrmse.by_mask[m]])} label={(id) => MASK_LABELS[id as RealMaskType]} methods={data.methods} />
        </Box>
        <Box
          title={tr('Error (NRMSE) por modalidad · menor es mejor', 'Error (NRMSE) by modality · lower is better')}
          note={tr(
            'La biarmónica y la interpolación lineal son referencias sencillas: MicroRestore las mejora poco en AFM y topografía, y más en huecos pequeños y STEM.',
            'Biharmonic and linear interpolation are simple baselines: MicroRestore improves on them only slightly for AFM and topography, and more for small holes and STEM.',
          )}
        >
          <NrmseTable rows={modalities.map((m) => [m, data.nrmse.by_modality[m]])} label={(id) => MODALITY_LABELS[id] ?? id} methods={data.methods} />
        </Box>
      </div>

      <div className="grid gap-4 xl:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
        <Box
          title={tr('Incertidumbre σ: antes y después del modelo (fuera de muestra)', 'Uncertainty σ: before and after the model (out of sample)')}
          note={tr(
            'Cobertura ideal: 50 / 80 / 90 / 95 %. La correlación σ–error es baja en STEM (el error es sobre todo ruido atómico) y en KPFM; los errores no son gaussianos (cob. 50 % > 50 % con cob. 90 % ≈ 90 %). En el servidor oficial el modelo mejoró la correlación pero empeoró la calibración y el CRPS, así que se entrega la σ base calibrada por imagen.',
            'Ideal coverage: 50 / 80 / 90 / 95 %. σ–error correlation is low for STEM (error is mostly atomic noise) and KPFM; errors are not Gaussian (50 % coverage > 50 % at 90 % coverage ≈ 90 %). On the official server the model raised the correlation but worsened calibration and CRPS, so the delivered σ is the per-image calibrated base σ.',
          )}
        >
          <table className="w-full border-collapse text-xs">
            <thead>
              <tr className="text-ink-300">
                <th scope="col" className="px-3 py-1.5 text-left font-medium" />
                {[tr('Corr. σ–error', 'σ–error corr.'), 'CRPS', tr('Error calib.', 'Calib. error'), 'Cov. 50', 'Cov. 80', 'Cov. 90', 'Cov. 95', tr('Nitidez', 'Sharpness')].map((h) => (
                  <th key={h} scope="col" className={th}>
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {(
                [
                  [tr('σ base · global', 'Base σ · global'), base.global],
                  [tr('σ modelo · global', 'Model σ · global'), model.global],
                  ...modalities.map((m): [string, typeof base.global] => [`${MODALITY_LABELS[m] ?? m} · ${tr('modelo', 'model')}`, model.by_modality[m]]),
                ] as Array<[string, typeof base.global]>
              ).map(([label, s]) => (
                <tr key={label} className="border-t border-white/5">
                  <th scope="row" className="px-3 py-1.5 text-left font-medium whitespace-nowrap text-ink-100">
                    {label}
                  </th>
                  <td className={td} title={ci(s.corr)}>{f(s.corr)}</td>
                  <td className={td} title={ci(s.crps, 4)}>{f(s.crps, 4)}</td>
                  <td className={td} title={ci(s.calib_error)}>{f(s.calib_error)}</td>
                  <td className={td}>{f(s.cov50, 2)}</td>
                  <td className={td}>{f(s.cov80, 2)}</td>
                  <td className={td}>{f(s.cov90, 2)}</td>
                  <td className={td}>{f(s.cov95, 2)}</td>
                  <td className={td}>{f(s.sharpness, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Box>
        <Box
          title={tr('Riesgo–cobertura: ¿descartar lo incierto baja el error?', 'Risk–coverage: does dropping the uncertain pixels lower the error?')}
          note={tr(
            `Línea azul: σ del modelo; punteada: σ base. Con el 10 % de píxeles más seguros el error es ${f(model.risk_coverage[0] ? { value: model.risk_coverage[0].nrmse, lo: 0, hi: 0 } : null, 3)} frente a ${f({ value: model.risk_coverage[9].nrmse, lo: 0, hi: 0 }, 3)} con todos.`,
            `Blue line: model σ; dashed: base σ. With the 10 % safest pixels the error is ${f({ value: model.risk_coverage[0].nrmse, lo: 0, hi: 0 }, 3)} versus ${f({ value: model.risk_coverage[9].nrmse, lo: 0, hi: 0 }, 3)} with all pixels.`,
          )}
        >
          <div className="p-3">
            <RiskCoverage base={base.risk_coverage} model={model.risk_coverage} />
          </div>
        </Box>
      </div>

      <Box
        title={tr('Validación física en la región oculta · 1 = igual que la referencia', 'Physical validation in the hidden region · 1 = same as the reference')}
        note={tr(
          'Valores < 1 indican suavizado: la media reconstruida pierde rugosidad y bordes (la media minimiza el error, no reproduce el ruido). En STEM los picos de Fourier dominantes se conservan porque proceden de la zona medida; la rugosidad baja a ≈ 0,3, es decir, las manchas lisas que ve el jurado.',
          'Values < 1 indicate smoothing: the reconstructed mean loses roughness and edges (the mean minimizes error; it does not reproduce noise). For STEM the dominant Fourier peaks are kept because they come from the measured area; roughness drops to ≈ 0.3, i.e. the smooth patches a judge sees.',
        )}
      >
        <table className="w-full border-collapse text-xs">
          <thead>
            <tr className="text-ink-300">
              <th scope="col" className="px-3 py-1.5 text-left font-medium">{tr('Modalidad · método', 'Modality · method')}</th>
              {[tr('Gradiente', 'Gradient'), tr('Rugosidad', 'Roughness'), tr('Bordes', 'Edges'), tr('Picos Fourier', 'Fourier peaks'), tr('Intensidad picos', 'Peak intensity')].map((h) => (
                <th key={h} scope="col" className={th}>
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {modalities.flatMap((mod) =>
              physicsMethods.map((m) => {
                const s = data.physics[m]?.[mod]
                if (!s) return null
                return (
                  <tr key={`${mod}-${m}`} className="border-t border-white/5">
                    <th scope="row" className="px-3 py-1.5 text-left font-medium whitespace-nowrap text-ink-100">
                      {MODALITY_LABELS[mod] ?? mod} <span className="text-ink-400">· {METHOD_LABELS(m)}</span>
                    </th>
                    <td className={td} title={ci(s.gradient_ratio, 2)}>{f(s.gradient_ratio, 2)}</td>
                    <td className={td} title={ci(s.roughness_ratio, 2)}>{f(s.roughness_ratio, 2)}</td>
                    <td className={td} title={ci(s.edge_preservation, 2)}>{f(s.edge_preservation, 2)}</td>
                    <td className={td}>{f(s.fourier_peak_recovery, 2)}</td>
                    <td className={td}>{f(s.fourier_peak_intensity, 2)}</td>
                  </tr>
                )
              }),
            )}
          </tbody>
        </table>
      </Box>

      <p className="max-w-[90ch] text-xs text-ink-300">
        {tr(
          `Zonas fiables: σ < ${pct(r.thresholds.caution)} del rango (error medio ≈ ${pct(r.expected_error.reliable)}), con cautela hasta ${pct(r.thresholds.unreliable)} (≈ ${pct(r.expected_error.caution)}) y no fiables por encima (≈ ${pct(r.expected_error.unreliable)}). La reconstrucción las marca como advertencia en el visor.`,
          `Reliable areas: σ < ${pct(r.thresholds.caution)} of the range (mean error ≈ ${pct(r.expected_error.reliable)}), caution up to ${pct(r.thresholds.unreliable)} (≈ ${pct(r.expected_error.caution)}) and unreliable above (≈ ${pct(r.expected_error.unreliable)}). The viewer shows them as a warning.`,
        )}
      </p>
    </div>
  )
}
