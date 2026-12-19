import { GAUSSIAN_SLOPE, type ErrorBin } from '../services/diagnostic'
import { muted, small } from './ui'
import { tr } from '../services/i18n'

const W = 320
const PAD = 46
const S = W - PAD - 16

function tick(v: number): string {
  return v === 0 ? '0' : Math.abs(v) >= 100 || Math.abs(v) < 0.01 ? v.toExponential(0) : v.toPrecision(2)
}

// Eje X: σ medio del grupo. Eje Y: error absoluto medio real del grupo.
export default function ErrorSigmaChart({ bins }: { bins: ErrorBin[] }) {
  const max = Math.max(...bins.map((b) => Math.max(b.sigma, b.error)), 1e-12) * 1.05
  const x = (v: number) => PAD + (v / max) * S
  const y = (v: number) => 16 + (1 - v / max) * S
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => t * max)
  const refEnd = Math.min(max, max / GAUSSIAN_SLOPE)

  return (
    <figure className="m-0">
      <svg
        viewBox={`0 0 ${W} ${W}`}
        role="img"
        aria-label={tr('Error medio frente a incertidumbre media por grupos de píxeles', 'Mean error vs. mean uncertainty by pixel group')}
        className="block h-auto w-full max-w-95"
      >
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(0)} x2={x(max)} y1={y(t)} y2={y(t)} className="stroke-ink-700" />
            <line x1={x(t)} x2={x(t)} y1={y(0)} y2={y(max)} className="stroke-ink-700" />
            <text x={PAD - 6} y={y(t) + 4} textAnchor="end" className="fill-ink-300 text-[10px]">
              {tick(t)}
            </text>
            <text x={x(t)} y={y(0) + 16} textAnchor="middle" className="fill-ink-300 text-[10px]">
              {tick(t)}
            </text>
          </g>
        ))}
        <line x1={x(0)} y1={y(0)} x2={x(refEnd)} y2={y(refEnd * GAUSSIAN_SLOPE)} className="stroke-ink-400 [stroke-dasharray:4_3]" />
        <polyline points={bins.map((b) => `${x(b.sigma)},${y(b.error)}`).join(' ')} className="fill-none stroke-heat-400 stroke-2" />
        {bins.map((b, i) => (
          <circle key={i} cx={x(b.sigma)} cy={y(b.error)} r="3" className="fill-heat-400">
            <title>{tr(`Grupo ${i + 1} (${b.count} px): σ medio ${tick(b.sigma)}, error medio ${tick(b.error)}`, `Group ${i + 1} (${b.count} px): mean σ ${tick(b.sigma)}, mean error ${tick(b.error)}`)}</title>
          </circle>
        ))}
        <text x={x(max / 2)} y={W - 2} textAnchor="middle" className="fill-ink-300 text-[10px]">
          {tr('σ medio del grupo', 'Group mean σ')}
        </text>
        <text x="10" y={y(max / 2)} textAnchor="middle" transform={`rotate(-90 10 ${y(max / 2)})`} className="fill-ink-300 text-[10px]">
          {tr('Error medio real', 'Real mean error')}
        </text>
      </svg>
      <figcaption className={`mt-1.5 ${muted} ${small}`}>
        {tr('Cada punto es un 10 % de los huecos ordenados de menor a mayor σ. La línea discontinua es lo esperado si σ estuviera bien calibrada (error ≈ 0,8·σ).', 'Each point is 10 % of the gaps sorted from lowest to highest σ. The dashed line is what to expect if σ were well calibrated (error ≈ 0.8·σ).')}
      </figcaption>
    </figure>
  )
}
