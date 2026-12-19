import type { CurvePoint } from '../services/microrestore'
import { muted, small } from './ui'
import { tr } from '../services/i18n'

// Curva de calibración: fracción esperada vs observada de píxeles dentro de kσ.
// La diagonal y = x es la calibración perfecta.
const W = 320
const PAD = 40
const S = W - PAD - 16
const TICKS = [0, 0.25, 0.5, 0.75, 1]

export default function CalibrationChart({ curve, title }: { curve: CurvePoint[]; title: string }) {
  const x = (v: number) => PAD + v * S
  const y = (v: number) => 16 + (1 - v) * S
  const points = curve.map((p) => `${x(p.expected)},${y(p.observed)}`).join(' ')

  return (
    <figure className="m-0">
      <svg viewBox={`0 0 ${W} ${W}`} role="img" aria-label={`${tr('Curva de calibración', 'Calibration curve')}: ${title}`} className="mx-auto block h-auto w-full max-w-[min(100%,calc(100dvh-17rem))]">
        {TICKS.map((t) => (
          <g key={t}>
            <line x1={x(0)} x2={x(1)} y1={y(t)} y2={y(t)} className="stroke-ink-700" />
            <line x1={x(t)} x2={x(t)} y1={y(0)} y2={y(1)} className="stroke-ink-700" />
            <text x={PAD - 6} y={y(t) + 4} textAnchor="end" className="fill-ink-300 text-[10px]">
              {t * 100}
            </text>
            <text x={x(t)} y={y(0) + 16} textAnchor="middle" className="fill-ink-300 text-[10px]">
              {t * 100}
            </text>
          </g>
        ))}
        <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} className="stroke-ink-400 [stroke-dasharray:4_3]" />
        {points && <polyline points={points} className="fill-none stroke-signal stroke-2" />}
        {curve.map((p) => (
          <circle key={p.sigma} cx={x(p.expected)} cy={y(p.observed)} r="3" className="fill-signal">
            <title>{tr(`${p.sigma}σ: esperado ${(p.expected * 100).toFixed(1)} %, observado ${(p.observed * 100).toFixed(1)} %`, `${p.sigma}σ: expected ${(p.expected * 100).toFixed(1)} %, observed ${(p.observed * 100).toFixed(1)} %`)}</title>
          </circle>
        ))}
        <text x={x(0.5)} y={W - 2} textAnchor="middle" className="fill-ink-300 text-[10px]">
          {tr('Esperado (%)', 'Expected (%)')}
        </text>
        <text x="10" y={y(0.5)} textAnchor="middle" transform={`rotate(-90 10 ${y(0.5)})`} className="fill-ink-300 text-[10px]">
          {tr('Observado (%)', 'Observed (%)')}
        </text>
      </svg>
      <figcaption className={`mt-1.5 ${muted} ${small}`}>
        {title}. {tr('Sobre la diagonal = bien calibrado. Por debajo = σ subestimada (exceso de confianza); por encima = σ sobrestimada.', 'On the diagonal = well calibrated. Below = σ underestimated (overconfident); above = σ overestimated.')}
      </figcaption>
    </figure>
  )
}
