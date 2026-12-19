import { useEffect, useMemo, useRef, useState } from 'react'
import { missingSigmas, thresholdFor, toUnits, trustStats, type Matrix } from '../services/trust'
import { muted, small, statBox, statGrid, statLabel, statValue, focusRing, fieldLabel } from './ui'
import { tr } from '../services/i18n'

const SIZE = 256

function fmt(v: number | null): string {
  if (v === null || !Number.isFinite(v)) return '—'
  return Math.abs(v) >= 100 || (v !== 0 && Math.abs(v) < 0.001) ? v.toExponential(2) : v.toFixed(4)
}

// Dibuja la reconstrucción en gris. Los huecos poco fiables se resaltan o se ocultan.
function draw(canvas: HTMLCanvasElement, matrix: Matrix, threshold: number, hide: boolean) {
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  const img = ctx.createImageData(SIZE, SIZE)
  const { mean_image: mean, std_image: std, mask_image: mask, scales } = matrix
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      const i = (y * SIZE + x) * 4
      const g = Math.round(mean[y][x] * 255)
      let r = g
      let gr = g
      let b = g
      if (mask[y][x] > 0.5 && toUnits(std[y][x], scales.std_image) > threshold) {
        if (hide) {
          r = gr = b = 12
        } else {
          r = Math.round(g * 0.35 + 255 * 0.65)
          gr = Math.round(g * 0.35 + 106 * 0.65)
          b = Math.round(g * 0.35 + 43 * 0.65)
        }
      }
      img.data[i] = r
      img.data[i + 1] = gr
      img.data[i + 2] = b
      img.data[i + 3] = 255
    }
  }
  ctx.putImageData(img, 0, 0)
}

export default function TrustFilter({ matrix }: { matrix: Matrix }) {
  const [keep, setKeep] = useState(80)
  const [hide, setHide] = useState(false)
  const canvasRef = useRef<HTMLCanvasElement>(null)

  const sigmas = useMemo(() => missingSigmas(matrix), [matrix])
  const threshold = useMemo(() => thresholdFor(sigmas, keep), [sigmas, keep])
  const stats = useMemo(() => trustStats(matrix, threshold), [matrix, threshold])

  useEffect(() => {
    if (canvasRef.current) draw(canvasRef.current, matrix, threshold, hide)
  }, [matrix, threshold, hide])

  const comparable = stats.meanErrorTrusted !== null && stats.meanErrorRejected !== null

  return (
    <section aria-label={tr('Filtro de confianza', 'Trust filter')}>
      <p className={`${muted} ${small}`}>
        {tr('Destaca los huecos con mayor incertidumbre (σ) en esta imagen. El porcentaje selecciona píxeles según su σ.', 'Highlights the gaps with the highest uncertainty (σ) in this image. The percentage selects pixels by their σ.')}
      </p>

      <div className="mt-3 grid gap-4 md:grid-cols-[256px_1fr]">
        <div>
          <canvas
            ref={canvasRef}
            width={SIZE}
            height={SIZE}
            role="img"
            aria-label={tr('Reconstrucción con huecos poco fiables marcados', 'Reconstruction with unreliable gaps marked')}
            className="block size-64 rounded-lg border border-signal/50 bg-ink-950 [image-rendering:pixelated]"
          />
          <p className={`mt-1 ${muted} ${small}`}>
            {hide ? tr('Oscuro', 'Dark') : tr('Naranja', 'Orange')} {tr('= hueco con σ por encima del umbral. Los píxeles medidos no se tocan.', '= gap with σ above the threshold. Measured pixels are left untouched.')}
          </p>
        </div>

        <div className="flex flex-col gap-2.5">
          <label className={fieldLabel} htmlFor="keep">
            {tr('Conservar el', 'Keep the')} <strong>{keep} %</strong> {tr('de los huecos con menor σ', 'of gaps with the lowest σ')}
          </label>
          <input
            id="keep"
            type="range"
            min="0"
            max="100"
            value={keep}
            className={`accent-signal ${focusRing}`}
            onChange={(e) => setKeep(Number(e.target.value))}
          />
          <label className={small}>
            <input type="checkbox" checked={hide} className="mr-1 accent-signal" onChange={(e) => setHide(e.target.checked)} />
            {tr('Ocultar en vez de resaltar', 'Hide instead of highlight')}
          </label>

          <dl className={statGrid}>
            <div className={statBox}>
              <dt className={statLabel}>{tr('Umbral de σ', 'σ threshold')}</dt>
              <dd className={statValue}>{Number.isFinite(threshold) ? fmt(threshold) : keep >= 100 ? tr('sin límite', 'no limit') : tr('ninguno', 'none')}</dd>
            </div>
            <div className={statBox}>
              <dt className={statLabel}>{tr('Huecos bajo el umbral', 'Gaps below the threshold')}</dt>
              <dd className={statValue}>
                {stats.trusted} {tr('de', 'of')} {stats.missing} ({(stats.trustedFraction * 100).toFixed(0)} %)
              </dd>
            </div>
            {matrix.has_ground_truth && (stats.meanErrorTrusted !== null || stats.meanErrorRejected !== null) && (
              <>
                <div className={statBox}>
                  <dt className={statLabel}>{tr('Error medio, zona confiable', 'Mean error, trusted area')}</dt>
                  <dd className={statValue}>{fmt(stats.meanErrorTrusted)}</dd>
                </div>
                <div className={statBox}>
                  <dt className={statLabel}>{tr('Error medio, zona descartada', 'Mean error, rejected area')}</dt>
                  <dd className={statValue}>{fmt(stats.meanErrorRejected)}</dd>
                </div>
              </>
            )}
          </dl>
          {matrix.has_ground_truth && comparable && (
            <p className={small}>
              {stats.meanErrorRejected! > stats.meanErrorTrusted!
                ? tr('La zona descartada tiene más error: σ está señalando dónde falla la reconstrucción.', 'The rejected area has more error: σ is pointing to where the reconstruction fails.')
                : tr('La zona descartada no tiene más error que la confiable: en esta imagen σ no distingue bien las zonas difíciles.', 'The rejected area has no more error than the trusted one: in this image σ does not separate the hard areas well.')}
            </p>
          )}
        </div>
      </div>
    </section>
  )
}
