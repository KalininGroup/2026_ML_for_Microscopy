import { useEffect, useRef } from 'react'
import { tr } from '../services/i18n'

// Campo de píxeles que cuenta la idea del proyecto: hay zonas sin medir, se reconstruyen
// (tono frío) y cada píxel recuperado lleva su incertidumbre (tono cálido, más fuerte cuanto
// más lejos del dato real). Es lo único que se anima solo en toda la interfaz.
const COLS = 64
const ROWS = 26
const CYCLE = 10 // segundos por ciclo

const HEAT: Array<[number, number, number]> = [
  [42, 10, 74],
  [181, 23, 158],
  [255, 106, 43],
  [255, 214, 10],
]

function heat(t: number): string {
  const x = Math.max(0, Math.min(0.999, t)) * (HEAT.length - 1)
  const i = Math.floor(x)
  const f = x - i
  const [a, b] = [HEAT[i], HEAT[i + 1]]
  return `${Math.round(a[0] + (b[0] - a[0]) * f)},${Math.round(a[1] + (b[1] - a[1]) * f)},${Math.round(a[2] + (b[2] - a[2]) * f)}`
}

function buildMask() {
  const missing = new Uint8Array(COLS * ROWS)
  const set = (x: number, y: number) => {
    if (x >= 0 && x < COLS && y >= 0 && y < ROWS) missing[y * COLS + x] = 1
  }
  for (let x = 0; x < COLS; x++) {
    set(x, 6)
    set(x, 7)
    set(x, 19)
  }
  for (let y = 0; y < ROWS; y++) for (let x = 0; x < COLS; x++) if ((x - 46) ** 2 + (y - 13) ** 2 <= 31) set(x, y)
  for (const [cx, cy] of [[10, 13], [18, 3], [27, 23], [34, 12], [57, 22]]) {
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) set(cx + dx, cy + dy)
  }
  // Distancia (en celdas) al dato medido más cercano: da la forma de la incertidumbre.
  const dist = new Float32Array(COLS * ROWS)
  let max = 1
  for (let y = 0; y < ROWS; y++) {
    for (let x = 0; x < COLS; x++) {
      if (!missing[y * COLS + x]) continue
      let best = 9
      for (let dy = -8; dy <= 8; dy++) {
        for (let dx = -8; dx <= 8; dx++) {
          const nx = x + dx
          const ny = y + dy
          if (nx < 0 || ny < 0 || nx >= COLS || ny >= ROWS || missing[ny * COLS + nx]) continue
          best = Math.min(best, Math.hypot(dx, dy))
        }
      }
      dist[y * COLS + x] = best
      max = Math.max(max, best)
    }
  }
  for (let i = 0; i < dist.length; i++) dist[i] /= max
  return { missing, dist }
}

function field(x: number, y: number, t: number): number {
  const v = 0.5 + 0.28 * Math.sin(x * 0.2 + t * 0.4) + 0.2 * Math.sin(y * 0.36 - x * 0.08) + 0.12 * Math.sin((x + y) * 0.13 - t * 0.2)
  return Math.max(0, Math.min(1, v))
}

export default function FieldCanvas({ className = '' }: { className?: string }) {
  const ref = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = ref.current
    const ctx = canvas?.getContext('2d')
    if (!canvas || !ctx) return
    const { missing, dist } = buildMask()
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    let raf = 0
    let w = 0
    let h = 0

    function resize() {
      if (!canvas || !ctx) return
      const dpr = Math.min(window.devicePixelRatio || 1, 2)
      w = canvas.clientWidth
      h = canvas.clientHeight
      canvas.width = Math.round(w * dpr)
      canvas.height = Math.round(h * dpr)
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    }

    function draw(seconds: number, phase: number) {
      if (!ctx) return
      ctx.clearRect(0, 0, w, h)
      const cw = w / COLS
      const ch = h / ROWS
      // La reconstrucción avanza de izquierda a derecha entre el 20 % y el 70 % del ciclo.
      const sweep = Math.max(0, Math.min(1, (phase - 0.2) / 0.5)) * (COLS + 6)
      for (let y = 0; y < ROWS; y++) {
        for (let x = 0; x < COLS; x++) {
          const i = y * COLS + x
          const v = field(x, y, seconds)
          const px = x * cw + 0.5
          const py = y * ch + 0.5
          if (!missing[i]) {
            ctx.fillStyle = `rgba(24,212,255,${0.08 + 0.5 * v})`
          } else if (x > sweep) {
            ctx.fillStyle = 'rgba(255,255,255,0.025)'
          } else {
            ctx.fillStyle = `rgba(24,212,255,${0.06 + 0.4 * v})`
            ctx.fillRect(px, py, cw - 1, ch - 1)
            ctx.fillStyle = `rgba(${heat(dist[i])},${0.28 + 0.6 * dist[i]})`
          }
          ctx.fillRect(px, py, cw - 1, ch - 1)
        }
      }
    }

    resize()
    const observer = new ResizeObserver(() => {
      resize()
      if (reduce) draw(0, 0.85)
    })
    observer.observe(canvas)

    if (reduce) {
      draw(0, 0.85)
    } else {
      const start = performance.now()
      const tick = (now: number) => {
        const s = (now - start) / 1000
        draw(s, (s % CYCLE) / CYCLE)
        raf = requestAnimationFrame(tick)
      }
      raf = requestAnimationFrame(tick)
    }
    return () => {
      cancelAnimationFrame(raf)
      observer.disconnect()
    }
  }, [])

  return <canvas ref={ref} role="img" aria-label={tr('Animación: zonas sin medir que se reconstruyen y quedan marcadas con su incertidumbre', 'Animation: unmeasured areas being reconstructed and marked with their uncertainty')} className={className} />
}
