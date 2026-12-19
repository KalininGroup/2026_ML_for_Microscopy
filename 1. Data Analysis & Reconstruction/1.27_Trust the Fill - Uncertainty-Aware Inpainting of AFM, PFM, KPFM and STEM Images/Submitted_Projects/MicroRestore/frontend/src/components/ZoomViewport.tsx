import { useEffect, useRef, type Dispatch, type KeyboardEvent, type PointerEvent, type SetStateAction } from 'react'
import { tr } from '../services/i18n'
import { RESET_VIEW, cssTransform, panBy, toMap, toViewport, zoomAt, type MapView, type Point } from '../services/view'

export type Tone = 'neutral' | 'cool' | 'hot'

// El color del marco dice de qué trata el mapa: frío = reconstrucción, cálido = incertidumbre o error.
const TONE: Record<Tone, { frame: string; corner: string }> = {
  neutral: { frame: 'border-ink-600', corner: 'border-ink-400' },
  cool: { frame: 'border-signal/50', corner: 'border-signal' },
  hot: { frame: 'border-heat-500/50', corner: 'border-heat-500' },
}

function Corners({ cls }: { cls: string }) {
  const base = `pointer-events-none absolute size-3 ${cls}`
  return (
    <>
      <span aria-hidden="true" className={`${base} top-1.5 left-1.5 border-t-2 border-l-2`} />
      <span aria-hidden="true" className={`${base} top-1.5 right-1.5 border-t-2 border-r-2`} />
      <span aria-hidden="true" className={`${base} bottom-1.5 left-1.5 border-b-2 border-l-2`} />
      <span aria-hidden="true" className={`${base} right-1.5 bottom-1.5 border-r-2 border-b-2`} />
    </>
  )
}

interface Props {
  src: string | null
  alt: string
  tone: Tone
  view: MapView
  hover: Point | null
  onView: Dispatch<SetStateAction<MapView>>
  onHover: (p: Point | null) => void
}

const STEP = 1.25
const PAN_KEY = 0.12

export default function ZoomViewport({ src, alt, tone, view, hover, onView, onHover }: Props) {
  const box = useRef<HTMLDivElement>(null)
  const drag = useRef<{ x: number; y: number } | null>(null)

  // La rueda se registra a mano: React la marca como pasiva y no permitiría evitar el scroll de la página.
  useEffect(() => {
    const el = box.current
    if (!el || !src) return
    function onWheel(e: WheelEvent) {
      if (!el || !(e.ctrlKey || e.metaKey)) return
      e.preventDefault()
      const r = el.getBoundingClientRect()
      const px = (e.clientX - r.left) / r.width
      const py = (e.clientY - r.top) / r.height
      const factor = Math.exp(-e.deltaY * 0.0025)
      onView((v) => zoomAt(v, v.k * factor, px, py))
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
  }, [src, onView])

  function local(e: PointerEvent) {
    const r = box.current!.getBoundingClientRect()
    return { px: (e.clientX - r.left) / r.width, py: (e.clientY - r.top) / r.height, w: r.width, h: r.height }
  }

  function down(e: PointerEvent<HTMLDivElement>) {
    if (e.button !== 0) return
    e.currentTarget.setPointerCapture(e.pointerId)
    drag.current = { x: e.clientX, y: e.clientY }
  }

  function move(e: PointerEvent<HTMLDivElement>) {
    const { px, py, w, h } = local(e)
    if (drag.current) {
      const dx = (e.clientX - drag.current.x) / w
      const dy = (e.clientY - drag.current.y) / h
      drag.current = { x: e.clientX, y: e.clientY }
      onView((v) => panBy(v, dx, dy))
    }
    const p = toMap(view, px, py)
    onHover({ x: Math.min(1, Math.max(0, p.x)), y: Math.min(1, Math.max(0, p.y)) })
  }

  function up(e: PointerEvent<HTMLDivElement>) {
    drag.current = null
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId)
  }

  function key(e: KeyboardEvent<HTMLDivElement>) {
    const moves: Record<string, [number, number]> = {
      ArrowLeft: [PAN_KEY, 0],
      ArrowRight: [-PAN_KEY, 0],
      ArrowUp: [0, PAN_KEY],
      ArrowDown: [0, -PAN_KEY],
    }
    if (e.key in moves) {
      e.preventDefault()
      const [dx, dy] = moves[e.key]
      onView((v) => panBy(v, dx, dy))
    } else if (e.key === '+' || e.key === '=') {
      e.preventDefault()
      onView((v) => zoomAt(v, v.k * STEP, 0.5, 0.5))
    } else if (e.key === '-') {
      e.preventDefault()
      onView((v) => zoomAt(v, v.k / STEP, 0.5, 0.5))
    } else if (e.key === '0') {
      e.preventDefault()
      onView(RESET_VIEW)
    }
  }

  const cross = hover ? toViewport(view, hover) : null
  const showCross = cross && cross.x >= 0 && cross.x <= 1 && cross.y >= 0 && cross.y <= 1

  if (!src) {
    return (
      <div className={`relative grid aspect-square place-items-center overflow-hidden rounded-lg border bg-ink-950 ${TONE[tone].frame}`}>
        <div className="p-5 text-center text-sm text-ink-300">Sin imagen original: no se puede calcular el error real.</div>
        <Corners cls={TONE[tone].corner} />
      </div>
    )
  }

  return (
    <div
      ref={box}
      role="group"
      tabIndex={0}
      aria-label={`${alt}. ${tr('Flechas para mover, más y menos para el zoom, cero para restablecer.', 'Arrow keys to pan, plus and minus to zoom, zero to reset.')}`}
      onPointerDown={down}
      onPointerMove={move}
      onPointerUp={up}
      onPointerCancel={up}
      onPointerLeave={() => onHover(null)}
      onDoubleClick={() => onView(RESET_VIEW)}
      onKeyDown={key}
      style={{ touchAction: view.k > 1 ? 'none' : 'pan-y' }}
      className={`relative aspect-square touch-none overflow-hidden rounded-lg border bg-ink-950 outline-none focus-visible:ring-2 focus-visible:ring-signal ${
        view.k > 1 ? 'cursor-grab active:cursor-grabbing' : 'cursor-crosshair'
      } ${TONE[tone].frame}`}
    >
      <img
        src={src}
        alt={alt}
        width="256"
        height="256"
        draggable={false}
        style={{ transform: cssTransform(view), transformOrigin: '0 0' }}
        className="block size-full select-none [image-rendering:pixelated]"
      />
      {showCross && (
        <>
          <div aria-hidden="true" className="pointer-events-none absolute inset-y-0 w-px bg-white/70" style={{ left: `${cross.x * 100}%` }} />
          <div aria-hidden="true" className="pointer-events-none absolute inset-x-0 h-px bg-white/70" style={{ top: `${cross.y * 100}%` }} />
        </>
      )}
      <Corners cls={TONE[tone].corner} />
    </div>
  )
}
