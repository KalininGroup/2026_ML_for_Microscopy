// Vista compartida de los mapas. Todo en fracciones del visor (0 a 1), así vale igual
// para los cinco mapas aunque midan distinto en pantalla.
//   punto del mapa (cx, cy) -> posición en el visor: (tx + cx·k, ty + cy·k)
export interface MapView {
  k: number
  tx: number
  ty: number
}

export interface Point {
  x: number
  y: number
}

export const MIN_K = 1
export const MAX_K = 16
export const RESET_VIEW: MapView = { k: 1, tx: 0, ty: 0 }

const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v))

// Mantiene el mapa cubriendo todo el visor: nunca se ve el fondo vacío.
export function constrain(v: MapView): MapView {
  const k = clamp(v.k, MIN_K, MAX_K)
  return { k, tx: clamp(v.tx, 1 - k, 0), ty: clamp(v.ty, 1 - k, 0) }
}

// Cambia el zoom dejando fijo el punto (px, py) del visor.
export function zoomAt(v: MapView, k2: number, px: number, py: number): MapView {
  const k = clamp(k2, MIN_K, MAX_K)
  const cx = (px - v.tx) / v.k
  const cy = (py - v.ty) / v.k
  return constrain({ k, tx: px - cx * k, ty: py - cy * k })
}

export function panBy(v: MapView, dx: number, dy: number): MapView {
  return constrain({ ...v, tx: v.tx + dx, ty: v.ty + dy })
}

// Punto del visor -> punto del mapa (0 a 1).
export function toMap(v: MapView, px: number, py: number): Point {
  return { x: (px - v.tx) / v.k, y: (py - v.ty) / v.k }
}

// Punto del mapa -> punto del visor.
export function toViewport(v: MapView, p: Point): Point {
  return { x: v.tx + p.x * v.k, y: v.ty + p.y * v.k }
}

export function cssTransform(v: MapView): string {
  return `translate(${v.tx * 100}%, ${v.ty * 100}%) scale(${v.k})`
}
