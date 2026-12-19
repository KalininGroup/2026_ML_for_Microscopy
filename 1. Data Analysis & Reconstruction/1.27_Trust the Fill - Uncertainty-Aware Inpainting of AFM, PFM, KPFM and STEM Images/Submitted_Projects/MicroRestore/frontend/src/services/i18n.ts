import { useSyncExternalStore } from 'react'

export type Lang = 'en' | 'es'

const KEY = 'microrestore-lang'
const listeners = new Set<() => void>()

function initial(): Lang {
  try {
    return localStorage.getItem(KEY) === 'es' ? 'es' : 'en'
  } catch {
    return 'en'
  }
}

let current: Lang = initial()

export function getLang(): Lang {
  return current
}

export function setLang(next: Lang) {
  if (next === current) return
  current = next
  try {
    localStorage.setItem(KEY, next)
  } catch {
    /* sin almacenamiento: el idioma solo dura la sesión */
  }
  document.documentElement.lang = next
  listeners.forEach((l) => l())
}

// Texto en el idioma activo. Funciona también fuera de React; los componentes se actualizan porque
// App se suscribe con useLang() y vuelve a renderizar todo el árbol.
export function tr(es: string, en: string): string {
  return current === 'es' ? es : en
}

// Configuración regional para números y fechas.
export const locale = () => (current === 'es' ? 'es' : 'en-US')

export function useLang(): Lang {
  return useSyncExternalStore(
    (cb) => {
      listeners.add(cb)
      return () => listeners.delete(cb)
    },
    () => current,
  )
}
