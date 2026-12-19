// Capa de acceso a la API real del backend.
//   VITE_API_URL -> base del backend (por defecto http://127.0.0.1:3000)
import { createMicroRestore } from './microrestore'

export const API_URL: string = import.meta.env.VITE_API_URL || 'http://127.0.0.1:3000'

export const api = createMicroRestore(API_URL)
export { pngSrc } from './microrestore'
