import type { Sample } from './microrestore'

export type InputMode = 'official' | 'file'

export type Source =
  | { kind: 'none' }
  | { kind: 'sample'; sample: Sample }
  | { kind: 'file'; file: File; name: string }

export type View = 'home' | 'viewer' | 'benchmark' | 'gallery'
export type Status = 'idle' | 'loading' | 'success' | 'error'
export type LoadState = 'loading' | 'ready' | 'error'
