import type { Prediction } from '../services/microrestore'
import { MASK_LABELS } from '../services/labels'
import { buildWarnings } from '../services/warnings'
import Alert from './Alert'
import { tr } from '../services/i18n'
import { small } from './ui'

const METHOD_LABELS: Record<string, string> = {
  get local() { return tr('interpolación local con σ calibrada', 'local interpolation with calibrated σ') },
  get structured() { return tr('estructura (AR / Fourier) con σ calibrada', 'structure-based (AR / Fourier) with calibrated σ') },
  get hybrid() { return tr('híbrido con Gemini', 'hybrid with Gemini') },
}

export default function TrustPanel({ result }: { result: Prediction }) {
  const warnings = buildWarnings(result)
  return (
    <section aria-label={tr('Confianza y advertencias', 'Confidence and warnings')}>
      <p className={`${small} text-ink-200`}>
        {tr('Método', 'Method')}:{' '}
        <strong>
          {result.method === 'local' && !result.calibrated ? tr('interpolación local con σ heurística', 'local interpolation with heuristic σ') : (METHOD_LABELS[result.method] ?? result.method)}
        </strong>
        {' · '}{tr('Faltante', 'Missing')}: <strong>{(result.missing_fraction * 100).toFixed(1)} %</strong>
        {' · '}{tr('Máscara', 'Mask')}: <strong>{result.mask_type === 'custom' ? tr('Propia', 'Custom') : MASK_LABELS[result.mask_type]}</strong>
        {result.mask_kind && <code className="ml-1 text-signal">({result.mask_kind})</code>}
      </p>
      <ul className="mt-3 flex list-none flex-col gap-2 p-0">
        {warnings.map((w, i) => (
          <li key={i}>
            <Alert level={w.level}>{w.text}</Alert>
          </li>
        ))}
      </ul>
    </section>
  )
}
