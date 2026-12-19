// Genera los ejemplos (entrada, media y σ) que muestra la pestaña Dashboard del benchmark.
// Usa el mismo método que el visor (structured). Uso: npm run dashboard:images
import { mkdirSync, writeFileSync } from 'node:fs';
import { predict } from '../services/predict.js';

// id de muestra → nombre de archivo. Los nombres los usa frontend/src/components/Dashboard.tsx.
export const EXAMPLES = {
  afm_height_0001: 'random-lines',   // caso fácil: líneas aleatorias
  stem_0002: 'stem-region',          // red atómica con región grande
  stem_0005: 'stem-cutoff',          // barrido interrumpido sobre la red atómica
  topography_0005: 'topo-cutoff'     // barrido interrumpido en granos: el límite real
};

const out = new URL('../../frontend/public/dashboard/', import.meta.url);
mkdirSync(out, { recursive: true });
const summary = {};
for (const [id, name] of Object.entries(EXAMPLES)) {
  const result = await predict({ sample_id: id, method: 'structured' });
  for (const [map, suffix] of [['masked_image', 'input'], ['mean_image', 'mean'], ['std_image', 'sigma']])
    writeFileSync(new URL(`${name}-${suffix}.png`, out), Buffer.from(result[map], 'base64'));
  summary[name] = { id, modality: result.modality, mask_kind: result.mask_kind, strategy: result.strategy,
    missing_fraction: result.missing_fraction, reliability: result.reliability };
  console.log(name, id, JSON.stringify(result.strategy));
}
writeFileSync(new URL('examples.json', out), JSON.stringify(summary, null, 2) + '\n');
