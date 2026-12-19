// Hay un único catálogo. La interfaz y las consultas por ID leen la misma fuente.
export { officialCatalog as catalog, loadOfficialSample as loadSample } from './official.js'
export const MODALITIES = Object.freeze(['afm_height', 'pfm_amplitude', 'topography', 'kpfm', 'haadf_stem'])
