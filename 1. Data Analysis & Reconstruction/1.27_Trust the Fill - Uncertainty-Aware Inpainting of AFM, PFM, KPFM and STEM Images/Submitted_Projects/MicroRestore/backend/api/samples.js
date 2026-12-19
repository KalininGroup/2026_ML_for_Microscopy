import { endpoint } from '../utils/response.js'
import { requireValue } from '../utils/errorHandler.js'
import { catalog } from '../services/catalog.js'
import { TYPES } from '../algorithms/masks.js'

function samples(_req, query) {
  const collections = query.getAll('collection')
  requireValue(!collections.length || (collections.length === 1 && collections[0] === 'official'),
    'El catálogo disponible es el del reto 1.27. Usa /api/samples.')
  return Response.json({ ...catalog(), width: 256, height: 256, mask_types: TYPES })
}

export default endpoint({ GET: samples }, { frontend: true })
