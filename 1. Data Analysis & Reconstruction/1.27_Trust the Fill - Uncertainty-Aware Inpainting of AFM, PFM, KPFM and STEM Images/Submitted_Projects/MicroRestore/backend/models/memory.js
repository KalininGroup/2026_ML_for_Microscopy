// Solo para la demostración local. Se pierde al cerrar el servidor.
function copy(row) {
  if (!row) return null;
  const result = { ...row };
  for (const key of ['pixels', 'mask', 'mean', 'sigma']) {
    if (row[key]) result[key] = Buffer.from(row[key]);
  }
  if (row.metrics) result.metrics = structuredClone(row.metrics);
  return result;
}

function list(table) {
  return [...table.values()]
    .sort((a, b) => b.createdAt.localeCompare(a.createdAt) || b.id.localeCompare(a.id))
    .slice(0, 30)
    .map(({ pixels, mean, sigma, ...metadata }) => copy(metadata));
}

function checkId(table, id) {
  if (table.has(id)) throw new Error('El identificador ya está registrado.');
}

function checkBinary(value, size) {
  if (!Buffer.isBuffer(value) || value.length !== size) {
    throw new Error('La matriz no tiene el tamaño esperado.');
  }
}

export function memoryStore() {
  const images = new Map();
  const masks = new Map();
  const runs = new Map();

  function removeMask(id) {
    for (const run of runs.values()) if (run.maskId === id) runs.delete(run.id);
    masks.delete(id);
  }

  function removeImage(id) {
    for (const mask of masks.values()) if (mask.imageId === id) removeMask(mask.id);
    return images.delete(id);
  }

  return {
    async health() { return 'memory'; },

    async saveImage(row) {
      checkId(images, row.id);
      checkBinary(row.pixels, 524288);
      images.set(row.id, copy(row));
      if (images.size > 30) removeImage(images.keys().next().value);
    },
    async getImage(id) { return copy(images.get(id)); },
    async listImages() { return list(images); },
    async deleteImage(id) { return removeImage(id); },

    async saveMask(row) {
      checkId(masks, row.id);
      checkBinary(row.mask, 65536);
      if (!images.has(row.imageId)) throw new Error('La imagen no existe.');
      if (!(row.fraction > 0 && row.fraction < 1)) throw new Error('Fracción de máscara inválida.');
      masks.set(row.id, copy(row));
      if (masks.size > 60) removeMask(masks.keys().next().value);
    },
    async getMask(id) { return copy(masks.get(id)); },

    async saveRun(row) {
      checkId(runs, row.id);
      checkBinary(row.mean, 524288);
      checkBinary(row.sigma, 524288);
      if (!images.has(row.imageId) || masks.get(row.maskId)?.imageId !== row.imageId) {
        throw new Error('La máscara no pertenece a la imagen seleccionada.');
      }
      if (!row.metrics || typeof row.metrics !== 'object' || Array.isArray(row.metrics)) {
        throw new Error('Se esperaba un objeto con las métricas.');
      }
      runs.set(row.id, copy(row));
      if (runs.size > 30) runs.delete(runs.keys().next().value);
    },
    async getRun(id) { return copy(runs.get(id)); },
    async listRuns() { return list(runs); },
  };
}
