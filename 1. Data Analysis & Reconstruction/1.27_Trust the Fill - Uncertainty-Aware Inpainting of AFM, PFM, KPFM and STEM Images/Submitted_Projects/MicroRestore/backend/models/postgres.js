// BYTEA viaja en base64 entre PostgreSQL y el controlador HTTP de Neon.
// Los valores en ${...} de las plantillas sql se enlazan como parámetros.
const bytes = buffer => buffer.toString('base64');

function record(row, columns = []) {
  if (!row) return null;
  const result = { ...row, createdAt: new Date(row.createdAt).toISOString() };
  if (result.seed != null) result.seed = Number(result.seed);
  for (const key of columns) result[key] = Buffer.from(row[key], 'base64');
  return result;
}

export function postgresStore(sql) {
  return {
    async health() {
      // Verifica que el esquema esté instalado además de la conexión.
      await sql`SELECT i.id, m.id, r.id, t.reconstruction_id
          FROM images i
          JOIN masks m ON m.image_id = i.id
          JOIN reconstructions r ON r.mask_id = m.id
          JOIN metrics t ON t.reconstruction_id = r.id
          LIMIT 0`;
      return 'neon';
    },

    async saveImage({ id, name, source, createdAt, pixels }) {
      await sql`INSERT INTO images (id, name, source, created_at, pixels)
                VALUES (${id}, ${name}, ${source}, ${createdAt}, decode(${bytes(pixels)}, 'base64'))`;
    },

    async getImage(id) {
      const [row] = await sql`SELECT id, name, source, created_at AS "createdAt",
                                     encode(pixels, 'base64') AS pixels
                               FROM images WHERE id = ${id}`;
      return record(row, ['pixels']);
    },

    async listImages() {
      const rows = await sql`SELECT id, name, source, created_at AS "createdAt"
                             FROM images ORDER BY created_at DESC, id DESC LIMIT 30`;
      return rows.map(row => record(row));
    },

    async deleteImage(id) {
      const rows = await sql`DELETE FROM images WHERE id = ${id} RETURNING id`;
      return rows.length === 1;
    },

    async saveMask({ id, imageId, type, fraction, seed, createdAt, mask }) {
      await sql`INSERT INTO masks (id, image_id, type, fraction, seed, created_at, mask)
                VALUES (${id}, ${imageId}, ${type}, ${fraction}, ${seed}, ${createdAt},
                        decode(${bytes(mask)}, 'base64'))`;
    },

    async getMask(id) {
      const [row] = await sql`SELECT id, image_id AS "imageId", type, fraction, seed,
                                     created_at AS "createdAt", encode(mask, 'base64') AS mask
                               FROM masks WHERE id = ${id}`;
      return record(row, ['mask']);
    },

    async saveRun({ id, imageId, maskId, method, createdAt, mean, sigma, metrics }) {
      // Una sola sentencia guarda la reconstrucción y sus métricas de forma atómica.
      await sql`WITH saved AS (
                  INSERT INTO reconstructions (id, image_id, mask_id, method, created_at, mean, sigma)
                  VALUES (${id}, ${imageId}, ${maskId}, ${method}, ${createdAt},
                          decode(${bytes(mean)}, 'base64'), decode(${bytes(sigma)}, 'base64'))
                  RETURNING id
                )
                INSERT INTO metrics (reconstruction_id, data)
                SELECT id, ${JSON.stringify(metrics)}::jsonb FROM saved`;
    },

    async getRun(id) {
      const [row] = await sql`SELECT r.id, r.image_id AS "imageId", r.mask_id AS "maskId",
                                     r.method, r.created_at AS "createdAt", t.data AS metrics,
                                     encode(r.mean, 'base64') AS mean, encode(r.sigma, 'base64') AS sigma
                               FROM reconstructions r JOIN metrics t ON t.reconstruction_id = r.id
                               WHERE r.id = ${id}`;
      return record(row, ['mean', 'sigma']);
    },

    async listRuns() {
      const rows = await sql`SELECT r.id, r.image_id AS "imageId", r.mask_id AS "maskId",
                                    r.method, r.created_at AS "createdAt", t.data AS metrics
                              FROM reconstructions r JOIN metrics t ON t.reconstruction_id = r.id
                              ORDER BY r.created_at DESC, r.id DESC LIMIT 30`;
      return rows.map(row => record(row));
    },
  };
}
