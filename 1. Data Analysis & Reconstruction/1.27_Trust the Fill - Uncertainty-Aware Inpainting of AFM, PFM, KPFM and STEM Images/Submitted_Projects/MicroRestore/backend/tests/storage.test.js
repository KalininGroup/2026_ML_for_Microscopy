import { test } from 'node:test';
import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import * as storage from '../models/index.js';
import { memoryStore } from '../models/memory.js';

// Aislar las pruebas incluso si la terminal tiene credenciales de producción.
for (const key of ['DATABASE_URL', 'VERCEL', 'VERCEL_ENV', 'NODE_ENV']) delete process.env[key];

const image = {
  id: randomUUID(), name: 'Medición A', source: 'upload',
  createdAt: new Date(1000).toISOString(), pixels: Buffer.alloc(524288, 7),
};
const mask = {
  id: randomUUID(), imageId: image.id, type: 'random_lines', fraction: 0.25,
  seed: 42, createdAt: new Date(2000).toISOString(), mask: Buffer.alloc(65536),
};
mask.mask.fill(1, 0, 16384);
const run = {
  id: randomUUID(), imageId: image.id, maskId: mask.id, method: 'local',
  createdAt: new Date(3000).toISOString(), metrics: { mae: 0.06, psnrDb: null },
  mean: Buffer.alloc(524288, 4), sigma: Buffer.alloc(524288, 8),
};

test('Conserva los binarios, lista solo metadatos y borra en cascada', async () => {
  assert.equal(await storage.health(), 'memory');
  await storage.saveImage(image);
  await storage.saveMask(mask);
  await storage.saveRun(run);
  const { pixels, ...info } = image;
  const { mean, sigma, ...stats } = run;
  assert.deepEqual(await storage.listImages(), [info]);
  assert.deepEqual(await storage.listRuns(), [stats]);
  assert.deepEqual(await storage.getImage(image.id), image);
  assert.deepEqual(await storage.getMask(mask.id), mask);
  assert.deepEqual(await storage.getRun(run.id), run);
  const draft = await storage.getRun(run.id);
  draft.mean[0] = 234;
  draft.metrics.mae = 1000;
  assert.deepEqual(await storage.getRun(run.id), run);
  assert.equal(await storage.deleteImage(image.id), true);
  assert.equal(await storage.deleteImage(image.id), false);
  assert.equal(await storage.getImage(image.id), null);
  assert.equal(await storage.getMask(mask.id), null);
  assert.equal(await storage.getRun(run.id), null);
  assert.deepEqual(await storage.listRuns(), []);
});

test('Rechaza máscaras cruzadas y no escribe resultados parciales', async () => {
  const db = memoryStore();
  const other = { ...image, id: randomUUID() };
  await db.saveImage(image);
  await db.saveImage(other);
  await db.saveMask(mask);
  await assert.rejects(db.saveRun({ ...run, imageId: other.id }));
  await assert.rejects(db.saveRun({ ...run, metrics: null }));
  await assert.rejects(db.saveRun({ ...run, mean: Buffer.alloc(1) }));
  assert.deepEqual(await db.listRuns(), []);
});

test('El almacenamiento temporal mantiene como máximo 30 imágenes y ordena por fecha', async () => {
  const db = memoryStore();
  await db.saveImage(image);
  await db.saveMask(mask);
  await db.saveRun(run);
  for (let i = 0; i < 30; i++) {
    await db.saveImage({ ...image, id: randomUUID(), name: String(i),
      createdAt: new Date(4000 + i).toISOString() });
  }
  const items = await db.listImages();
  assert.equal(items.length, 30);
  assert.equal(items[0].name, '29');
  assert.equal(await db.getImage(image.id), null);
  assert.equal(await db.getMask(mask.id), null);
  assert.equal(await db.getRun(run.id), null);
});

test('En Vercel y producción, exige DATABASE_URL', async () => {
  for (const [key, value] of [['VERCEL', '1'], ['NODE_ENV', 'production']]) {
    process.env[key] = value;
    try {
      await assert.rejects(storage.health(), { code: 'DATABASE_NOT_CONFIGURED', status: 503 });
    } finally {
      delete process.env[key];
    }
  }
});
