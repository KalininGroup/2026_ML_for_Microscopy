// El resto de la API usa estas mismas funciones en desarrollo y en Neon.
import { getSql } from '../config/database.js';
import { memoryStore } from './memory.js';
import { postgresStore } from './postgres.js';

const local = memoryStore();
async function store() {
  const sql = await getSql();
  return sql ? postgresStore(sql) : local;
}

export async function health() { return (await store()).health(); }
export async function saveImage(image) { return (await store()).saveImage(image); }
export async function getImage(id) { return (await store()).getImage(id); }
export async function listImages() { return (await store()).listImages(); }
export async function deleteImage(id) { return (await store()).deleteImage(id); }
export async function saveMask(mask) { return (await store()).saveMask(mask); }
export async function getMask(id) { return (await store()).getMask(id); }
export async function saveRun(run) { return (await store()).saveRun(run); }
export async function getRun(id) { return (await store()).getRun(id); }
export async function listRuns() { return (await store()).listRuns(); }
