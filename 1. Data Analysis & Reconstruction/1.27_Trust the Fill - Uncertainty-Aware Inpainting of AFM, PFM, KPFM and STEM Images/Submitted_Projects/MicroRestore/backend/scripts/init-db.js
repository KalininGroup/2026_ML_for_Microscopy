import { readFile } from 'node:fs/promises';
import { getSql } from '../config/database.js';

try {
  const sql = await getSql();
  if (!sql) throw new Error();
  const schema = await readFile(new URL('../database/schema.sql', import.meta.url), 'utf8');
  // El esquema incluido consta únicamente de sentencias SQL simples.
  const statements = schema.split(';').map(s => s.trim()).filter(Boolean);
  await sql.transaction(statements.map(statement => sql.query(statement)));
  console.log('Tablas de MicroRestore preparadas en Neon.');
} catch (err) {
  console.error('No se inicializó la base. Comprueba DATABASE_URL, permisos y conexión. También puedes ejecutar database/schema.sql en Neon SQL Editor.');
  if (/^[0-9A-Z]{5}$/.test(err.code ?? '')) console.error('Código PostgreSQL', err.code);
  process.exitCode = 1;
}
