import { ApiError, requireValue } from './errorHandler.js';

export const MAX_BODY = 3 * 1024 * 1024;
// Se admite el encabezado de un formulario además de los 3 MiB de archivos.
export const MAX_MULTIPART = MAX_BODY + 64 * 1024;
export function uuid(value) {
  requireValue(typeof value === 'string' && /^[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}$/i.test(value), 'Se necesita un identificador UUID válido.');
  return value.toLowerCase();
}
export async function readBytes(request, limit=MAX_BODY) {
  requireValue(!(Number(request.headers.get('content-length')) > limit), 'Máximo 3 MiB por solicitud.', 413);
  const buffers = [];
  let size = 0;
  if (request.body) for await (const chunk of request.body) {
    size += chunk.length;
    requireValue(size <= limit, 'Máximo 3 MiB por solicitud.', 413);
    buffers.push(chunk);
  }
  requireValue(size > 0, 'El cuerpo está vacío.');
  return Buffer.concat(buffers);
}
export const mimeType = request => (request.headers.get('content-type') || '').split(';')[0].trim().toLowerCase();
export async function readJson(request) {
  requireValue(mimeType(request) === 'application/json', 'Usa Content-Type application/json.', 415);
  const bytes = await readBytes(request);
  let json;
  try { json = JSON.parse(bytes.toString('utf8')); }
  catch { throw new ApiError(400,'JSON inválido.'); }
  requireValue(json && typeof json === 'object' && !Array.isArray(json),'Se esperaba un objeto JSON.');
  return json;
}
export function decode64(data) {
  requireValue(typeof data === 'string' && data.length > 0 && data.length % 4 === 0 && /^[A-Za-z0-9+/]+={0,2}$/.test(data), 'Usa base64 sin el prefijo data ni saltos de línea.');
  return Buffer.from(data,'base64');
}
export function fileName(value) {
  if (!value) return 'imagen';
  requireValue(typeof value === 'string', 'Nombre de archivo inválido.');
  let name;
  try { name = decodeURIComponent(value); } catch { name = value; }
  return name.split(/[\\/]/).pop().replace(/[\x00-\x1F\x7F]/g,'').trim().slice(0,120) || 'imagen';
}
