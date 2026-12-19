import { timingSafeEqual } from 'node:crypto';
import { errorResponse, requireValue } from './errorHandler.js';

export function authorize(req, forceToken=false) {
  const token = process.env.API_TOKEN?.trim();
  const deployed = !!process.env.VERCEL || !!process.env.VERCEL_ENV || process.env.NODE_ENV === 'production';
  if (deployed || forceToken) requireValue(token && token.length >= 32, 'Configura un API_TOKEN de al menos 32 caracteres en el servidor.', 503);
  if (!token) return;
  const given = Buffer.from(req.headers.get('authorization') || '');
  const expected = Buffer.from('Bearer ' + token);
  requireValue(given.length === expected.length && timingSafeEqual(given, expected), 'Falta un token de acceso válido.',401);
}

// Mismos handlers para Node local y las funciones de Vercel.
export function endpoint(handlers, {publicRead=false,frontend=false}={}) {
  return {async fetch(req) {
    const url = new URL(req.url);
    const origin = req.headers.get('origin');
    // En desarrollo admite clientes locales para las tres rutas de análisis.
    // En producción cada origen necesita figurar en ALLOWED_ORIGIN o ser el mismo.
    const allowed = (process.env.ALLOWED_ORIGIN || '').split(',').map(v=>v.trim().replace(/\/$/,'')).filter(Boolean);
    const local = frontend && !process.env.VERCEL && !process.env.VERCEL_ENV && process.env.NODE_ENV!=='production' &&
      !allowed.length && /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/.test(origin||'');
    const allowedOrigin = origin && (origin === url.origin || allowed.includes(origin) || local);
    const allow = [...Object.keys(handlers),'OPTIONS'].join(', ');
    let result;
    try {
      requireValue(!origin || allowedOrigin,'El origen de la solicitud no está permitido.',403);
      if (req.method === 'OPTIONS') result = new Response(null,{status:204});
      else {
        requireValue(Object.hasOwn(handlers,req.method),'Método no permitido.',405);
        if (frontend) {
          if (process.env.FRONT_PUBLIC === 'false') authorize(req,true);
        } else if (!publicRead || req.method !== 'GET') authorize(req);
        result = await handlers[req.method](req, url.searchParams);
      }
    } catch(error) { result=errorResponse(error); }
    result.headers.set('Cache-Control','private, no-store');
    result.headers.set('X-Content-Type-Options','nosniff');
    result.headers.set('Allow',allow);
    result.headers.set('Vary','Origin');
    if (allowedOrigin) {
      result.headers.set('Access-Control-Allow-Origin',origin);
      result.headers.set('Access-Control-Allow-Headers','Content-Type, Authorization, X-Filename');
      result.headers.set('Access-Control-Allow-Methods',allow);
    }
    return result;
  }};
}
export const created = value => Response.json(value,{status:201});
export const png = buffer => new Response(buffer, {headers:{'Content-Type':'image/png'}});
