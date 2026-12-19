import {ApiError,requireValue} from './errorHandler.js';
import {mimeType,readBytes,readJson,decode64,MAX_BODY,MAX_MULTIPART} from './validators.js';
import {decodeImage} from './imageConverter.js';

export async function readPrediction(req) {
  if (mimeType(req)==='application/json') return readJson(req);
  requireValue(mimeType(req)==='multipart/form-data','Envía JSON o multipart/form-data.',415);
  const raw=await readBytes(req,MAX_MULTIPART);
  let form;
  try { form=await new Response(raw,{headers:{'content-type':req.headers.get('content-type')}}).formData(); }
  catch {throw new ApiError(400,'Formulario multipart inválido. Deja que el navegador defina Content-Type.');}
  const body=Object.create(null);
  let fileBytes=0;
  for (const [key,value] of form) {
    if (typeof value!=='string') fileBytes+=value.size;
    requireValue(fileBytes<=MAX_BODY,'El máximo es 3 MiB de archivos por envío.',413);
    requireValue(!Object.hasOwn(body,key),'Hay campos duplicados en el formulario.');
    if (typeof value!=='string') body[key]=Buffer.from(await value.arrayBuffer());
    else if (['mask_params','has_ground_truth','consent'].includes(key)) {
      try {body[key]=JSON.parse(value);}
      catch {throw new ApiError(400,'El campo '+key+' debe ser JSON válido.');}
    } else if (['image','mask','custom_mask','ground_truth'].includes(key) && value.trim().startsWith('[')) {
      try {body[key]=JSON.parse(value);}
      catch {throw new ApiError(400,'La matriz '+key+' debe ser JSON válido.');}
    } else body[key]=value;
  }
  return body;
}

// El navegador puede mandar archivos, base64 o matrices monocanal.
export async function parseMatrix(value,mask=false) {
  if (Array.isArray(value)) {
    const flat = value.length===256 && value.every(r=>Array.isArray(r)&&r.length===256) ? value.flat() : value;
    requireValue(flat.length===65536,'Se necesitan 256 × 256 valores.',422);
    if (mask) {
      requireValue(flat.every(v=>[0,1,255,true,false].includes(v)), 'La máscara debe ser binaria. Usa 0 y 1 o negro y blanco.',422);
      return Uint8Array.from(flat,Number).map(v=>v?1:0);
    }
    requireValue(flat.every(v=>v===null || (Number.isFinite(v)&&Math.abs(v)<=1e60)), 'Revisa los números de la imagen.',422);
    return Float64Array.from(flat,v=>v===null?NaN:v);
  }
  const bytes=Buffer.isBuffer(value)?value:decode64(typeof value==='string'?value.replace(/^data:[^,]*;base64,/i,''):value);
  let array;
  try {array=await decodeImage(bytes,{mask,photo:!mask});}
  catch(error) {throw new ApiError(422,error.message || 'Comprueba el formato de la imagen.');}
  requireValue(mask || array.every(v=>Number.isNaN(v)||Math.abs(v)<=1e60),'Magnitudes fuera del rango admitido.',422);
  return array;
}
