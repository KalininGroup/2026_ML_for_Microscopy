import {randomUUID} from 'node:crypto';
import * as db from '../models/index.js';
import {ApiError,requireValue} from '../utils/errorHandler.js';
import {decodeImage} from '../utils/imageConverter.js';
import {pack,unpack} from '../algorithms/preprocessing.js';
import {generateMask,TYPES} from '../algorithms/masks.js';
import {uuid,decode64} from '../utils/validators.js';

export async function decodeUpload(bytes,mask=false) {
  try {return await decodeImage(bytes,{mask});}
  catch(e) {throw new ApiError(422,e.message || 'Comprueba el formato y las dimensiones de la imagen.');}
}
export async function storeImage(name,source,pixels) {
  requireValue(pixels.some(Number.isFinite) && pixels.every(x=>Number.isNaN(x)||Math.abs(x)<=1e60),'Revisa los valores de la imagen. Se requieren datos finitos y magnitudes de hasta 1e60.',422);
  const image={id:randomUUID(),name,source,createdAt:new Date().toISOString()};
  await db.saveImage({...image,pixels:pack(pixels)});
  return {...image,width:256,height:256,preview:'/api/images?id='+image.id+'&format=png'};
}
export async function loadImage(id) {
  const image=await db.getImage(uuid(id));
  requireValue(image,'No se encontró la imagen.',404);
  return image;
}
export async function loadMask(id) {
  const record=await db.getMask(uuid(id));
  requireValue(record,'No se encontró la máscara.',404);
  return record;
}
export async function createMask(body) {
  const image=await loadImage(body.imageId);
  const pixels=unpack(image.pixels);
  let type,seed,mask;
  if (Object.hasOwn(body,'maskBase64')) {
    type='custom';seed=null;
    mask=await decodeUpload(decode64(body.maskBase64),true);
    requireValue(mask.some(x=>x===1)&&mask.some(x=>x===0),'La máscara necesita datos visibles y huecos.',422);
    requireValue(pixels.every((v,i)=>mask[i]||Number.isFinite(v)),'La máscara deja valores no finitos visibles.',422);
  } else {
    requireValue(pixels.every(Number.isFinite),'Una imagen con NaN requiere su propia máscara en maskBase64.',422);
    type=body.type ?? 'random_lines'; seed=body.seed ?? 42;
    const fraction=body.fraction ?? 0.2;
    requireValue(TYPES.includes(type),'Tipos permitidos: '+TYPES.join(', '));
    requireValue(Number.isFinite(fraction) && fraction>=0.01 && fraction<=0.75,'Usa una fracción entre 0.01 y 0.75.');
    requireValue(Number.isInteger(seed)&&seed>=0&&seed<=4294967295,'La semilla debe ser un entero entre 0 y 4294967295.');
    mask=generateMask(type,fraction,seed);
  }
  const count=mask.reduce((a,b)=>a+b,0);
  const record={id:randomUUID(),imageId:image.id,type,seed,fraction:count/mask.length,createdAt:new Date().toISOString()};
  await db.saveMask({...record,mask:Buffer.from(mask)});
  return {...record,missing:count,preview:'/api/masks?id='+record.id};
}
