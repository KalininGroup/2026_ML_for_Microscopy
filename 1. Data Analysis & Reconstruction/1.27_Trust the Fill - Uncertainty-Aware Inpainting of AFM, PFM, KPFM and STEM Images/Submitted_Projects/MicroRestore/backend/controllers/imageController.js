import {loadImage,storeImage,decodeUpload,loadMask,createMask} from '../services/imageService.js';
import {generateSample,modelName} from '../services/geminiService.js';
import {listImages,deleteImage,health} from '../models/index.js';
import {unpack,synthetic,SAMPLES} from '../algorithms/preprocessing.js';
import {renderPng} from '../utils/imageConverter.js';
import {mimeType,fileName,readBytes,readJson,uuid,decode64} from '../utils/validators.js';
import {requireValue} from '../utils/errorHandler.js';
import {created,png} from '../utils/response.js';

export async function postImage(req) {
  if(mimeType(req)==='application/json'){
    const body=await readJson(req);
    if (body.sample !== undefined) {
      requireValue(SAMPLES.includes(body.sample),'Elige grains, lattice o terraces.');
      return created(await storeImage(body.sample,'sample',synthetic(body.sample)));
    }
    return created(await storeImage(fileName(body.name),'upload',await decodeUpload(decode64(body.imageBase64))));
  }
  requireValue(['image/png','image/tiff','application/octet-stream','application/x-npy'].includes(mimeType(req)),'Envía un PNG, TIFF o NPY como binario o usa JSON.',415);
  return created(await storeImage(fileName(req.headers.get('x-filename')),'upload',await decodeUpload(await readBytes(req))));
}
export async function getImages(req,params) {
  if(!params.has('id')) return Response.json(await listImages());
  const {pixels,...info}=await loadImage(params.get('id'));
  if(params.get('format')==='png') return png(await renderPng(unpack(pixels)));
  return Response.json({...info,width:256,height:256});
}
export async function removeImage(req,params) {
  requireValue(await deleteImage(uuid(params.get('id'))),'No se encontró la imagen.',404);
  return new Response(null,{status:204});
}
export async function postGemini(req) {
  const body=await readJson(req);
  // Evita pedir una imagen de pago si todavía no hay dónde guardarla.
  await health();
  const pixels=await generateSample(body.prompt);
  return created({...await storeImage('Sintética · '+modelName(),'gemini',pixels),model:modelName(),synthetic:true});
}
export async function postMask(req) {return created(await createMask(await readJson(req)));}
export async function getMask(req,params) {
  const record=await loadMask(params.get('id'));
  return png(await renderPng(new Uint8Array(record.mask),{mask:true}));
}
