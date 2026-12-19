import {randomUUID} from 'node:crypto';
import {loadImage, loadMask} from './imageService.js';
import {getRun,saveRun} from '../models/index.js';
import {unpack,pack,hide,limits} from '../algorithms/preprocessing.js';
import {reconstructCalibrated} from '../algorithms/inpainting.js';
import {evaluate} from '../algorithms/evaluation.js';
import {proposeFill,modelName} from './geminiService.js';
import {requireValue} from '../utils/errorHandler.js';
import {uuid} from '../utils/validators.js';

async function inputs(imageId,maskId) {
  const [image,stencil]=await Promise.all([loadImage(imageId),loadMask(maskId)]);
  requireValue(image.id===stencil.imageId,'La máscara pertenece a otra imagen.',409);
  const mask=new Uint8Array(stencil.mask), pixels=unpack(image.pixels);
  const incomplete=hide(pixels,mask);
  const reference=stencil.type==='custom'?null:pixels;
  return {image,stencil,mask,incomplete,reference};
}
export async function runReconstruction({imageId,maskId,method='local',consent=false}) {
  requireValue(['local','hybrid'].includes(method),'El método debe ser local o hybrid.');
  const hybrid=method==='hybrid';
  if(hybrid) requireValue(consent===true,'El método hybrid envía una imagen enmascarada y su máscara a Google. Para autorizarlo usa consent=true.');
  const {image,stencil,mask,incomplete,reference}=await inputs(imageId,maskId);
  const prior=hybrid?await proposeFill(incomplete,mask):null;
  const {mean,sigma,calibration}=reconstructCalibrated(incomplete,mask,{prior});
  const metrics={
    ...evaluate(reference,mean,sigma,mask),
    missing:mask.reduce((n,v)=>n+v,0), hasReference:!!reference,
    calibrated:!hybrid && !!calibration?.applied, source:image.source, type:stencil.type, geminiModel:hybrid?modelName():null
  };
  const record={id:randomUUID(),imageId:image.id,maskId:stencil.id,method,createdAt:new Date().toISOString(),metrics};
  await saveRun({...record,mean:pack(mean),sigma:pack(sigma)});
  return describe(record);
}
export const describe=({mean,sigma,...record})=>({...record,
  download:'/api/download?id='+record.id,
  meanView:'/api/reconstruction?id='+record.id+'&map=mean',
  uncertaintyView:'/api/reconstruction?id='+record.id+'&map=uncertainty'
});
export async function readRun(id) {
  const record=await getRun(uuid(id));
  requireValue(record,'No se encontró la reconstrucción.',404);
  return record;
}
export async function maps(record) {
  const {image,stencil,mask,incomplete,reference}=await inputs(record.imageId,record.maskId);
  const mean=unpack(record.mean),uncertainty=unpack(record.sigma);
  const arrays={input:incomplete,mask,mean,uncertainty};
  if (reference) {
    arrays.reference=reference;
    arrays.error=reference.map((v,i)=>mask[i]?Math.abs(v-mean[i]):0);
  }
  const info={
    ...describe(record),width:256,height:256,name:image.name,source:image.source,
    maskType:stencil.type,missingFraction:stencil.fraction,seed:stencil.seed,
    scales:{gray:limits(reference??incomplete),sigmaMax:limits(uncertainty)[1],errorMax:reference?limits(arrays.error)[1]:null},
    uncertainty:'Estimación por desacuerdo y distancia, con ajuste interno en píxeles visibles cuando hay datos suficientes. Sin calibración independiente.',
    warning:record.method==='hybrid'?'Propuesta experimental de Gemini con un peso máximo del 10 % en huecos. Puede inventar estructuras.':null
  };
  return {arrays,info};
}
