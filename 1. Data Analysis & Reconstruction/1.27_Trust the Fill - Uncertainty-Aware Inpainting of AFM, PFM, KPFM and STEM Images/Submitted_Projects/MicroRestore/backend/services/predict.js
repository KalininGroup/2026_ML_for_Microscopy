import {loadSample,MODALITIES} from './catalog.js';
import {proposeFill,modelName} from './geminiService.js';
import {buildMask} from '../algorithms/parametricMask.js';
import {reconstructCalibrated} from '../algorithms/inpainting.js';
import {reconstructStructured} from '../algorithms/structure.js';
import {diagnostics} from '../algorithms/diagnostics.js';
import {assessReliability} from '../algorithms/reliability.js';
import {hide,limits} from '../algorithms/preprocessing.js';
import {parseMatrix} from '../utils/predictBody.js';
import {requireValue} from '../utils/errorHandler.js';
import {renderPng} from '../utils/imageConverter.js';

async function source(body) {
  const file=body.image ?? body.image_base64 ?? body.file;
  const hasId=body.sample_id!=null;
  requireValue(hasId !== (file!=null),'Elige solo una entrada, sample_id o image.');
  if (hasId) {
    requireValue(typeof body.sample_id==='string','Usa un sample_id de /api/samples.');
    const sample=await loadSample(body.sample_id);
    requireValue(sample,'La muestra no está disponible. Actualiza el catálogo.',404);
    requireValue(['local','structured'].includes(body.method ?? 'local') &&
      Object.keys(body).every(key=>['sample_id','format','method'].includes(key)),
      'Usa solo sample_id, format y el método local o structured. La máscara oficial es fija y la referencia está reservada.');
    return sample;
  }
  const pixels=await parseMatrix(file);
  const modality=body.modality ?? null;
  requireValue(modality===null||MODALITIES.includes(modality),'Modalidad no válida.');
  return {pixels,info:{id:null,modality,synthetic:null}};
}
async function stencil(body,pixels) {
  const params=body.mask_params ?? {};
  requireValue(typeof params==='object'&&!Array.isArray(params),'mask_params debe ser un objeto.');
  const inline=Array.isArray(body.mask_type)?body.mask_type:null;
  const custom=inline ?? body.mask ?? body.mask_base64 ?? body.custom_mask ?? params.mask ?? params.mask_base64;
  const type=inline?'custom':body.mask_type ?? (custom!=null?'custom':'random_lines');
  // Cuando la entrada ya está incompleta, los NaN identifican sus huecos reales.
  // Las máscaras proporcionadas de forma explícita conservan la prioridad.
  if(custom==null && pixels.some(Number.isNaN)) {
    const mask=Uint8Array.from(pixels,v=>Number.isNaN(v)?1:0);
    const missing=mask.reduce((a,b)=>a+b,0);
    requireValue(missing<mask.length,'La imagen necesita al menos una medición visible.',422);
    return {mask,missing,params:{source:'nan'},type:'custom'};
  }
  if(type!=='custom') {
    requireValue(custom==null,'Usa mask_type custom para una máscara propia.');
    return buildMask(type,params);
  }
  requireValue(custom!=null,'Adjunta la máscara binaria en mask.');
  const mask=await parseMatrix(custom,true);
  const missing=mask.reduce((a,b)=>a+b,0);
  requireValue(missing>0 && missing<mask.length,'Se necesitan píxeles visibles y píxeles ocultos.',422);
  return {mask,missing,params:{},type};
}
function normalized(array,lo,hi) {
  const span=hi-lo;
  return Array.from({length:256},(_,row)=>Array.from(array.subarray(row*256,row*256+256),
    v=>Number.isFinite(v)&&span>0?Math.round(Math.min(1,Math.max(0,(v-lo)/span))*1e6)/1e6:0));
}

export async function predict(body) {
  const method=body.method ?? 'local', format=body.format ?? 'base64';
  requireValue(['local','structured','hybrid'].includes(method),'Selecciona local, structured o hybrid.');
  requireValue(['base64','matrix','both'].includes(format),'Selecciona base64, matrix o both.');
  requireValue(method!=='hybrid'||body.consent===true,'Para compartir la entrada enmascarada con Google, confirma consent=true.');
  const sample=await source(body);
  const {pixels,info}=sample;
  const official=!!sample.mask;
  const {type,mask,missing,params}=official
    ? {type:info.mask_type,mask:sample.mask,missing:sample.missing,params:{}}
    : await stencil(body,pixels);
  const incomplete=hide(pixels,mask);
  requireValue(pixels.every((v,i)=>mask[i]||Number.isFinite(v)),'Todos los datos visibles deben ser finitos.',422);
  const hasTruth=official ? false : body.has_ground_truth ?? (info.id!==null || type!=='custom' || body.ground_truth!=null);
  requireValue(typeof hasTruth==='boolean','has_ground_truth debe ser un booleano.');
  requireValue(hasTruth || body.ground_truth==null,'Hay una referencia adjunta y has_ground_truth=false.');
  const reference=body.ground_truth!=null?await parseMatrix(body.ground_truth):hasTruth?pixels:null;
  if(reference) {
    requireValue(reference.every(Number.isFinite),'La referencia debe estar completa. Usa una máscara propia cuando falten datos.',422);
    requireValue(reference.every((v,i)=>mask[i]||v===pixels[i]),'La referencia debe coincidir con la imagen en todos los píxeles visibles.',422);
  }
  // El algoritmo y Gemini nunca reciben los valores ocultos, ni siquiera al normalizar.
  const prior=method==='hybrid'?await proposeFill(incomplete,mask):null;
  // Solo el método local se calibra: la sugerencia de Gemini cambia la distribución del error.
  // structured: extrapolación AR/2D para escaneos detenidos y relleno Fourier para redes (ver structure.js).
  const {mean,sigma,calibration,strategy=null}=method==='structured'
    ?reconstructStructured(incomplete,mask,{modality:info.modality})
    :reconstructCalibrated(incomplete,mask,{prior,calibrate:method==='local'});
  const {metrics,calibration_curve,sigma_floor}=diagnostics(reference,mean,sigma,mask);
  const range=limits(reference??incomplete);
  const visible=incomplete.filter(Number.isFinite);
  const {levels,summary:reliability}=assessReliability(sigma,mask,Math.max(...visible)-Math.min(...visible));
  const maps={masked_image:[incomplete,range],mean_image:[mean,range],
    std_image:[sigma,[0,limits(sigma)[1]]],mask_image:[mask,[0,1]],reliability_image:[levels,[0,3]]};
  if (reference) {
    const error=reference.map((x,i)=>mask[i]?Math.abs(x-mean[i]):0);
    maps.abs_error_image=[error,[0,limits(error)[1]]];
  }
  const output={
    sample_id:info.id, modality:info.modality, synthetic:info.synthetic,
    ...(official ? {collection:'official',dataset:info.dataset,mask_kind:info.mask_kind} : {}),
    method, gemini_model:method==='hybrid'?modelName():null, width:256,height:256,
    mask_type:type, mask_params:params, missing, missing_fraction:missing/mask.length,
    has_ground_truth:!!reference, calibrated:!!calibration?.applied, calibration, strategy, reliability,
    format, mime_type:format==='matrix'?null:'image/png',
    min:range[0], max:range[1], scales:{}, metrics, calibration_curve, sigma_floor
  };
  // format=both devuelve los PNG y, aparte, las matrices normalizadas con las mismas escalas.
  if(format==='both') output.matrices={};
  for(const [name,[a,[min,max]]] of Object.entries(maps)) {
    output.scales[name]={min,max};
    if(format==='both') output.matrices[name]=normalized(a,min,max);
    output[name]=format==='matrix'?normalized(a,min,max):
      (await renderPng(a,{range:[min,max],mask:name==='mask_image',heat:name==='std_image'||name==='abs_error_image'})).toString('base64');
  }
  return output;
}
