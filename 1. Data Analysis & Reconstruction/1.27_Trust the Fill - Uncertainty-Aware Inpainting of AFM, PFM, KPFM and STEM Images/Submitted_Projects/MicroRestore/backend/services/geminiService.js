// Solo este módulo envía datos a Google. El cliente nunca recibe la clave de Gemini.
import {ApiError,requireValue} from '../utils/errorHandler.js';
import {decodeImage,renderPng} from '../utils/imageConverter.js';
import {limits} from '../algorithms/preprocessing.js';

export const modelName=()=>process.env.GEMINI_IMAGE_MODEL?.trim() || 'gemini-3.1-flash-image';
const imagePart=buffer=>({inlineData:{mimeType:'image/png',data:buffer.toString('base64')}});

async function askGemini(parts) {
  const key=process.env.GEMINI_API_KEY?.trim();
  requireValue(key,'Define GEMINI_API_KEY para usar Gemini. La reconstrucción local funciona sin esa clave.',503);
  const model=modelName();
  requireValue(/^gemini-[a-zA-Z0-9.-]+$/.test(model),'Revisa GEMINI_IMAGE_MODEL.',503);
  const endpoint='https://generativelanguage.googleapis.com/v1beta/models/'+model+':generateContent';
  let response, data;
  try {
    response=await fetch(endpoint,{
      method:'POST',headers:{'Content-Type':'application/json','x-goog-api-key':key},
      signal:AbortSignal.timeout(45000),
      body:JSON.stringify({
        contents:[{role:'user',parts}],
        generationConfig:{responseModalities:['TEXT','IMAGE'],imageConfig:{aspectRatio:'1:1'}}
      })
    });
    if(response.ok) data=await response.json();
  } catch(e) {
    if(e.name==='TimeoutError') throw new ApiError(504,'Gemini tardó más de 45 s. Intenta de nuevo o usa el método local.');
    throw new ApiError(502,'No se pudo obtener una respuesta de Gemini.');
  }
  if(response.status===429) throw new ApiError(429,'Gemini alcanzó su límite de solicitudes o cuota. Revisa el proyecto en Google AI Studio.');
  if([401,403].includes(response.status)) throw new ApiError(502,'Gemini rechazó las credenciales. Revisa clave, permisos y facturación en Google AI Studio.');
  if(!response.ok) throw new ApiError(502,'Gemini respondió con HTTP '+response.status+'. Revisa el modelo de imagen y su disponibilidad en tu proyecto.');
  const partsOut=data?.candidates?.[0]?.content?.parts ?? [];
  const image=partsOut.filter(p=>!p.thought).map(p=>p.inlineData ?? p.inline_data)
    .find(p=>p && typeof p.data==='string' && (p.mimeType ?? p.mime_type ?? '').startsWith('image/'));
  requireValue(image?.data && image.data.length<32000000,'Gemini no devolvió una imagen utilizable. Prueba otra descripción.',502);
  try {return await decodeImage(Buffer.from(image.data,'base64'),{generated:true});}
  catch {throw new ApiError(502,'No se pudo convertir la imagen de Gemini a una matriz monocanal.');}
}

export async function generateSample(prompt) {
  requireValue(typeof prompt==='string' && prompt.trim().length>=3 && prompt.length<=500,'Escribe una descripción de entre 3 y 500 caracteres.');
  return askGemini([{text:'Crea una sola imagen SINTÉTICA cuadrada en escala de grises para ensayar un algoritmo de microscopía de materiales. Vista cenital, textura continua a sangre, contraste local y detalle fino. Sin texto, marcos, ejes, leyendas, barras de escala ni mosaicos. Muestra solicitada: '+prompt.trim()}]);
}

export async function proposeFill(incomplete,mask) {
  // La referencia original no llega a esta función. El rango también excluye los huecos.
  const range=limits(incomplete);
  const original=await renderPng(incomplete,{range});
  const stencil=await renderPng(mask,{mask:true});
  const proposal=await askGemini([
    {text:'The first image is a grayscale microscopy sample with missing pixels. The second is its binary mask, white marks missing values. Return one square grayscale image. Fill only the white mask locations with a plausible continuation of the neighboring texture. Keep the original alignment, lattice spacing, edges, brightness and framing. No labels, no added objects, no legends. Do not return the mask.'},
    imagePart(original), imagePart(stencil)
  ]);
  return proposal.map(v=>range[0]+(range[1]-range[0])*v/255);
}
