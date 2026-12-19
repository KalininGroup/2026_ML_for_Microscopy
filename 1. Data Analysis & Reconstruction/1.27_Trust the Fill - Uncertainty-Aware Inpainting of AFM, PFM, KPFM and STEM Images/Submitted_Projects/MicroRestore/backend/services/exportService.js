import {zipSync} from 'fflate';
import {toNpy,renderPng} from '../utils/imageConverter.js';
import {requireValue} from '../utils/errorHandler.js';
export async function preview({arrays,info},key) {
  requireValue(Object.hasOwn(arrays,key),'Mapa no disponible. El error y la referencia requieren una imagen completa.',404);
  if(key==='mask') return renderPng(arrays.mask,{mask:true});
  if(key==='uncertainty'||key==='error') return renderPng(arrays[key],{heat:true});
  return renderPng(arrays[key],{range:info.scales.gray});
}
export async function archive(data) {
  const files={'results.json':Buffer.from(JSON.stringify(data.info,null,2))};
  for (const [key,values] of Object.entries(data.arrays)) {
    files[key+'.npy']=toNpy(values);
    files[key+'.png']=await preview(data,key);
  }
  return zipSync(files,{level:3});
}
