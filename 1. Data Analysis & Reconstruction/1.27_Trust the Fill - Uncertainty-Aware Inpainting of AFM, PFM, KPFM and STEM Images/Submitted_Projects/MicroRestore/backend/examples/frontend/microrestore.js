// Cliente ES para el navegador. Copia este archivo en el proyecto del frontend.
// Usa solo las cuatro rutas públicas. No necesita claves privadas.
export function createMicroRestore(baseUrl = 'http://127.0.0.1:3000') {
  const base=baseUrl.replace(/\/+$/,'').replace(/\/api$/,'');
  async function request(path, body, signal) {
    const options={signal,credentials:'omit'};
    if(body) {
      options.method='POST';
      if(body instanceof FormData) options.body=body;
      else {
        options.headers={'Content-Type':'application/json'};
        options.body=JSON.stringify(body);
      }
    }
    const response=await fetch(base+'/api/'+path,options);
    const json=await response.json().catch(()=>null);
    if(!response.ok || !json) {
      const error=new Error(json?.error || 'La API respondió con estado '+response.status+'. Revisa el dominio del backend.');
      error.status=response.status;
      throw error;
    }
    return json;
  }
  return {
    samples:signal=>request('samples',null,signal),
    cases:(query={},signal)=>request('cases?'+new URLSearchParams(Object.entries(query).filter(([,v])=>v!=null)),null,signal),
    benchmark:signal=>request('benchmark',null,signal),
    predict:(input,signal)=>{
      if(input instanceof FormData) return request('predict',input,signal);
      // Con archivos se utiliza multipart. El navegador crea el boundary.
      if(Object.values(input).some(value=>value instanceof Blob)) {
        const form=new FormData();
        for(const [key,value] of Object.entries(input)){
          if(value==null) continue;
          if(value instanceof Blob) form.set(key,value);
          else form.set(key,typeof value==='string'?value:JSON.stringify(value));
        }
        return request('predict',form,signal);
      }
      return request('predict',input,signal);
    }
  };
}

// Sirve también para la miniatura, que ya incluye el prefijo.
export function pngSrc(value) {
  if(!value) return null;
  if(typeof value!=='string') throw new Error('Para un <img> utiliza el formato base64.');
  return value.startsWith('data:')?value:'data:image/png;base64,'+value;
}
