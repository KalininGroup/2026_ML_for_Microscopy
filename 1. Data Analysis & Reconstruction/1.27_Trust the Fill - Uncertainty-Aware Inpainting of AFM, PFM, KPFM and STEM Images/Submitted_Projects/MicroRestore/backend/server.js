import http from 'node:http';
import {MAX_BODY,MAX_MULTIPART} from './utils/validators.js';
import { pathToFileURL } from 'node:url';
import health from './api/health.js';
import images from './api/images.js';
import masks from './api/masks.js';
import reconstruction from './api/reconstruction.js';
import gemini from './api/gemini.js';
import history from './api/history.js';
import metrics from './api/metrics.js';
import download from './api/download.js';

import samples from './api/samples.js';
import predict from './api/predict.js';
import benchmark from './api/benchmark.js';
import cases from './api/cases.js';

const routes = {samples,predict,benchmark,cases,health,images,masks,reconstruction,gemini,history,metrics,download};

export function startServer(port=3000) {
  const server=http.createServer(async (req,res)=>{
    try {
      const host=req.headers.host;
      if (!/^(127\.0\.0\.1|localhost)(:\d+)?$/i.test(host || '')) {
        res.writeHead(403).end(); return;
      }
      const url=new URL(req.url, 'http://' + host);
      if (url.pathname === '/') {res.writeHead(302,{Location:'/api/health'}).end();return;}
      const route=/^\/api\/([a-z]+)\/?$/.exec(url.pathname)?.[1];
      if(!Object.hasOwn(routes,route)) {res.writeHead(404,{'Content-Type':'application/json'}).end('{"error":"Ruta desconocida"}');return;}
      const options={method:req.method,headers:req.headers};
      if (req.method!=='GET' && req.method!=='HEAD') {
        // Consumir también el exceso evita cortar la conexión antes del error 413.
        const multipart=route==='predict' && /^multipart\/form-data(?:;|$)/i.test(req.headers['content-type']||'');
        const limit=multipart?MAX_MULTIPART:MAX_BODY;
        let size=0;
        const chunks=[];
        for await(const chunk of req) {
          size+=chunk.length;
          if(size<=limit) chunks.push(chunk);
        }
        if(size>limit) {
          res.writeHead(413,{'Content-Type':'application/json'}).end(JSON.stringify({error:'Máximo 3 MiB por solicitud.'}));
          return;
        }
        options.body=Buffer.concat(chunks);
      }
      const result=await routes[route].fetch(new Request(url,options));
      res.writeHead(result.status,Object.fromEntries(result.headers));
      res.end(Buffer.from(await result.arrayBuffer()));
    } catch {
      if (!res.headersSent) res.writeHead(400,{'Content-Type':'application/json'});
      res.end('{"error":"Solicitud incorrecta"}');
    }
  });
  return new Promise((resolve,reject)=>{
    server.once('error',reject);
    server.listen(port,'127.0.0.1',()=>resolve(server));
  });
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const server = await startServer(Number(process.env.PORT || 3000));
  console.log('MicroRestore 1.27 · http://127.0.0.1:'+server.address().port+'/api/health');
  console.log('Pulsa Ctrl+C para cerrar.');
}
