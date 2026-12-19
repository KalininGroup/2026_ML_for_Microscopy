// Sin argumentos prueba las tres funciones HTTP en un servidor local efímero.
import {mkdir,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {randomUUID} from 'node:crypto';
import {startServer} from '../server.js';
import {createMicroRestore} from '../examples/frontend/microrestore.js';

let server;
try {
  let url=process.argv[2];
  if (!url) {
    server=await startServer(0);
    url='http://127.0.0.1:'+server.address().port;
  }
  const api=createMicroRestore(url);
  const [catalog,benchmark]=await Promise.all([api.samples(),api.benchmark()]);
  const sample=Object.values(catalog.samples).flat()[0];
  console.log('GET /api/samples ·',catalog.total,'muestras de',Object.keys(catalog.samples).length,'modalidades');
  const prediction=await api.predict({
    sample_id:sample.id
  });
  console.log('POST /api/predict ·',sample.id, '·', prediction.missing,'píxeles ocultos');
  console.log('Máscara asignada',prediction.mask_kind,'· la referencia completa queda en el evaluador oficial.');
  console.log('GET /api/benchmark ·',benchmark.case_count,'casos,',benchmark.groups.length,'grupos y',benchmark.calibration_curve.length,'puntos de calibración');
  const dir=join('outputs','frontend',randomUUID().slice(0,8));
  await mkdir(dir,{recursive:true});
  for (const name of ['masked_image','mean_image','std_image','abs_error_image','mask_image']) {
    if(prediction[name]) await writeFile(join(dir,name+'.png'),Buffer.from(prediction[name],'base64'));
  }
  for(const [key,value] of Object.entries({samples:catalog,predict:prediction,benchmark})) {
    await writeFile(join(dir,key+'.json'),JSON.stringify(value,null,2));
  }
  console.log('Vistas PNG y respuestas JSON guardadas en',dir);
} catch(error) {console.error(error.message);process.exitCode=1;}
finally {server?.close();}
