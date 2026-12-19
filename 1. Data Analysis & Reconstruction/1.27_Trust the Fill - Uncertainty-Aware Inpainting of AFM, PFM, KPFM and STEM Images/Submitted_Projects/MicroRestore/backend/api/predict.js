import {endpoint,authorize} from '../utils/response.js';
import {readPrediction} from '../utils/predictBody.js';
import {predict} from '../services/predict.js';

async function post(req) {
  const body=await readPrediction(req);
  // Solo el cliente privado puede autorizar una llamada externa con cargo.
  if(body.method==='hybrid') authorize(req,true);
  return Response.json(await predict(body));
}
export default endpoint({POST:post},{frontend:true});
