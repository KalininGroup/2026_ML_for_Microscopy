import {runReconstruction,readRun,describe,maps} from '../services/reconstructionService.js';
import {preview,archive} from '../services/exportService.js';
import {listRuns} from '../models/index.js';
import {readJson} from '../utils/validators.js';
import {created,png} from '../utils/response.js';

export async function run(req) {return created(await runReconstruction(await readJson(req)));}
export async function get(req,params) {
  const record=await readRun(params.get('id'));
  if(!params.has('map')) return Response.json(describe(record));
  return png(await preview(await maps(record),params.get('map')));
}
export async function metrics(req,params) {
  const record=await readRun(params.get('id'));
  return Response.json(record.metrics);
}
export async function history() {return Response.json((await listRuns()).map(describe));}
export async function download(req,params) {
  const record=await readRun(params.get('id'));
  const buffer=await archive(await maps(record));
  return new Response(buffer,{headers:{
    'Content-Type':'application/zip',
    'Content-Disposition':'attachment; filename="microrestore-'+record.id+'.zip"'
  }});
}
