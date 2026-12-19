// Cliente de la API. Sin --url inicia y detiene su propio servidor en memoria.
import { parseArgs } from 'node:util';
import { basename, join, resolve } from 'node:path';
import { mkdir, readFile, readdir, writeFile } from 'node:fs/promises';
import { unzipSync } from 'fflate';
import { TYPES } from '../algorithms/masks.js';

const help = [
  'npm run demo',
  'npm run demo -- --type small_holes --fraction 0.2 --seed 42',
  'npm run demo -- --image referencia.npy',
  'npm run demo -- --image incompleta.png --mask mascara.png',
  'npm run demo -- --gemini --prompt "Granos con bordes curvos"',
  'npm run demo -- --image imagen.png --hybrid',
  'npm run demo -- --url https://tu-proyecto.vercel.app --out outputs/remoto',
  '',
  'Por defecto usa una muestra sintética local y guarda el resultado en outputs/demo.',
  'Si la carpeta ya contiene archivos se crea una subcarpeta para este análisis.',
  'Con --url la API indicada recibirá tus datos y el API_TOKEN configurado.',
  '--gemini crea una muestra artificial y --hybrid autoriza el envío a Google',
  'de una vista enmascarada para estimar los huecos. Ambos pueden generar cargos.',
  'Tipos de máscara: ' + TYPES.join(', ')
].join('\n');

function readArgs() {
  const str = { type: 'string' }, flag = { type: 'boolean' };
  const { values: a } = parseArgs({ options: {
    image: str, mask: str, type: str, fraction: str, seed: str,
    out: str, url: str, gemini: flag, prompt: str, hybrid: flag,
    help: { type: 'boolean', short: 'h' }
  } });
  if (a.help) return a;
  if (a.gemini && a.image) throw Error('Elige una imagen propia o una muestra de Gemini.');
  if (a.prompt && !a.gemini) throw Error('Para usar --prompt, agrega --gemini.');
  if (a.mask && !a.image) throw Error('Una máscara propia requiere --image.');
  if (a.mask && (a.fraction || a.type || a.seed)) throw Error('Con --mask omite --type, --fraction y --seed.');
  a.type ??= 'random_lines';
  a.fraction = Number(a.fraction ?? 0.2);
  a.seed = Number(a.seed ?? 42);
  if (!TYPES.includes(a.type)) throw Error('Elige una máscara entre ' + TYPES.join(', '));
  if (!(a.fraction >= 0.01 && a.fraction <= 0.75)) throw Error('La fracción debe estar entre 0.01 y 0.75.');
  if (!Number.isInteger(a.seed) || a.seed < 0 || a.seed > 0xffffffff) throw Error('La semilla debe ser un entero positivo o cero de 32 bits.');
  return a;
}

function api(origin) {
  const base = new URL(origin);
  const local = ['localhost', '127.0.0.1', '[::1]'].includes(base.hostname);
  if (base.protocol !== 'https:' && !(local && base.protocol === 'http:'))
    throw Error('Usa HTTPS con un servidor remoto.');
  if (base.pathname !== '/' || base.search || base.hash || base.username || base.password)
    throw Error('Indica solo el origen de la API, sin la ruta /api ni credenciales.');

  return async (route, data, name) => {
    const headers = {};
    if (process.env.API_TOKEN) headers.authorization = 'Bearer ' + process.env.API_TOKEN;
    const options = { headers, redirect: 'error', signal: AbortSignal.timeout(150000) };
    if (data !== undefined) {
      options.method = 'POST';
      headers['content-type'] = name ? 'application/octet-stream' : 'application/json';
      if (name) headers['x-filename'] = encodeURIComponent(name);
      options.body = name ? data : JSON.stringify(data);
    }
    const res = await fetch(new URL('/api/' + route, base), options);
    if (!res.ok) {
      const detail = await res.json().catch(() => ({}));
      throw Error('HTTP ' + res.status + ' en /api/' + route + '. ' + (detail.error || 'Verifica la URL y el acceso.'));
    }
    if (route.startsWith('download?')) return new Uint8Array(await res.arrayBuffer());
    const entity = await res.json();
    if (!entity.id) throw Error('La API no devolvió un identificador en ' + route);
    return entity;
  };
}

async function saveResult(buffer, directory, runId) {
  const safe = /^(?:results\.json|(?:input|mean|mask|uncertainty|reference|error)\.(?:png|npy))$/;
  let bytes = 0;
  const files = unzipSync(buffer, { filter(entry) {
    bytes += entry.originalSize;
    if (bytes > 12 * 1024 * 1024) throw Error('La descarga supera el tamaño esperado.');
    return safe.test(entry.name);
  } });
  for (const key of ['mean.npy', 'uncertainty.npy', 'results.json']) {
    if (!files[key]) throw Error('Falta ' + key + ' en la descarga.');
  }
  let target = resolve(directory);
  await mkdir(target, { recursive: true });
  if ((await readdir(target)).length) {
    if (!/^[a-z0-9-]+$/i.test(runId)) throw Error('Identificador de resultado inválido.');
    target = join(target, runId);
    await mkdir(target);
  }
  await writeFile(join(target, 'resultados.zip'), buffer, { flag: 'wx' });
  for (const [name, data] of Object.entries(files)) {
    await writeFile(join(target, name), data, { flag: 'wx' });
  }
  console.log('Abre input.png, mean.png y uncertainty.png en', target);
}

async function main() {
  const args = readArgs();
  if (args.help) return console.log(help);
  let server;
  try {
    if (!args.url) {
      process.env.DATABASE_URL = '';
      const { startServer } = await import('../server.js');
      server = await startServer(0);
      args.url = 'http://127.0.0.1:' + server.address().port;
    }
    const request = api(args.url);
    let image;
    if (args.gemini) {
      console.log('Generando una muestra sintética con Gemini…');
      const prompt = args.prompt || 'Superficie policristalina en gris, con textura fina y límites de grano definidos.';
      image = await request('gemini', { prompt });
    } else if (args.image) {
      image = await request('images', await readFile(args.image), basename(args.image));
    } else {
      image = await request('images', { sample: 'grains' });
    }
    const imageId = image.id;
    const mask = await request('masks', args.mask
      ? { imageId, maskBase64: (await readFile(args.mask)).toString('base64') }
      : { imageId, type: args.type, fraction: args.fraction, seed: args.seed });

    if (args.hybrid) console.log('Solicitando a Gemini una estimación experimental a partir de la entrada enmascarada…');
    const run = await request('reconstruction', {
      imageId, maskId: mask.id,
      method: args.hybrid ? 'hybrid' : 'local',
      ...(args.hybrid ? { consent: true } : {})
    });
    console.log('Análisis', run.id);
    console.table(run.metrics);
    const archive = await request('download?id=' + encodeURIComponent(run.id));
    await saveResult(archive, args.out || 'outputs/demo', run.id);
  } finally {
    if (server) server.close();
  }
}

main().catch(error => { console.error(error.message); process.exitCode = 1; });
