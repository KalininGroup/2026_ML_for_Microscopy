// Comparación local por lotes. No necesita credenciales, red ni servidor.
import { parseArgs } from 'node:util';
import { mkdir, readdir, readFile, stat, writeFile } from 'node:fs/promises';
import { basename, join, relative, resolve, sep } from 'node:path';
import { TYPES, generateMask } from '../algorithms/masks.js';
import { reconstruct } from '../algorithms/inpainting.js';
import { evaluate } from '../algorithms/evaluation.js';
import { decodeImage, toNpy } from '../utils/imageConverter.js';

const help = [
  'node scripts/lote.js <carpeta de referencias> [carpeta de salida] [--solo-metricas]',
  'Ejemplo: node scripts/lote.js datos outputs/lote --solo-metricas',
  'Prueba seis pérdidas simuladas, con fracción 0.2 y semilla 42.',
  'Utiliza solo referencias completas monocanal de 256 × 256, separadas de las máscaras.'
].join('\n');

async function collect(directory, output) {
  const files = [];
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const file = join(directory, entry.name);
    if (file === output || entry.name.startsWith('.') || entry.name === 'node_modules') continue;
    if (entry.isDirectory()) files.push(...await collect(file, output));
    if (entry.isFile() && /\.(?:png|tiff?|npy)$/i.test(entry.name)) files.push(file);
  }
  return files.sort();
}

function csvName(name) {
  // Evita que una hoja de cálculo evalúe un nombre de archivo como fórmula.
  const text = /^[=+\-@\t\r\n]/.test(name) ? "'" + name : name;
  return '"' + text.replaceAll('"', '""') + '"';
}

async function main() {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: { 'solo-metricas': { type: 'boolean' }, help: { short: 'h', type: 'boolean' } }
  });
  if (values.help) return console.log(help);
  if (!positionals.length || positionals.length > 2) throw Error(help);
  const input = resolve(positionals[0]), out = resolve(positionals[1] || 'outputs/lote');
  if (input === out || input.startsWith(out + sep)) throw Error('Separa las carpetas de entrada y salida.');
  const files = await collect(input, out);
  if (!files.length) throw Error('La carpeta no contiene archivos PNG, TIFF o NPY.');
  await mkdir(out, { recursive: true });
  if ((await readdir(out)).length) throw Error('La carpeta de salida ya tiene archivos. Elige una carpeta vacía.');

  const fraction = 0.2, seed = 42;
  const scores = ['mae', 'rmse', 'psnrDb', 'meanSigma', 'coverage2Sigma', 'correlation'];
  const rows = [['imagen', 'tipo', 'semilla', 'fraccionSolicitada', 'fraccionReal', ...scores].join(',')];
  let failures = 0;
  for (const file of files) {
    const id = relative(input, file);
    let reference;
    try {
      if ((await stat(file)).size > 4 * 1024 * 1024) throw Error('Archivo de más de 4 MiB.');
      reference = await decodeImage(await readFile(file));
      if (!reference.every(Number.isFinite)) throw Error('Referencia con valores faltantes.');
    } catch (error) {
      console.error('Se omitió', id, '·', error.message);
      failures++;
      continue;
    }
    for (const type of TYPES) {
      const mask = generateMask(type, fraction, seed);
      // Se ocultan los valores antes de reconstruir para garantizar una prueba ciega.
      const inputPixels = Float64Array.from(reference, (x, i) => mask[i] ? NaN : x);
      const { mean, sigma } = reconstruct(inputPixels, mask);
      const metrics = evaluate(reference, mean, sigma, mask);
      const missing = mask.reduce((a, b) => a + b, 0);
      rows.push([csvName(id.split(sep).join('/')), type, seed, fraction,
        missing / mask.length, ...scores.map(key => metrics[key] ?? '')].join(','));
      if (!values['solo-metricas']) {
        const dest = join(out, id, type);
        await mkdir(dest, { recursive: true });
        for (const [key, data] of Object.entries({ mean, uncertainty: sigma, mask })) {
          await writeFile(join(dest, key + '.npy'), toNpy(data));
        }
      }
    }
    console.log('Evaluada', basename(file), '·', TYPES.length, 'tipos de máscara.');
  }
  const path = join(out, 'metricas.csv');
  await writeFile(path, rows.join('\r\n') + '\r\n', { flag: 'wx' });
  console.log(rows.length - 1, 'evaluaciones en', path);
  if (failures) process.exitCode = 1;
}

main().catch(error => { console.error(error.message); process.exitCode = 1; });
