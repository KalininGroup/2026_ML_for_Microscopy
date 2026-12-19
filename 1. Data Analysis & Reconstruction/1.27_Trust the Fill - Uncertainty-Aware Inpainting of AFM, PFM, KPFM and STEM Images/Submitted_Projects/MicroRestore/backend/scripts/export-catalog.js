// Exportación local del reto 1.27. Se conserva la escala física de las mediciones.
import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { reconstruct } from '../algorithms/inpainting.js';
import { SIZE } from '../algorithms/masks.js';
import { loadOfficialSample, officialCatalog } from '../services/official.js';
import { toNpy } from '../utils/imageConverter.js';

const output = fileURLToPath(new URL('../outputs/reto-127/', import.meta.url));
const datasets = ['afm_height', 'pfm_amplitude', 'topography', 'kpfm', 'stem'];
const usage = [
  `Uso: node scripts/export-catalog.js [${datasets.join('|')}]`,
  'Sin argumento procesa las cinco modalidades. Guarda las predicciones en outputs/reto-127/.',
  'Al repetir el comando se actualizan los archivos de las modalidades elegidas.'
].join('\n');

function validate(id, pixels, mask, mean, sigma) {
  if (mean.length !== SIZE || sigma.length !== SIZE) throw Error(`${id} · Tamaño de salida incorrecto.`);
  for (let i = 0; i < SIZE; i++) {
    // El cliente del reto convierte las predicciones a float32 al enviarlas.
    if (!Number.isFinite(Math.fround(mean[i])) || !Number.isFinite(Math.fround(sigma[i])) || sigma[i] < 0) {
      throw Error(`${id} · Predicción inválida en el píxel ${i}.`);
    }
    if (!mask[i] && (mean[i] !== pixels[i] || sigma[i] !== 0)) {
      throw Error(`${id} · El píxel medido ${i} cambió durante la reconstrucción.`);
    }
  }
}

async function main(args) {
  if (args.length === 1 && ['--help', '-h'].includes(args[0])) return console.log(usage);
  if (args.length > 1 || (args.length && !datasets.includes(args[0]))) throw Error(usage);
  const samples = Object.values(officialCatalog().samples).flat();
  for (const dataset of args.length ? args : datasets) {
    const group = samples.filter(sample => sample.dataset === dataset);
    if (!group.length) throw Error(`Faltan las muestras de ${dataset}.`);
    const dir = join(output, dataset);
    await mkdir(dir, { recursive: true });
    for (const { id } of group) {
      if (!/^[a-z0-9_]+$/.test(id)) throw Error('Identificador de muestra inválido.');
      const sample = await loadOfficialSample(id);
      if (!sample) throw Error(`No se encontró ${id}.`);
      const { pixels, mask } = sample;
      const { mean, sigma } = reconstruct(pixels, mask);
      validate(id, pixels, mask, mean, sigma);
      await writeFile(join(dir, `${id}__mean.npy`), toNpy(mean));
      await writeFile(join(dir, `${id}__std.npy`), toNpy(sigma));
    }
    console.log(`${group.length} pares de media y desviación estándar en ${dir}`);
  }
}

main(process.argv.slice(2)).catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
