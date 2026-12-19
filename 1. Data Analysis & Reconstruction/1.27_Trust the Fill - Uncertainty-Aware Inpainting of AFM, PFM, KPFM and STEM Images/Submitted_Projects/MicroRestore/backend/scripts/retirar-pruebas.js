// Migración optativa para una copia anterior. Solo retira archivos idénticos a
// los distribuidos en el catálogo anterior. Nunca busca por patrón ni borra carpetas con contenido.
import { createHash } from 'node:crypto'
import { lstat, readFile, realpath, rmdir, unlink } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = await realpath(fileURLToPath(new URL('../', import.meta.url)))
const originals = {
  "data-public/benchmark.json": "3ecc253595d497f8fe14b476c45cda828111e9aa635eeb2eb5a47396286fdd77",
  "data-public/index.json": "08aa549645bbcb9372b492856a1fa9cf8661e1a9d13b73a7ff7b2a15ebd617fc",
  "data-public/pixels/afm-height-01.npy": "dff36b964afe5eac4aaab870230230bf63d0860f8e89515ab8bd7a361f217480",
  "data-public/pixels/afm-height-02.npy": "54991e7386c00e170931438f3e94718e81ae20840a6b5cd25ef7420019650d4b",
  "data-public/pixels/haadf-stem-01.npy": "0b9742fe220131c7432317fb452d0e05cf107750a7c215456ae30e9ae2b9258b",
  "data-public/pixels/haadf-stem-02.npy": "30c10ecb613e19759f4ac54c4f4de8b8a21e3155d37db564b4d90ebf451a2209",
  "data-public/pixels/kpfm-01.npy": "b083f1004fd2ac19afc714aca4ab04683d945ffc60d693c58a8ec86e9afd07f6",
  "data-public/pixels/kpfm-02.npy": "97526b9ace96288af9c236d29e6c527a39afd9952b0dabcd5b4dc90e295cf2ac",
  "data-public/pixels/pfm-amplitude-01.npy": "1ec1b44eca84500711eac6f5268c55e4d847a2f83dc3db22ab9596c954bcc0f4",
  "data-public/pixels/pfm-amplitude-02.npy": "8334d87cd885219ebfea7f492b8ef59902abcf7f5521553a056c7e3131b38251",
  "data-public/pixels/topography-01.npy": "393e438f6c95f957f8a35e1e480a6351ed94890dffdb8a66ad137ca1a56145d3",
  "data-public/pixels/topography-02.npy": "b51492dbf354c1c5a44db790468c8c7d39c291947205c6ca0717acd78f4fa5bb",
  "examples/frontend/respuestas/benchmark.json": "4f4f9dd17053b4d135ecc5a54c8bedf847d47b559739c37dc79d69ea3f97bfce",
  "examples/frontend/respuestas/predict.json": "9946f9817d5d0d36d36b7602cde1ed1530a43bc0e2e2ac6c8ff64e0b0b65c1cf",
  "examples/frontend/respuestas/samples.json": "996656944bb8b56fc41ffa1a875b4d5976fd5af4655e8de248c00e446fab8ae5"
}

let removed = 0
let skipped = 0
for (const [name, expected] of Object.entries(originals)) {
  const path = join(root, name)
  try {
    const info = await lstat(path)
    if (info.isFile() && info.size <= 1_000_000 && await realpath(dirname(path)) === dirname(path)) {
      const bytes = await readFile(path)
      const data = name.endsWith('.json') ? bytes.toString('utf8').replaceAll('\r\n', '\n') : bytes
      if (createHash('sha256').update(data).digest('hex') === expected) {
        await unlink(path)
        removed++
        continue
      }
    }
    skipped++
    console.warn('Se conserva un archivo modificado o enlazado:', name)
  } catch (error) {
    if (error.code !== 'ENOENT') throw error
  }
}
for (const relative of ['data-public/pixels', 'data-public', 'examples/frontend/respuestas']) {
  const path = join(root, relative)
  try {
    if (await realpath(path) === path) await rmdir(path)
  } catch (error) {
    if (!['ENOENT','ENOTEMPTY','EEXIST','ENOTDIR'].includes(error.code)) throw error
  }
}
console.log('Archivos anteriores retirados:', removed, '· Modificados que se conservaron:', skipped)
