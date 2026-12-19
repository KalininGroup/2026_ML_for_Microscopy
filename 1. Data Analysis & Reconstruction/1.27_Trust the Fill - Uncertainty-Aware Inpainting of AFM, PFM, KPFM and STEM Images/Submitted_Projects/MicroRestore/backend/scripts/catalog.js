// Regenera el catálogo y, si el frontend está en el mismo repo, actualiza sus miniaturas.
import { mkdir, rename, writeFile } from 'node:fs/promises'
import { existsSync } from 'node:fs'
import { buildOfficial } from './catalog-official.js'

if (import.meta.main) {
  const index = await buildOfficial()
  const contents = JSON.stringify(index)
  const destinations = [new URL('../reto-127/', import.meta.url)]
  if (existsSync(new URL('../../frontend/package.json', import.meta.url))) {
    destinations.push(new URL('../../frontend/public/reto-127/', import.meta.url))
  }
  for (const dir of destinations) {
    await mkdir(dir, { recursive: true })
    const temp = new URL('index.' + process.pid + '.tmp', dir)
    await writeFile(temp, contents)
    await rename(temp, new URL('index.json', dir))
  }
  console.log('Catálogo actualizado con %d imágenes y sus máscaras. Índices escritos: %d.', index.total, destinations.length)
}
