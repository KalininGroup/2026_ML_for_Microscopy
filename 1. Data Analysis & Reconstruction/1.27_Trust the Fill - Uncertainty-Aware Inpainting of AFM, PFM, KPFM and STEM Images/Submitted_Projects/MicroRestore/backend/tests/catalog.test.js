import { createHash } from 'node:crypto'
import test from 'node:test'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import { fileURLToPath } from 'node:url'
import { existsSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { catalog, loadSample, MODALITIES } from '../services/catalog.js'
import { buildOfficial } from '../scripts/catalog-official.js'

test('El único catálogo contiene las 122 mediciones y miniaturas del reto', async () => {
  const data = catalog()
  assert.equal(data.collection, 'official')
  assert.equal(data.synthetic, false)
  assert.deepEqual(Object.keys(data.samples), MODALITIES)
  const all = Object.values(data.samples).flat()
  assert.equal(new Set(all.map(row => row.id)).size, 122)
  assert.equal(data.total, 122)
  assert.ok(Buffer.byteLength(JSON.stringify(data)) < 4_500_000)
  for (const info of all) {
    assert.match(info.id, /^[a-z_]+_[0-9]{4}$/)
    assert.equal(info.synthetic, false)
    assert.match(info.thumbnail, /^data:image\/png;base64,/)
    const thumb = await sharp(Buffer.from(info.thumbnail.split(',')[1], 'base64')).metadata()
    assert.deepEqual([thumb.width, thumb.height], [96, 96])
    const item = await loadSample(info.id)
    assert.deepEqual(item.info, info)
    assert.equal(item.pixels.length, 65536)
    assert.ok(item.missing > 0 && item.missing < 65536)
  }
})

test('Los ID anteriores, desconocidos y las rutas de archivo nunca cargan una muestra', async () => {
  for (const id of ['afm-height-01', 'kpfm-02', '../index', '../../.env', 'constructor', null, 'no-existe', []]) {
    assert.equal(await loadSample(id), null)
  }
})

test('El catálogo incluido en el frontend y el del backend tienen la misma procedencia y los mismos ID', async t => {
  const path = new URL('../../frontend/public/reto-127/', import.meta.url)
  if (!existsSync(new URL('../../frontend/package.json', import.meta.url))) return t.skip('Repositorio independiente del backend')
  const ui = JSON.parse(await readFile(new URL('index.json', path)))
  const views = JSON.parse(await readFile(new URL('vistas.json', path)))
  assert.deepEqual(ui, catalog())
  assert.deepEqual([...new Set(Object.values(views))].sort(), Object.values(ui.samples).flat().map(s => s.id).sort())
  assert.ok(Object.keys(views).every(k => /^[a-f0-9]{64}$/.test(k)))
  const panels = new URL('../../output/imagenes_oficiales/', import.meta.url)
  if (existsSync(panels)) {
    for (const s of Object.values(ui.samples).flat()) {
      const png = await readFile(new URL(`${s.dataset}/${s.id}/masked.png`, panels))
      assert.equal(views[createHash('sha256').update(png).digest('hex')], s.id)
    }
  }
})

test('El constructor rechaza una carpeta sin los datos oficiales', async () => {
  await assert.rejects(buildOfficial(fileURLToPath(new URL('./', import.meta.url))), /ENOENT/)
})
