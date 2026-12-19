import { test } from 'node:test'
import assert from 'node:assert/strict'
import sharp from 'sharp'
import predict from '../api/predict.js'
import { decodeImage } from '../utils/imageConverter.js'

process.env.FRONT_PUBLIC = 'true'

function upload(file, extension) {
  const body = new FormData()
  body.set('image', new Blob([file], { type: 'image/' + extension }), 'microscopia.' + extension)
  body.set('mask_type', 'random_lines')
  return predict.fetch(new Request('https://local.test/api/predict', { method: 'POST', body }))
}

test('La API reconstruye PNG RGB, PNG con paleta, PNG transparente, TIFF, JPEG y WebP', async () => {
  const data = Buffer.alloc(256 * 256 * 4)
  for (let i = 0; i < 256 * 256; i++) {
    data[i * 4] = i % 256
    data[i * 4 + 1] = i >> 8
    data[i * 4 + 2] = 15
    data[i * 4 + 3] = i % 7 === 0 ? 0 : 255
  }
  const input = sharp(data, { raw: { width: 256, height: 256, channels: 4 } })
  const rgb = input.clone().removeAlpha()
  const palette = await input.clone().png({ palette: true, colours: 32 }).toBuffer()
  assert.equal((await sharp(palette).metadata()).isPalette, true)
  const cases = [
    ['png', await rgb.clone().png().toBuffer()],
    ['png', palette],
    ['png', await input.clone().png().toBuffer()],
    ['tiff', await rgb.clone().resize(576, 460, { fit: 'fill' }).tiff().toBuffer()],
    ['jpeg', await rgb.clone().resize(140, 96, { fit: 'fill' }).jpeg().toBuffer()],
    ['webp', await input.clone().resize(400, 600, { fit: 'fill' }).webp().toBuffer()]
  ]
  for (const [extension, file] of cases) {
    const response = await upload(file, extension)
    const result = await response.json()
    assert.equal(response.status, 200, result.error || extension)
    assert.equal(result.has_ground_truth, true)
    assert.equal(result.sample_id, null)
    assert.ok(result.max > result.min)
    assert.ok(Number.isFinite(result.metrics.rmse))
    const pixels = await decodeImage(Buffer.from(result.mean_image, 'base64'))
    assert.equal(pixels.length, 256 * 256)
  }
})

test('La carga multipart devuelve un error claro si la imagen está truncada', async () => {
  const response = await upload(Buffer.from('89504e470d0a1a0a', 'hex'), 'png')
  assert.equal(response.status, 422)
  assert.match((await response.json()).error, /No se pudo leer/)
})

test('El máximo de 3 MiB excluye las cabeceras del formulario y se aplica a los archivos', async () => {
  const near = Buffer.alloc(3 * 1024 * 1024)
  const jpeg = await sharp({ create: { width: 256, height: 256, channels: 3, background: '#7950da' } }).jpeg().toBuffer()
  jpeg.copy(near)
  const valid = await upload(near, 'jpeg')
  assert.equal(valid.status, 200)
  const oversized = await upload(Buffer.concat([near, Buffer.alloc(1)]), 'jpeg')
  assert.equal(oversized.status, 413)
})
