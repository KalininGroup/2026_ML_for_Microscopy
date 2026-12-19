/** Intercambio de matrices científicas. Las vistas PNG son solo para visualizar. */
import { endianness } from 'node:os'
import sharp from 'sharp'

class FormatError extends Error {}

const SIDE = 256
const COUNT = SIDE ** 2
const MAX_PHOTO_PIXELS = 4096 ** 2
const NPY = Buffer.from([0x93, 78, 85, 77, 80, 89])
const PNG = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10])
const TIFF = ['49492a00', '4d4d002a']
const DIM_ERROR = 'La matriz debe tener exactamente 256 × 256 píxeles.'

// Nunca se evalúa código ni se deserializan objetos de Python.
function readNpy(bytes) {
  const version = bytes[6]
  if (bytes.length < 12 || ![1, 2, 3].includes(version) || bytes[7] !== 0) {
    throw new FormatError('Versión de NPY incompatible o archivo truncado.')
  }
  const start = version === 1 ? 10 : 12
  const length = version === 1 ? bytes.readUInt16LE(8) : bytes.readUInt32LE(8)
  const offset = start + length
  if (!length || length > 8192 || offset > bytes.length) throw new FormatError('Cabecera NPY inválida.')
  const header = bytes.toString('latin1', start, offset).trim()
  if (!header.startsWith('{') || !header.endsWith('}')) throw new FormatError('Cabecera NPY inválida.')
  const fields = new Map()
  const parts = header.slice(1, -1).replace(/\(\s*256\s*,\s*256\s*,?\s*\)/, '(256x256)').split(',')
  for (const part of parts) {
    if (!part.trim()) continue
    const entry = part.trim().match(/^['"](descr|fortran_order|shape)['"]\s*:\s*(.+)$/)
    if (!entry || fields.has(entry[1])) throw new FormatError('Se esperaba una matriz NPY simple de 256 × 256.')
    fields.set(entry[1], entry[2])
  }
  if (fields.get('shape') !== '(256x256)') throw new FormatError(DIM_ERROR)
  const order = fields.get('fortran_order')
  if (!['True', 'False'].includes(order)) throw new FormatError('Orden de memoria NPY inválido.')
  const dtype = fields.get('descr')?.match(/^['"]([<>|=]?)(b1|[ui][1248]|f[48])['"]$/)
  if (!dtype) throw new FormatError('Usa un NPY de tipo numérico real o booleano, sin objetos.')
  const [, endian, type] = dtype
  const width = Number(type[1])
  if (width !== 1 && endian === '|') throw new FormatError('Orden de bytes NPY inválido.')
  if (bytes.length !== offset + COUNT * width) throw new FormatError('Los datos NPY no coinciden con la cabecera.')
  const le = endian === '<' || (endian !== '>' && endianness() === 'LE')
  const method = {
    b1: 'getUint8', u1: 'getUint8', u2: 'getUint16', u4: 'getUint32', u8: 'getBigUint64',
    i1: 'getInt8', i2: 'getInt16', i4: 'getInt32', i8: 'getBigInt64', f4: 'getFloat32', f8: 'getFloat64'
  }[type]
  const view = new DataView(bytes.buffer, bytes.byteOffset + offset, COUNT * width)
  const result = new Float64Array(COUNT)
  for (let i = 0; i < COUNT; i++) {
    const value = Number(view[method](i * width, le))
    if (width === 8 && type !== 'f8' && !Number.isSafeInteger(value)) {
      throw new FormatError('La matriz tiene enteros de 64 bits que perderían precisión en JavaScript.')
    }
    const index = order === 'True' ? (i % SIDE) * SIDE + Math.floor(i / SIDE) : i
    result[index] = type === 'b1' ? Number(value !== 0) : value
  }
  return result
}

// libvips puede leer solo el fotograma inicial de un APNG. El bloque acTL
// precede al primer IDAT y declara cuántos fotogramas contiene.
function animatedPng(bytes) {
  for (let i = PNG.length; i + 12 <= bytes.length; i += 12 + bytes.readUInt32BE(i)) {
    const type = bytes.toString('ascii', i + 4, i + 8)
    if (type === 'IDAT' || type === 'IEND') return false
    if (type === 'acTL') return bytes.readUInt32BE(i + 8) > 1
  }
  return false
}

async function raster(bytes, generated, photo) {
  const image = sharp(bytes, { ignoreIcc: true, limitInputPixels: generated || photo ? MAX_PHOTO_PIXELS : COUNT })
  const meta = await image.metadata()
  if ((meta.pages ?? 1) !== 1 || (meta.format === 'png' && animatedPng(bytes))) {
    throw new FormatError('Selecciona una imagen estática de una sola página.')
  }
  if (generated) {
    const gray = await image.removeAlpha().resize(SIDE, SIDE, { fit: 'fill' })
      .toColourspace('b-w').raw({ depth: 'uchar' }).toBuffer()
    return Float64Array.from(gray)
  }
  const square = meta.width === SIDE && meta.height === SIDE
  const mono = meta.channels === 1 && ['b-w', 'grey16'].includes(meta.space) && !meta.isPalette && !meta.hasAlpha
  // Mantener los datos monocanal nativos de microscopía en el camino sin pérdidas.
  // Las fotos se encajan completas en el lienzo, incluso si tienen transparencia.
  if (photo && !(square && mono && ['png', 'tiff'].includes(meta.format))) {
    const deep = meta.depth === 'ushort'
    const { data, info } = await image.autoOrient().flatten({ background: '#000' })
      .resize(SIDE, SIDE, { fit: 'contain', background: '#000' })
      .toColourspace(deep ? 'grey16' : 'b-w')
      .raw({ depth: deep ? 'ushort' : 'uchar' }).toBuffer({ resolveWithObject: true })
    if (info.channels !== 1 || info.width !== SIDE || info.height !== SIDE) throw new FormatError(DIM_ERROR)
    return Float64Array.from(deep ? new Uint16Array(data.buffer, data.byteOffset, COUNT) : data)
  }
  if (!square) throw new FormatError(DIM_ERROR)
  if (!mono) {
    throw new FormatError('Usa PNG o TIFF monocanal, sin paleta, transparencia ni color.')
  }
  const Type = {
    uchar: Uint8Array, char: Int8Array, ushort: Uint16Array, short: Int16Array,
    uint: Uint32Array, int: Int32Array, float: Float32Array, double: Float64Array
  }[meta.depth]
  if (!Type) throw new FormatError('Tipo de muestra no admitido. Exporta la imagen a NPY.')
  // Conservar el espacio y la profundidad del archivo evita reducir PNG de 16 bits a 8.
  const { data, info } = await image.toColourspace(meta.space)
    .raw({ depth: meta.depth }).toBuffer({ resolveWithObject: true })
  if (info.channels !== 1 || data.byteLength !== COUNT * Type.BYTES_PER_ELEMENT) {
    throw new FormatError('Profundidad de imagen incompatible. Exporta los valores originales a NPY.')
  }
  const raw = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength)
  return Float64Array.from(new Type(raw))
}

/** La adaptación fotográfica se habilita únicamente para imágenes de /api/predict. */
export async function decodeImage(buffer, { mask = false, generated = false, photo = false } = {}) {
  if (!(buffer instanceof Uint8Array) || !buffer.length) throw new FormatError('Falta el archivo de imagen.')
  const bytes = Buffer.from(buffer.buffer, buffer.byteOffset, buffer.byteLength)
  const npy = bytes.subarray(0, NPY.length).equals(NPY)
  const png = bytes.subarray(0, PNG.length).equals(PNG)
  const tif = TIFF.includes(bytes.toString('hex', 0, 4))
  const jpg = bytes.toString('hex', 0, 3) === 'ffd8ff'
  const webp = bytes.toString('latin1', 0, 4) === 'RIFF' && bytes.toString('latin1', 8, 12) === 'WEBP'
  const adapt = photo && !mask && !generated
  if (generated ? !(png || jpg || webp) : !(png || tif || npy || (adapt && (jpg || webp)))) {
    if (generated) throw new FormatError('Gemini debe devolver un PNG, JPEG o WebP.')
    throw new FormatError(adapt ? 'Elige una imagen PNG, TIFF, JPEG o WebP, o una matriz NPY.' : 'Usa un archivo PNG, TIFF o NPY válido.')
  }
  let values
  try {
    values = npy ? readNpy(bytes) : await raster(bytes, generated, adapt)
  } catch (error) {
    if (error instanceof FormatError) throw error
    if (adapt) throw new FormatError('No se pudo leer la imagen. Verifica que esté completa y tenga como máximo 16 777 216 píxeles.')
    throw new FormatError(generated ? 'La imagen de Gemini está dañada o excede los límites.' : 'Imagen no válida. Verifica el formato y el tamaño de 256 × 256.')
  }
  if (values.length !== COUNT) throw new FormatError(DIM_ERROR)
  if (mask) {
    if (values.some(v => !Number.isFinite(v) || v < 0)) throw new FormatError('La máscara necesita ceros y valores positivos finitos.')
    return Uint8Array.from(values, v => Number(v > 0))
  }
  if (values.some(v => !Number.isFinite(v) && !(npy && Number.isNaN(v)))) {
    throw new FormatError('Solo se admite NaN en los huecos de un archivo NPY. No se admite infinito.')
  }
  return values
}

// Negro, violeta, rojo, naranja, amarillo. El cero coincide con las zonas observadas.
const RAMP = [[0, 0, 0], [77, 19, 121], [178, 50, 102], [247, 127, 66], [255, 246, 170]]
export async function renderPng(array, { mask = false, heat = false, range = null } = {}) {
  if (array.length !== COUNT) throw new FormatError(DIM_ERROR)
  let [min, max] = range ?? [heat ? 0 : Infinity, -Infinity]
  if (!range && !mask) {
    for (const v of array) {
      if (!Number.isFinite(v)) continue
      if (v < min) min = v
      if (v > max) max = v
    }
  }
  const channels = heat && !mask ? 3 : 1
  const pixels = Buffer.alloc(COUNT * channels)
  for (let i = 0; i < COUNT; i++) {
    const value = array[i]
    if (!Number.isFinite(value)) continue
    if (mask) {
      pixels[i] = value > 0 ? 255 : 0
      continue
    }
    const t = max > min ? Math.min(1, Math.max(0, (value - min) / (max - min))) : (heat ? 0 : 0.5)
    if (heat) {
      const p = t * (RAMP.length - 1)
      const a = Math.min(RAMP.length - 2, Math.floor(p))
      for (let c = 0; c < 3; c++) {
        pixels[i * 3 + c] = Math.round(RAMP[a][c] + (p - a) * (RAMP[a + 1][c] - RAMP[a][c]))
      }
    } else pixels[i] = Math.round(t * 255)
  }
  const out = sharp(pixels, { raw: { width: SIDE, height: SIDE, channels } })
  if (channels === 1) out.toColourspace('b-w')
  return out.png().toBuffer()
}

/** NPY 1.0 compatible con numpy.load(archivo, allow_pickle=False). */
export function toNpy(array) {
  if (array.length !== COUNT) throw new FormatError(DIM_ERROR)
  const octets = array instanceof Uint8Array
  const dtype = octets ? '|u1' : '<f8'
  const header = "{'descr': '" + dtype + "', 'fortran_order': False, 'shape': (256, 256), }"
  const out = Buffer.alloc(128 + COUNT * (octets ? 1 : 8))
  NPY.copy(out)
  out[6] = 1
  out.writeUInt16LE(118, 8)
  out.write(header.padEnd(117, ' ') + '\n', 10, 'ascii')
  if (octets) out.set(array, 128)
  else for (let i = 0; i < COUNT; i++) out.writeDoubleLE(array[i], 128 + 8 * i)
  return out
}
