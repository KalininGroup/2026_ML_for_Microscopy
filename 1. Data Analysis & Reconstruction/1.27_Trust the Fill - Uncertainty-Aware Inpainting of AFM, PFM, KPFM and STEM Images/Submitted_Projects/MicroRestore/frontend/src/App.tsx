import { useEffect, useRef, useState } from 'react'
import { api, API_URL } from './services/api'
import { ApiError, type Catalog, type Sample, type Modality, type Prediction } from './services/microrestore'
import { MASK_LABELS, MODALITY_LABELS, type RealMaskType } from './services/labels'
import { tr, useLang } from './services/i18n'
import { loadCatalog, predictionInput, recognizePreview } from './services/catalog'
import type { InputMode, Source, View } from './services/types'
import Navbar from './components/Navbar'
import InputPanel from './components/InputPanel'
import ResultTabs from './components/ResultTabs'
import Benchmark from './components/Benchmark'
import Gallery from './components/Gallery'
import Landing from './components/Landing'
import FieldCanvas from './components/FieldCanvas'
import { btn } from './components/ui'

type RunState =
  | { status: 'idle' }
  | { status: 'loading'; result?: Prediction }
  | { status: 'error'; message: string }
  | { status: 'success'; result: Prediction }

function downloadJson(result: Prediction) {
  // Se omiten las imágenes y matrices para que el JSON sea legible.
  const rest = Object.fromEntries(Object.entries(result).filter(([k]) => !k.endsWith('_image') && k !== 'matrices'))
  const blob = new Blob([JSON.stringify(rest, null, 2)], { type: 'application/json' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `${result.sample_id ?? 'imagen'}-${result.mask_kind ?? result.mask_type}-resultado.json`
  a.click()
  URL.revokeObjectURL(url)
}

// Panel derecho antes de reconstruir: vista previa de la muestra elegida o ayuda para subir un archivo.
function Preview({ source, mode }: { source: Source; mode: InputMode }) {
  if (mode === 'file' || source.kind !== 'sample') {
    return (
      <div className="relative max-w-lg text-left">
        <h2 className="font-display text-xl font-semibold text-ink-50">{tr('Reconstruir tu imagen', 'Reconstruct your image')}</h2>
        <div className="mt-3 space-y-2.5 text-sm text-ink-300">
          <p>
            {tr(
              'La app convierte las imágenes a escala de grises y las ajusta a 256 × 256 sin recortar. Las transparencias y los márgenes se rellenan de negro.',
              'The app converts images to grayscale and fits them to 256 × 256 without cropping. Transparency and margins are filled with black.',
            )}
          </p>
          <p>
            {tr(
              'Para conservar los valores de una matriz, usa NPY de 256 × 256. Si contiene NaN, se reconstruyen esos huecos; en una imagen completa se aplica la máscara que elijas.',
              'To keep the values of a matrix, use a 256 × 256 NPY. If it contains NaN, those gaps are reconstructed; for a complete image, the mask you choose is applied.',
            )}
          </p>
          <p>
            {tr('Para las imágenes del reto abre ', 'For the challenge images open ')}
            <strong className="text-signal">{tr('Reto 1.27', 'Challenge 1.27')}</strong>
            {tr(' y elige la muestra: así usas sus mediciones y su máscara original.', ' and pick a sample: that way you use its measurements and original mask.')}
          </p>
        </div>
      </div>
    )
  }

  const { sample } = source
  return (
    <div className="relative grid w-full max-w-3xl items-center gap-6 text-left sm:grid-cols-[minmax(10rem,18rem)_1fr]">
      <img
        className="mx-auto aspect-square w-full max-w-72 rounded-lg border border-ink-700 [image-rendering:pixelated]"
        src={sample.thumbnail}
        alt={`Vista previa de ${sample.name}`}
      />
      <div className="min-w-0">
        <p className="font-mono text-xs tracking-wide text-signal uppercase">{tr('Reto 1.27 · vista previa', 'Challenge 1.27 · preview')}</p>
        <h2 className="mt-1 font-display text-2xl font-semibold text-ink-50">{MODALITY_LABELS[sample.modality]}</h2>
        <p className="mt-1 font-mono text-xs wrap-anywhere text-ink-300">
          {sample.id} · {MASK_LABELS[sample.mask_type]} · {(sample.missing_fraction * 100).toFixed(1)} % {tr('faltante', 'missing')}
        </p>
        <p className="mt-4 max-w-prose text-sm text-ink-200">
          {tr('El azul indica los píxeles que faltan. Cada muestra ya incluye su máscara. Pulsa ', 'Blue marks the missing pixels. Every sample already includes its mask. Press ')}
          <strong>{tr('Reconstruir', 'Reconstruct')}</strong>
          {tr(' para estimar los valores faltantes y su incertidumbre.', ' to estimate the missing values and their uncertainty.')}
        </p>
        <p className="mt-3 max-w-prose text-xs text-ink-400">
          {tr('El servidor del reto conserva la imagen completa y calcula la puntuación oficial por separado.', 'The challenge server keeps the full image and computes the official score separately.')}
        </p>
      </div>
    </div>
  )
}

export default function App() {
  // Suscribe toda la app al idioma: al cambiarlo se vuelve a renderizar el árbol.
  useLang()
  const [mode, setMode] = useState<InputMode>('official')
  const [view, setView] = useState<View>('home')
  const [catalog, setCatalog] = useState<Catalog | null>(null)
  const [catalogError, setCatalogError] = useState('')
  const [attempt, setAttempt] = useState(0)
  const [selected, setSelected] = useState<Sample | null>(null)
  const [upload, setUpload] = useState<File | null>(null)
  const [modality, setModality] = useState<Modality | ''>('')
  // undefined usa la máscara generada. null espera la máscara propia elegida por el usuario.
  const [ownMask, setOwnMask] = useState<File | null | undefined>(undefined)
  const [recognizedName, setRecognizedName] = useState('')
  const [checkedUpload, setCheckedUpload] = useState<File | null>(null)
  const checking = !!(upload && upload !== checkedUpload && !catalogError && view === 'viewer' &&
    upload.size > 0 && upload.size <= 3 * 1024 ** 2 && (upload.type === 'image/png' || /\.png$/i.test(upload.name)))
  const sample = selected ?? catalog?.samples.afm_height[0]
  const source: Source = mode === 'official' && sample
    ? { kind: 'sample', sample }
    : upload ? { kind: 'file', file: upload, name: upload.name } : { kind: 'none' }
  const [maskType, setMaskType] = useState<RealMaskType>('random_lines')
  const [percentage, setPercentage] = useState(20)
  const [seed, setSeed] = useState(42)
  const [job, setJob] = useState<RunState>({ status: 'idle' })
  const controller = useRef<AbortController | null>(null)

  useEffect(() => {
    const ctrl = new AbortController()
    loadCatalog(api, ctrl.signal)
      .then((data) => {
        if (!ctrl.signal.aborted) setCatalog(data)
      })
      .catch(() => {
        if (!ctrl.signal.aborted) setCatalogError(tr('No se pudo abrir el catálogo de 122 imágenes. Comprueba la conexión y vuelve a intentarlo.', 'The 122-image catalog could not be opened. Check your connection and try again.'))
      })
    return () => ctrl.abort()
  }, [attempt])

  useEffect(() => {
    if (!checking || !upload) return
    const ctrl = new AbortController()
    const timer = window.setTimeout(() => {
      ctrl.abort()
      setCheckedUpload(upload)
    }, 3000)
    // Espera brevemente si se seleccionó la imagen antes de cargar el índice.
    if (catalog) {
      recognizePreview(upload, catalog, ctrl.signal)
        .catch(() => undefined) // Sin Web Crypto o sin el índice se conserva la subida normal.
        .then((match) => {
          window.clearTimeout(timer)
          if (ctrl.signal.aborted) return
          if (!match) {
            setCheckedUpload(upload)
            return
          }
          setOwnMask(undefined)
          setModality('')
          setRecognizedName(upload.name)
          setSelected(match)
          setUpload(null)
          setMode('official')
        })
    }
    return () => {
      window.clearTimeout(timer)
      ctrl.abort()
    }
  }, [checking, upload, catalog])

  useEffect(() => () => controller.current?.abort(), [])

  function resetPrediction() {
    controller.current?.abort()
    setJob({ status: 'idle' })
  }

  function changeMode(next: InputMode) {
    if (next === mode) return
    resetPrediction()
    setUpload(null)
    setRecognizedName('')
    setOwnMask(undefined)
    setModality('')
    setCheckedUpload(null)
    setMode(next)
  }

  function chooseSource(value: Source) {
    resetPrediction()
    setRecognizedName('')
    setOwnMask(undefined)
    setModality('')
    setCheckedUpload(null)
    if (value.kind === 'sample') {
      setSelected(value.sample)
      setMode('official')
    }
    setUpload(value.kind === 'file' ? value.file : null)
  }

  function openFromGallery(sample: Sample) {
    const original = { kind: 'sample' as const, sample }
    chooseSource(original)
    setView('viewer')
    void run(original)
  }

  async function run(active: Source = source) {
    if (active.kind === 'none' || (active.kind === 'file' && (checking || ownMask === null))) return
    controller.current?.abort()
    const ctrl = new AbortController()
    controller.current = ctrl
    // Al repetir la misma reconstrucción se mantiene el resultado anterior atenuado.
    setJob((prev) => ({ status: 'loading', result: prev.status === 'success' ? prev.result : undefined }))
    const input = predictionInput(active, maskType, percentage, seed, modality, ownMask ?? undefined)
    try {
      const result = await api.predict(input, ctrl.signal)
      if (ctrl.signal.aborted) return
      if (active.kind === 'sample' && (result.synthetic !== false || result.has_ground_truth !== false ||
          result.mask_kind !== active.sample.mask_kind || result.sample_id !== active.sample.id)) {
        setJob({ status: 'error', message: tr('El resultado no corresponde a la muestra elegida. Actualiza el backend con las 122 imágenes del reto.', 'The result does not match the selected sample. Update the backend with the 122 challenge images.') })
        return
      }
      setJob({ status: 'success', result })
    } catch (e) {
      if (ctrl.signal.aborted) return
      let message = import.meta.env.DEV
        ? tr(`No se pudo contactar con el backend en ${API_URL}. ¿Está corriendo (npm start en backend/)?`, `Could not reach the backend at ${API_URL}. Is it running (npm start in backend/)?`)
        : tr('No hubo respuesta del servicio. Inténtalo de nuevo en unos segundos.', 'The service did not respond. Try again in a few seconds.')
      if (e instanceof ApiError) {
        if (active.kind === 'sample' && [400, 404, 422, 503].includes(e.status)) {
          message = tr('El backend no pudo abrir esta muestra. Comprueba que esté desplegada la versión con las 122 imágenes y sus máscaras.', 'The backend could not open this sample. Make sure the version with the 122 images and their masks is deployed.')
        } else if (active.kind === 'file' && /monocanal, sin paleta|Usa un archivo PNG, TIFF o NPY válido/.test(e.message)) {
          message = tr('La versión anterior del backend sigue activa. Actualiza el backend para convertir automáticamente las imágenes a escala de grises.', 'The previous backend version is still active. Update the backend to convert images to grayscale automatically.')
        } else {
          message = e.message
        }
      }
      setJob({ status: 'error', message })
    }
  }

  const shown = job.status === 'success' || job.status === 'loading' ? job.result : undefined

  return (
    <div className="relative min-h-screen overflow-x-clip bg-ink-950 text-ink-100">
      {/* Fondo: halos de color y una cuadrícula que se desvanece. */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 bg-[radial-gradient(56rem_30rem_at_10%_-10%,rgb(124_92_255/0.10),transparent),radial-gradient(48rem_28rem_at_100%_0%,rgb(24_212_255/0.08),transparent),radial-gradient(40rem_24rem_at_60%_110%,rgb(255_45_120/0.03),transparent)]"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 bg-[linear-gradient(rgb(255_255_255/0.03)_1px,transparent_1px),linear-gradient(90deg,rgb(255_255_255/0.03)_1px,transparent_1px)] bg-size-[44px_44px] [mask-image:linear-gradient(to_bottom,black,transparent_65%)]"
      />
      <div className="relative z-10">
        <Navbar view={view} onView={setView} />

        <div className="mx-auto max-w-350 px-5">
          {view === 'home' && <Landing onView={setView} />}

          <div hidden={view !== 'benchmark'} className="pt-4 pb-4">
            <Benchmark />
          </div>

          {view === 'gallery' && (
            <div className="pt-4 pb-16">
              <Gallery catalog={catalog} onOpen={openFromGallery} />
            </div>
          )}

          {/* La herramienta ocupa exactamente la pantalla en escritorio: sin scroll de página. */}
          <main
            className="grid gap-4 pt-4 pb-6 lg:h-[calc(100dvh-3.75rem)] lg:grid-cols-[340px_minmax(0,1fr)] lg:pb-4"
            hidden={view !== 'viewer'}
          >
            <InputPanel
              mode={mode}
              onMode={changeMode}
              catalog={catalog}
              catalogError={catalogError}
              onRetryCatalog={() => {
                setCatalogError('')
                setAttempt((n) => n + 1)
              }}
              source={source}
              onSource={chooseSource}
              maskType={maskType}
              onMaskType={(value) => {
                resetPrediction()
                setMaskType(value)
              }}
              percentage={percentage}
              onPercentage={(value) => {
                resetPrediction()
                setPercentage(value)
              }}
              seed={seed}
              onSeed={(value) => {
                resetPrediction()
                setSeed(value)
              }}
              checking={checking}
              recognizedName={recognizedName}
              modality={modality}
              onModality={(value) => {
                resetPrediction()
                setModality(value)
              }}
              ownMask={ownMask}
              onOwnMask={(value) => {
                resetPrediction()
                setOwnMask(value)
              }}
              onRun={() => void run()}
              running={job.status === 'loading'}
            />

            <div aria-live="polite" className="min-h-0 min-w-0">
              {shown ? (
                <ResultTabs result={shown} busy={job.status === 'loading'} onDownload={() => downloadJson(shown)} />
              ) : (
                <section className="relative flex h-full min-h-80 flex-col items-center justify-center gap-4 overflow-hidden rounded-xl border border-white/10 bg-ink-900/80 p-8 text-center">
                  <FieldCanvas className="pointer-events-none absolute inset-0 h-full w-full opacity-20" />
                  {job.status === 'error' ? (
                    <div className="relative max-w-md" role="alert">
                      <h2 className="font-display text-lg font-semibold text-heat-500">{tr('No se pudo reconstruir', 'Reconstruction failed')}</h2>
                      <p className="mt-2 text-sm text-ink-200">{job.message}</p>
                      <button type="button" className={`${btn} mt-4`} onClick={() => void run()}>
                        {tr('Reintentar', 'Retry')}
                      </button>
                    </div>
                  ) : job.status === 'loading' ? (
                    <div className="relative max-w-md">
                      <h2 className="font-display text-xl font-semibold text-ink-50">{tr('Reconstruyendo…', 'Reconstructing…')}</h2>
                      <p className="mt-2 text-sm text-ink-300">{tr('Calculando la media, la incertidumbre y su calibración. Tarda unos segundos.', 'Computing the mean, the uncertainty and its calibration. This takes a few seconds.')}</p>
                    </div>
                  ) : (
                    <Preview source={source} mode={mode} />
                  )}
                </section>
              )}
            </div>
          </main>
        </div>
      </div>
    </div>
  )
}
