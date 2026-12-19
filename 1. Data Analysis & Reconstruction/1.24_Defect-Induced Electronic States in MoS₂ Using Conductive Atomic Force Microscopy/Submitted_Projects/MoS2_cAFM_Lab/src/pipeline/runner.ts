import {
  BUNDLED_DATASET_MAP,
  MATPLOTLIB_PLOT_CROP,
  type RawScanAsset,
} from '../data/manifest';
import { invertHotColormap, parseScanFilename } from './dsp';
import {
  HACKATHON_DATASET_PRESETS,
  inferHackathonBiasFromFileNumber,
  type HackathonDatasetId,
} from './ibwParser';
import type { BiasPairInput, BundledDatasetId, DecodedScanFrame } from './types';

export const ANALYSIS_GRID_SIZE = 128; // Power of 2 for exact 2D Radix-2 FFT

export interface LoadedPngStack {
  pairs: BiasPairInput[];
  fovNm: number;
  detectedPresetId: HackathonDatasetId;
  label: string;
}

/**
 * Automatically detect the inner plot axes rectangle of a white-background matplotlib PNG
 * (handles 707x729 Dataset 1, 727x729 Datasets 3 & 4, and arbitrary user matplotlib exports).
 * Returns null if the image is already a borderless raw scan.
 */
function detectMatplotlibPlotBox(
  img: HTMLImageElement
): { x: number; y: number; width: number; height: number } | null {
  const w = img.naturalWidth;
  const h = img.naturalHeight;
  if (w < 200 || h < 200) return null;

  const probeCanvas = document.createElement('canvas');
  probeCanvas.width = w;
  probeCanvas.height = h;
  const ctx = probeCanvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return null;
  ctx.drawImage(img, 0, 0, w, h);
  const { data } = ctx.getImageData(0, 0, w, h);

  const isNearWhite = (px: number, py: number) => {
    const i = (py * w + px) * 4;
    return data[i] >= 242 && data[i + 1] >= 242 && data[i + 2] >= 242;
  };
  const isDarkSpine = (px: number, py: number) => {
    const i = (py * w + px) * 4;
    return data[i] < 60 && data[i + 1] < 60 && data[i + 2] < 60;
  };

  // Matplotlib figures always have crisp white outer corners
  if (!isNearWhite(4, 4) || !isNearWhite(w - 5, 4) || !isNearWhite(4, h - 5)) {
    return null;
  }

  // Scan inward along mid-height to find left and right axes borders
  const midY = Math.round(h * 0.44);
  const midX = Math.round(w * 0.56);

  // Confirm column at x has a vertical dark spine spanning >= 40% of image height
  const isVerticalSpine = (col: number) => {
    let dark = 0;
    const y0 = Math.round(h * 0.15);
    const y1 = Math.round(h * 0.75);
    for (let y = y0; y < y1; y += 2) {
      if (isDarkSpine(col, y)) dark++;
    }
    return dark >= (y1 - y0) * 0.35;
  };

  // Confirm row at y has a horizontal dark spine spanning >= 40% of image width
  const isHorizontalSpine = (row: number) => {
    let dark = 0;
    const x0 = Math.round(w * 0.25);
    const x1 = Math.round(w * 0.85);
    for (let x = x0; x < x1; x += 2) {
      if (isDarkSpine(x, row)) dark++;
    }
    return dark >= (x1 - x0) * 0.35;
  };

  let left = -1;
  for (let x = 20; x < w * 0.4; x++) {
    if (isDarkSpine(x, midY) && isVerticalSpine(x)) {
      left = x;
      break;
    }
  }
  let right = -1;
  for (let x = w - 2; x > w * 0.65; x--) {
    if (isDarkSpine(x, midY) && isVerticalSpine(x)) {
      right = x;
      break;
    }
  }
  let top = -1;
  for (let y = 10; y < h * 0.3; y++) {
    if (isDarkSpine(midX, y) && isHorizontalSpine(y)) {
      top = y;
      break;
    }
  }
  let bottom = -1;
  for (let y = h - 20; y > h * 0.6; y--) {
    if (isDarkSpine(midX, y) && isHorizontalSpine(y)) {
      bottom = y;
      break;
    }
  }

  if (left >= 0 && right > left + 100 && top >= 0 && bottom > top + 100) {
    // Inset by 2 px inside the black spine so border lines never pollute FFT or edge stats
    return {
      x: left + 2,
      y: top + 2,
      width: right - left - 3,
      height: bottom - top - 3,
    };
  }

  // Fallback for known 707x729 / 727x729 matplotlib template
  if (Math.abs(h - 729) <= 6 && w >= 700 && w <= 736) {
    return {
      x: MATPLOTLIB_PLOT_CROP.x,
      y: MATPLOTLIB_PLOT_CROP.y,
      width: MATPLOTLIB_PLOT_CROP.width,
      height: MATPLOTLIB_PLOT_CROP.height,
    };
  }

  return null;
}

/**
 * Load a single cAFM PNG image in the browser, automatically crop out matplotlib figure axes
 * (supporting Dataset 1 707x729, Datasets 3 & 4 727x729, and raw square scans),
 * downsample to 128x128, and invert the `hot` colormap to recover normalized current.
 */
async function decodePngAsset(
  asset: RawScanAsset,
  gridSize: number,
  cachedCropBox?: { x: number; y: number; width: number; height: number } | null
): Promise<{ frame: DecodedScanFrame | null; detectedBox: { x: number; y: number; width: number; height: number } | null }> {
  const meta = parseScanFilename(asset.filename, asset.url);
  if (!meta) return { frame: null, detectedBox: cachedCropBox ?? null };

  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.crossOrigin = 'anonymous';
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error(`Failed to load ${asset.filename}`));
    el.src = asset.url;
  });

  const cropBox =
    cachedCropBox !== undefined ? cachedCropBox : detectMatplotlibPlotBox(img);

  const canvas = document.createElement('canvas');
  canvas.width = gridSize;
  canvas.height = gridSize;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Canvas 2D context unavailable');

  if (cropBox) {
    ctx.drawImage(
      img,
      cropBox.x,
      cropBox.y,
      cropBox.width,
      cropBox.height,
      0,
      0,
      gridSize,
      gridSize
    );
  } else {
    ctx.drawImage(img, 0, 0, gridSize, gridSize);
  }

  const { data: rgba } = ctx.getImageData(0, 0, gridSize, gridSize);
  const scalar = new Float32Array(gridSize * gridSize);

  // Check if image is grayscale or hot-colormapped
  let colorSpread = 0;
  for (let i = 0; i < rgba.length; i += 16) {
    colorSpread += Math.abs(rgba[i] - rgba[i + 2]);
  }
  const isHotColor = colorSpread / (rgba.length / 16) > 15;

  for (let i = 0, p = 0; p < scalar.length; i += 4, p++) {
    if (isHotColor) {
      scalar[p] = invertHotColormap(rgba[i], rgba[i + 1], rgba[i + 2]);
    } else {
      scalar[p] = (0.299 * rgba[i] + 0.587 * rgba[i + 1] + 0.114 * rgba[i + 2]) / 255;
    }
  }

  return {
    frame: {
      meta,
      size: gridSize,
      data: scalar,
    },
    detectedBox: cropBox,
  };
}

/** Group decoded frames into (Scan 1, Scan 2) pairs per bias voltage, ordered descending (+2.0V -> -2.0V). */
export function groupIntoBiasPairs(frames: DecodedScanFrame[]): BiasPairInput[] {
  const byBias = new Map<number, DecodedScanFrame[]>();
  for (const frame of frames) {
    const key = Number(frame.meta.biasV.toFixed(3));
    const list = byBias.get(key) ?? [];
    list.push(frame);
    byBias.set(key, list);
  }

  const sortedBiases = Array.from(byBias.keys()).sort((a, b) => b - a);
  return sortedBiases.map((biasV) => {
    const list = byBias.get(biasV)!;
    list.sort((a, b) => a.meta.scanIndex - b.meta.scanIndex);
    list[0].meta.scanOrderInBias = 1;
    if (list[1]) list[1].meta.scanOrderInBias = 2;
    return {
      biasV,
      scan1: list[0],
      scan2: list[1] ?? null,
    };
  });
}

/** Infer UC Merced Dataset 1–4 preset and FOV from decoded scan indices. */
export function detectDatasetFromFrames(frames: DecodedScanFrame[]): {
  presetId: HackathonDatasetId;
  fovNm: number;
  label: string;
} {
  const hits = new Map<Exclude<HackathonDatasetId, 'custom'>, number>();
  for (const f of frames) {
    const match = inferHackathonBiasFromFileNumber(f.meta.scanIndex);
    if (match) {
      hits.set(match.datasetId, (hits.get(match.datasetId) ?? 0) + 1);
    }
  }
  let topId: HackathonDatasetId = 'custom';
  let topCnt = 0;
  for (const [id, cnt] of hits.entries()) {
    if (cnt > topCnt) {
      topCnt = cnt;
      topId = id;
    }
  }
  if (topId !== 'custom' && topCnt >= Math.max(1, Math.floor(frames.length * 0.5))) {
    const spec = HACKATHON_DATASET_PRESETS[topId];
    return {
      presetId: topId,
      fovNm: spec.fovNm,
      label: `UC Merced ${spec.label} · ${spec.fovNm}×${spec.fovNm} nm²`,
    };
  }
  return {
    presetId: 'custom',
    fovNm: MATPLOTLIB_PLOT_CROP.fovNm,
    label: `Uploaded PNG Stack (${frames.length} scans)`,
  };
}

/** Load and decode any of the 3 bundled real MoS2 cAFM PNG datasets (Dataset 1, Dataset 3, or Dataset 4). */
export async function loadBundledDataset(
  datasetId: BundledDatasetId = 'dataset1',
  onProgress?: (loaded: number, total: number) => void
): Promise<LoadedPngStack> {
  const spec = BUNDLED_DATASET_MAP[datasetId];
  const res = await loadAssetList(spec.assets, onProgress);
  return {
    ...res,
    fovNm: spec.fovNm,
    label: spec.label,
  };
}

/** Load and decode an arbitrary list of PNG assets (bundled or user-uploaded). */
export async function loadAssetList(
  assets: RawScanAsset[],
  onProgress?: (loaded: number, total: number) => void
): Promise<LoadedPngStack> {
  const decoded: DecodedScanFrame[] = [];
  const total = assets.length;
  let completed = 0;

  if (assets.length === 0) {
    throw new Error('No PNG files provided.');
  }

  // Detect matplotlib plot box once on the first image, then reuse across the uniform batch
  const firstRes = await decodePngAsset(assets[0], ANALYSIS_GRID_SIZE);
  completed++;
  onProgress?.(completed, total);
  if (firstRes.frame) decoded.push(firstRes.frame);
  const sharedCropBox = firstRes.detectedBox;

  const remaining = assets.slice(1);
  const batchSize = 16;
  for (let i = 0; i < remaining.length; i += batchSize) {
    const slice = remaining.slice(i, i + batchSize);
    const results = await Promise.all(
      slice.map(async (asset) => {
        try {
          const r = await decodePngAsset(asset, ANALYSIS_GRID_SIZE, sharedCropBox);
          return r.frame;
        } finally {
          completed++;
          onProgress?.(completed, total);
        }
      })
    );
    for (const r of results) {
      if (r) decoded.push(r);
    }
  }

  if (decoded.length === 0) {
    throw new Error('No valid voltage-labeled cAFM PNG files were decoded.');
  }

  const detected = detectDatasetFromFrames(decoded);
  return {
    pairs: groupIntoBiasPairs(decoded),
    fovNm: detected.fovNm,
    detectedPresetId: detected.presetId,
    label: detected.label,
  };
}
