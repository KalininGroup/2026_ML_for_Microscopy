/**
 * Pure TypeScript Igor Binary Wave (.ibw v2 / v3 / v5) Parser & Synthetic Encoder.
 * Supports Asylum Research C-AFM 3D multi-channel waves (rows x cols x channels)
 * directly in the browser with zero server round-trips.
 */

export interface IbwChannelInfo {
  index: number;
  rawLabel: string;
  canonicalName: string;
  direction: 'trace' | 'retrace' | 'unknown';
  kind: 'current' | 'height' | 'zsensor' | 'deflection' | 'amplitude' | 'phase' | 'lateral' | 'other';
  unit: string;
}

export interface ParsedIbwWave {
  filename: string;
  version: number;
  littleEndian: boolean;
  waveName: string;
  rows: number;
  cols: number;
  numChannels: number;
  /** Wave scaling deltas sfA (typically meters/pixel for axes 0 and 1) */
  sfA: [number, number, number, number];
  /** Wave scaling offsets sfB */
  sfB: [number, number, number, number];
  /** Physical scan size in nanometers (inferred from sfA or wave note ScanSize) */
  scanSizeNm: number;
  /** Decoded Latin-1 wave note raw text */
  noteText: string;
  /** Parsed Key: Value acquisition metadata from wave note */
  noteMap: Record<string, string>;
  /** Identified channels in order */
  channels: IbwChannelInfo[];
  /** Per-channel 2D Float32Array in row-major (y * cols + x) order, native physical units (A, m, etc.) */
  channelData: Float32Array[];
  /** Parsed bias voltage from wave note or filename/schedule (null if unknown before schedule pass) */
  inferredBiasV: number | null;
  /** File sequence number parsed from MoS2_<NNNN>.ibw (null if non-numeric) */
  fileNumber: number | null;
  /** Amplifier saturation statistics for Current Trace (|I| >= 19.5 nA) */
  saturationInfo: {
    currentChannelIndex: number;
    saturatedPixels: number;
    saturatedFraction: number;
    minCurrentA: number;
    maxCurrentA: number;
    isSaturated: boolean;
  };
}

export type HackathonDatasetId = 'dataset1' | 'dataset2' | 'dataset3' | 'dataset4' | 'custom';

export interface BiasSchedulePreset {
  id: HackathonDatasetId;
  label: string;
  fileStart: number;
  fileEnd: number;
  startBiasV: number;
  endBiasV: number;
  stepV: number;
  scansPerBias: number;
  fovNm: number;
  defectCountExpected: number;
  description: string;
}

export const HACKATHON_DATASET_PRESETS: Record<Exclude<HackathonDatasetId, 'custom'>, BiasSchedulePreset> = {
  dataset1: {
    id: 'dataset1',
    label: 'Dataset 1 (0024–0105)',
    fileStart: 24,
    fileEnd: 105,
    startBiasV: 2.0,
    endBiasV: -2.0,
    stepV: -0.1,
    scansPerBias: 2,
    fovNm: 85.0,
    defectCountExpected: 2,
    description: '85 × 85 nm² · 2 defects · +2.0 V → −2.0 V (−0.1 V steps, 2 scans/bias)',
  },
  dataset2: {
    id: 'dataset2',
    label: 'Dataset 2 (0106–0187)',
    fileStart: 106,
    fileEnd: 187,
    startBiasV: -2.0,
    endBiasV: 2.0,
    stepV: 0.1,
    scansPerBias: 2,
    fovNm: 85.0,
    defectCountExpected: 2,
    description: '85 × 85 nm² · 2 defects (reverse sweep) · −2.0 V → +2.0 V (+0.1 V steps)',
  },
  dataset3: {
    id: 'dataset3',
    label: 'Dataset 3 (0481–0562)',
    fileStart: 481,
    fileEnd: 562,
    startBiasV: 2.0,
    endBiasV: -2.0,
    stepV: -0.1,
    scansPerBias: 2,
    fovNm: 10.0,
    defectCountExpected: 1,
    description: '10 × 10 nm² · 1 defect · +2.0 V → −2.0 V (−0.1 V steps, high-res)',
  },
  dataset4: {
    id: 'dataset4',
    label: 'Dataset 4 (0563–0644)',
    fileStart: 563,
    fileEnd: 644,
    startBiasV: -2.0,
    endBiasV: 2.0,
    stepV: 0.1,
    scansPerBias: 2,
    fovNm: 10.0,
    defectCountExpected: 1,
    description: '10 × 10 nm² · 1 defect (reverse sweep) · −2.0 V → +2.0 V (+0.1 V steps)',
  },
};

export const DEFAULT_ASYLUM_CHANNELS: Array<{
  label: string;
  kind: IbwChannelInfo['kind'];
  direction: IbwChannelInfo['direction'];
  unit: string;
}> = [
  { label: 'Height (Trace)', kind: 'height', direction: 'trace', unit: 'm' },
  { label: 'Height (Retrace)', kind: 'height', direction: 'retrace', unit: 'm' },
  { label: 'Deflection (Trace)', kind: 'deflection', direction: 'trace', unit: 'm' },
  { label: 'Deflection (Retrace)', kind: 'deflection', direction: 'retrace', unit: 'm' },
  { label: 'ZSensor (Trace)', kind: 'zsensor', direction: 'trace', unit: 'm' },
  { label: 'ZSensor (Retrace)', kind: 'zsensor', direction: 'retrace', unit: 'm' },
  { label: 'Current (Trace)', kind: 'current', direction: 'trace', unit: 'A' },
  { label: 'Current (Retrace)', kind: 'current', direction: 'retrace', unit: 'A' },
];

export const AMPLIFIER_SATURATION_LIMIT_A = 19.5e-9; // ±20 nA amplifier ceiling/floor (flag at 19.5 nA)

function decodeLatin1(bytes: Uint8Array): string {
  let out = '';
  for (let i = 0; i < bytes.length; i++) {
    out += String.fromCharCode(bytes[i]);
  }
  return out;
}

function readCString(bytes: Uint8Array, offset: number, maxLen: number): string {
  const end = Math.min(bytes.length, offset + maxLen);
  let actualEnd = offset;
  while (actualEnd < end && bytes[actualEnd] !== 0) {
    actualEnd++;
  }
  return decodeLatin1(bytes.subarray(offset, actualEnd)).trim();
}

/** Parse Asylum Research `Key: Value` wave note lines (separated by \r or \n). */
export function parseWaveNote(noteText: string): Record<string, string> {
  const map: Record<string, string> = {};
  const lines = noteText.split(/\r\n|\r|\n/);
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) continue;
    const colonIdx = line.indexOf(':');
    if (colonIdx <= 0) continue;
    const key = line.slice(0, colonIdx).trim();
    const val = line.slice(colonIdx + 1).trim();
    if (key.length > 0 && key.length < 80) {
      map[key] = val;
    }
  }
  return map;
}

/** Classify an Igor dimension label string into canonical channel kind, direction, and physical unit. */
export function classifyChannelLabel(rawLabel: string, fallbackIndex: number): IbwChannelInfo {
  const cleaned = rawLabel.trim();
  const lower = cleaned.toLowerCase();

  let direction: IbwChannelInfo['direction'] = 'unknown';
  if (lower.includes('retrace')) direction = 'retrace';
  else if (lower.includes('trace')) direction = 'trace';

  let kind: IbwChannelInfo['kind'] = 'other';
  let unit = 'a.u.';
  if (
    lower.includes('current') ||
    lower.includes('cur') ||
    lower.includes('orca') ||
    lower === 'i_trace' ||
    lower === 'i_retrace' ||
    lower === 'itrace' ||
    lower === 'iretrace'
  ) {
    kind = 'current';
    unit = 'A';
  } else if (lower.includes('zsensor') || lower.includes('z_sensor') || lower.includes('zsnsr')) {
    kind = 'zsensor';
    unit = 'm';
  } else if (lower.includes('height') || lower.includes('ht')) {
    kind = 'height';
    unit = 'm';
  } else if (lower.includes('deflection') || lower.includes('defl')) {
    kind = 'deflection';
    unit = 'm';
  } else if (lower.includes('amp')) {
    kind = 'amplitude';
    unit = 'm';
  } else if (lower.includes('phase')) {
    kind = 'phase';
    unit = 'deg';
  } else if (lower.includes('lat') || lower.includes('friction')) {
    kind = 'lateral';
    unit = 'V';
  } else if (fallbackIndex < DEFAULT_ASYLUM_CHANNELS.length && cleaned.length === 0) {
    const def = DEFAULT_ASYLUM_CHANNELS[fallbackIndex];
    return {
      index: fallbackIndex,
      rawLabel: def.label,
      canonicalName: def.label,
      direction: def.direction,
      kind: def.kind,
      unit: def.unit,
    };
  }

  const niceKind =
    kind === 'current'
      ? 'Current'
      : kind === 'zsensor'
        ? 'ZSensor'
        : kind === 'height'
          ? 'Height'
          : kind === 'deflection'
            ? 'Deflection'
            : kind === 'amplitude'
              ? 'Amplitude'
              : kind === 'phase'
                ? 'Phase'
                : kind === 'lateral'
                  ? 'Lateral'
                  : cleaned || `Channel ${fallbackIndex}`;

  const dirSuffix =
    direction === 'trace' ? ' (Trace)' : direction === 'retrace' ? ' (Retrace)' : '';

  return {
    index: fallbackIndex,
    rawLabel: cleaned || `${niceKind}${dirSuffix}`,
    canonicalName: kind === 'other' && cleaned ? cleaned : `${niceKind}${dirSuffix}`,
    direction,
    kind,
    unit,
  };
}

/** Extract numeric file sequence number from filenames like `MoS2_0067.ibw`. */
export function parseIbwFileNumber(filename: string): number | null {
  // Prefer explicit MoS2_XXXX or _XXXX before extension
  const match = filename.match(/(?:mos2[_-]|_)(\d{2,5})(?:[_.]|$)/i) ?? filename.match(/(\d{2,5})(?=\.ibw$)/i);
  if (!match) return null;
  const num = parseInt(match[1], 10);
  return Number.isFinite(num) ? num : null;
}

/** Infer bias voltage from filename suffix (if present) or wave note keys. */
export function inferBiasFromNoteOrFilename(
  filename: string,
  noteMap: Record<string, string>
): number | null {
  // 1. Check explicit filename bias tag (e.g., pos1p500V or -0.4V)
  const suffixMatch = filename.match(/(pos|neg)(\d+)p(\d+)V/i);
  if (suffixMatch) {
    const sign = suffixMatch[1].toLowerCase() === 'neg' ? -1 : 1;
    const val = sign * (parseInt(suffixMatch[2], 10) + parseInt(suffixMatch[3], 10) / Math.pow(10, suffixMatch[3].length));
    return Math.abs(val) < 1e-6 ? 0 : Number(val.toFixed(3));
  }

  // 2. Check Asylum Research / SPM wave note keys
  const biasKeys = [
    'SurfaceBias',
    'SampleBias',
    'Bias',
    'BiasVoltage',
    'TipBias',
    'NapTipVoltage',
    'SampleVoltage',
    'AppliedBias',
    'OrcaBias',
    'Vbias',
  ];
  for (const key of biasKeys) {
    const foundKey = Object.keys(noteMap).find((k) => k.toLowerCase() === key.toLowerCase());
    if (foundKey) {
      const parsed = parseFloat(noteMap[foundKey]);
      if (Number.isFinite(parsed) && Math.abs(parsed) <= 20) {
        return Math.abs(parsed) < 1e-6 ? 0 : Number(parsed.toFixed(3));
      }
    }
  }
  return null;
}

/**
 * Automatically detect which UC Merced Hackathon 3 Dataset (1-4) a file number belongs to,
 * and compute its exact discrete bias voltage from the documented schedule.
 */
export function inferHackathonBiasFromFileNumber(fileNumber: number): {
  datasetId: Exclude<HackathonDatasetId, 'custom'>;
  biasV: number;
  scanOrderInBias: 1 | 2;
  fovNm: number;
} | null {
  for (const preset of Object.values(HACKATHON_DATASET_PRESETS)) {
    if (fileNumber >= preset.fileStart && fileNumber <= preset.fileEnd) {
      const offset = fileNumber - preset.fileStart;
      const stepIndex = Math.floor(offset / preset.scansPerBias);
      const scanOrderInBias = ((offset % preset.scansPerBias) + 1) as 1 | 2;
      const rawBias = preset.startBiasV + stepIndex * preset.stepV;
      const biasV = Math.abs(rawBias) < 1e-6 ? 0 : Number(rawBias.toFixed(3));
      return {
        datasetId: preset.id as Exclude<HackathonDatasetId, 'custom'>,
        biasV,
        scanOrderInBias,
        fovNm: preset.fovNm,
      };
    }
  }
  return null;
}

function getTypeInfo(igorType: number): {
  bytesPerSample: number;
  isComplex: boolean;
  readSample: (view: DataView, byteOffset: number, le: boolean) => number;
} {
  const isComplex = (igorType & 0x01) !== 0;
  const isUnsigned = (igorType & 0x40) !== 0;
  const baseType = igorType & 0x3e;

  switch (baseType) {
    case 0x02:
      return { bytesPerSample: 4, isComplex, readSample: (v, o, le) => v.getFloat32(o, le) };
    case 0x04:
      return { bytesPerSample: 8, isComplex, readSample: (v, o, le) => v.getFloat64(o, le) };
    case 0x08:
      return {
        bytesPerSample: 1,
        isComplex,
        readSample: (v, o) => (isUnsigned ? v.getUint8(o) : v.getInt8(o)),
      };
    case 0x10:
      return {
        bytesPerSample: 2,
        isComplex,
        readSample: (v, o, le) => (isUnsigned ? v.getUint16(o, le) : v.getInt16(o, le)),
      };
    case 0x20:
      return {
        bytesPerSample: 4,
        isComplex,
        readSample: (v, o, le) => (isUnsigned ? v.getUint32(o, le) : v.getInt32(o, le)),
      };
    default:
      throw new Error(`Unsupported Igor wave numeric type code: 0x${igorType.toString(16)}`);
  }
}

/**
 * Parse a raw Igor Binary Wave (.ibw) ArrayBuffer (Versions 2, 3, and 5).
 * Automatically handles little/big endianness, Fortran-order 3D arrays,
 * dimension labels, scan size scaling, wave notes, and amplifier saturation flags.
 */
export function parseIbwBuffer(buffer: ArrayBuffer, filename = 'scan.ibw'): ParsedIbwWave {
  if (buffer.byteLength < 128) {
    throw new Error(`File "${filename}" is too small (${buffer.byteLength} bytes) to be a valid .ibw wave.`);
  }

  const view = new DataView(buffer);
  const bytes = new Uint8Array(buffer);

  // Detect version & byte order from first uint16
  const vLE = view.getUint16(0, true);
  const vBE = view.getUint16(0, false);
  let version: number;
  let littleEndian: boolean;

  if (vLE >= 1 && vLE <= 5) {
    version = vLE;
    littleEndian = true;
  } else if (vBE >= 1 && vBE <= 5) {
    version = vBE;
    littleEndian = false;
  } else {
    throw new Error(`"${filename}" does not start with a valid Igor Binary Wave header (got 0x${vLE.toString(16)}).`);
  }

  let rows = 1;
  let cols = 1;
  let numChannels = 1;
  let waveName = filename.replace(/\.ibw$/i, '');
  let igorType = 0x02;
  let sfA: [number, number, number, number] = [1, 1, 1, 1];
  let sfB: [number, number, number, number] = [0, 0, 0, 0];
  let dataOffset = 0;
  let npnts = 0;
  let noteText = '';
  let layerLabels: string[] = [];

  if (version === 5) {
    if (buffer.byteLength < 384) {
      throw new Error(`Truncated IBW v5 header in "${filename}".`);
    }
    const wfmSize = view.getInt32(4, littleEndian);
    const formulaSize = view.getInt32(8, littleEndian);
    const noteSize = view.getInt32(12, littleEndian);
    const dataEUnitsSize = view.getInt32(16, littleEndian);
    const dimEUnitsSize = [
      view.getInt32(20, littleEndian),
      view.getInt32(24, littleEndian),
      view.getInt32(28, littleEndian),
      view.getInt32(32, littleEndian),
    ];
    const dimLabelsSize = [
      view.getInt32(36, littleEndian),
      view.getInt32(40, littleEndian),
      view.getInt32(44, littleEndian),
      view.getInt32(48, littleEndian),
    ];

    // WaveHeader5 starts at byte 64
    const wh = 64;
    npnts = view.getInt32(wh + 12, littleEndian);
    igorType = view.getInt16(wh + 16, littleEndian);
    waveName = readCString(bytes, wh + 28, 32) || waveName;

    const nDim = [
      view.getInt32(wh + 68, littleEndian),
      view.getInt32(wh + 72, littleEndian),
      view.getInt32(wh + 76, littleEndian),
      view.getInt32(wh + 80, littleEndian),
    ];
    sfA = [
      view.getFloat64(wh + 84, littleEndian),
      view.getFloat64(wh + 92, littleEndian),
      view.getFloat64(wh + 100, littleEndian),
      view.getFloat64(wh + 108, littleEndian),
    ];
    sfB = [
      view.getFloat64(wh + 116, littleEndian),
      view.getFloat64(wh + 124, littleEndian),
      view.getFloat64(wh + 132, littleEndian),
      view.getFloat64(wh + 140, littleEndian),
    ];

    rows = Math.max(1, nDim[0]);
    cols = Math.max(1, nDim[1] || 1);
    numChannels = Math.max(1, nDim[2] || 1);
    dataOffset = 64 + 320; // BinHeader5 (64) + WaveHeader5 before wData (320) = 384

    // Trailing sections begin at 64 + wfmSize
    let cursor = 64 + wfmSize;
    cursor += Math.max(0, formulaSize);

    if (noteSize > 0 && cursor + noteSize <= buffer.byteLength) {
      noteText = decodeLatin1(bytes.subarray(cursor, cursor + noteSize));
    }
    cursor += Math.max(0, noteSize);
    cursor += Math.max(0, dataEUnitsSize);
    for (let d = 0; d < 4; d++) cursor += Math.max(0, dimEUnitsSize[d]);

    // Parse dimension labels (32 bytes per label: index 0 = axis label, 1..N = item labels)
    const parsedAxisLabels: string[][] = [[], [], [], []];
    for (let d = 0; d < 4; d++) {
      const sz = Math.max(0, dimLabelsSize[d]);
      if (sz > 0 && cursor + sz <= buffer.byteLength) {
        const count = Math.floor(sz / 32);
        for (let k = 0; k < count; k++) {
          const lbl = readCString(bytes, cursor + k * 32, 32);
          if (k > 0) {
            // k=0 is the overall dimension header label; k>=1 are layer/index labels
            parsedAxisLabels[d].push(lbl);
          }
        }
      }
      cursor += sz;
    }
    layerLabels = parsedAxisLabels[2];
  } else if (version === 2 || version === 3) {
    const binHdrSize = version === 2 ? 16 : 20;
    const wfmSize = view.getInt32(2, littleEndian);
    const noteSize = view.getInt32(6, littleEndian);
    const wh = binHdrSize;
    igorType = view.getInt16(wh, littleEndian);
    waveName = readCString(bytes, wh + 6, 18) || waveName;
    npnts = view.getInt32(wh + 36, littleEndian);
    const hsA = view.getFloat64(wh + 44, littleEndian);
    const hsB = view.getFloat64(wh + 52, littleEndian);
    sfA = [hsA, hsA, 1, 1];
    sfB = [hsB, hsB, 0, 0];
    const side = Math.round(Math.sqrt(Math.max(1, npnts)));
    rows = side;
    cols = side;
    numChannels = 1;
    dataOffset = binHdrSize + 110;
    const noteOffset = binHdrSize + wfmSize + 16;
    if (noteSize > 0 && noteOffset + noteSize <= buffer.byteLength) {
      noteText = decodeLatin1(bytes.subarray(noteOffset, noteOffset + noteSize));
    }
  } else {
    throw new Error(`Unsupported IBW version ${version} in "${filename}". Expected v2, v3, or v5.`);
  }

  const noteMap = parseWaveNote(noteText);
  const typeInfo = getTypeInfo(igorType);
  const strideBytes = typeInfo.bytesPerSample * (typeInfo.isComplex ? 2 : 1);

  // Detect occasional transposed channel-first layout (channels, rows, cols) where dim0 <= 16 and dim1 == dim2 >= 32
  const channelFirst = rows <= 16 && cols >= 32 && numChannels >= 32 && cols === numChannels;
  const finalRows = channelFirst ? cols : rows;
  const finalCols = channelFirst ? numChannels : cols;
  const finalChannels = channelFirst ? rows : numChannels;

  const expectedPoints = finalRows * finalCols * finalChannels;
  const availableBytes = buffer.byteLength - dataOffset;
  if (availableBytes < expectedPoints * strideBytes) {
    throw new Error(
      `"${filename}" wave payload truncated: expected ${expectedPoints * strideBytes} bytes for (${finalRows}×${finalCols}×${finalChannels}), found ${availableBytes} bytes.`
    );
  }

  // Extract channels into row-major Float32Arrays (y * finalCols + x) matching igor2 wData[r, c, l]
  const channelData: Float32Array[] = [];
  for (let ch = 0; ch < finalChannels; ch++) {
    const plane = new Float32Array(finalRows * finalCols);
    for (let r = 0; r < finalRows; r++) {
      for (let c = 0; c < finalCols; c++) {
        // Igor stores 3D arrays in Fortran order: idx = d0 + d1 * nDim[0] + d2 * nDim[0] * nDim[1]
        const flatIdx = channelFirst
          ? ch + r * finalChannels + c * finalChannels * finalRows
          : r + c * finalRows + ch * finalRows * finalCols;
        const val = typeInfo.readSample(view, dataOffset + flatIdx * strideBytes, littleEndian);
        plane[r * finalCols + c] = Number.isFinite(val) ? val : 0;
      }
    }
    channelData.push(plane);
  }

  const channels: IbwChannelInfo[] = [];
  for (let ch = 0; ch < finalChannels; ch++) {
    const rawLbl = layerLabels[ch] ?? '';
    channels.push(classifyChannelLabel(rawLbl, ch));
  }

  const fileNumber = parseIbwFileNumber(filename);
  const hackathonPresetHit =
    fileNumber !== null ? inferHackathonBiasFromFileNumber(fileNumber) : null;

  // Determine physical scan size in nm from wave note ScanSize, wave scaling sfA, or Hackathon preset
  let scanSizeNm = hackathonPresetHit?.fovNm ?? 85.0;
  const noteSizeKey = Object.keys(noteMap).find((k) => {
    const kl = k.toLowerCase();
    return kl === 'fastscansize' || kl === 'scansize' || kl === 'slowscansize';
  });
  const fastSizeNote = noteSizeKey ? parseFloat(noteMap[noteSizeKey]) : NaN;
  if (Number.isFinite(fastSizeNote) && fastSizeNote > 0) {
    // Asylum Research stores ScanSize in meters (e.g., 8.5e-8 m -> 85 nm, 1e-8 m -> 10 nm)
    scanSizeNm = fastSizeNote < 1e-3 ? fastSizeNote * 1e9 : fastSizeNote;
  } else if (Math.abs(sfA[0]) > 1e-13 && Math.abs(sfA[0]) < 1e-5) {
    scanSizeNm = Math.abs(sfA[0]) * finalRows * 1e9;
  }
  scanSizeNm = Number(Math.max(1, Math.min(10000, scanSizeNm)).toFixed(2));

  // Locate primary Current Trace channel (prefer explicit Current + Trace label, fallback index 6 or 0)
  let currentIdx = channels.findIndex((c) => c.kind === 'current' && c.direction === 'trace');
  if (currentIdx < 0) currentIdx = channels.findIndex((c) => c.kind === 'current');
  if (currentIdx < 0) currentIdx = finalChannels > 6 ? 6 : 0;

  const curPlane = channelData[currentIdx];
  let saturatedPixels = 0;
  let minA = Infinity;
  let maxA = -Infinity;
  for (let i = 0; i < curPlane.length; i++) {
    const v = curPlane[i];
    if (v < minA) minA = v;
    if (v > maxA) maxA = v;
    if (Math.abs(v) >= AMPLIFIER_SATURATION_LIMIT_A) {
      saturatedPixels++;
    }
  }
  const saturatedFraction = curPlane.length > 0 ? saturatedPixels / curPlane.length : 0;

  const noteBias = inferBiasFromNoteOrFilename(filename, noteMap);

  return {
    filename,
    version,
    littleEndian,
    waveName,
    rows: finalRows,
    cols: finalCols,
    numChannels: finalChannels,
    sfA,
    sfB,
    scanSizeNm,
    noteText,
    noteMap,
    channels,
    channelData,
    inferredBiasV: noteBias,
    fileNumber,
    saturationInfo: {
      currentChannelIndex: currentIdx,
      saturatedPixels,
      saturatedFraction,
      minCurrentA: Number.isFinite(minA) ? minA : 0,
      maxCurrentA: Number.isFinite(maxA) ? maxA : 0,
      isSaturated: saturatedFraction >= 0.005, // >= 0.5% pixels hitting ±20 nA rail
    },
  };
}

export interface SyntheticIbwOptions {
  rows?: number;
  cols?: number;
  scanSizeNm?: number;
  biasV: number;
  waveName?: string;
  littleEndian?: boolean;
  driftXPx?: number;
  driftYPx?: number;
  seed?: number;
  datasetMode?: 'dataset1' | 'dataset3';
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Generates a spec-compliant binary Igor Binary Wave v5 (.ibw) ArrayBuffer
 * matching Asylum Research's 8-channel (rows x cols x 8) C-AFM file structure.
 * Used both for deterministic unit tests and for instant in-browser IBW demos.
 */
export function createSyntheticAsylumIbw(opts: SyntheticIbwOptions): ArrayBuffer {
  const rows = opts.rows ?? 64;
  const cols = opts.cols ?? 64;
  const layers = 8;
  const scanSizeNm = opts.scanSizeNm ?? (opts.datasetMode === 'dataset3' ? 10.0 : 85.0);
  const le = opts.littleEndian ?? true;
  const waveName = (opts.waveName ?? 'MoS2_synth').slice(0, 31);
  const biasV = opts.biasV;
  const driftX = opts.driftXPx ?? 0;
  const driftY = opts.driftYPx ?? 0;
  const rand = mulberry32(opts.seed ?? Math.round((biasV + 5) * 1000) + 17);

  // Build 8 realistic channels: Height (T/R), Deflection (T/R), ZSensor (T/R), Current (T/R)
  const planes: Float32Array[] = Array.from({ length: layers }, () => new Float32Array(rows * cols));
  const nmPerPx = scanSizeNm / rows;

  const defects =
    opts.datasetMode === 'dataset3'
      ? [
          {
            xPx: rows * 0.52 + driftX,
            yPx: cols * 0.48 + driftY,
            rPx: rows * 0.11,
            topoDeltaM: -0.22e-9, // subtle 220 pm sulfur vacancy pit
            inGapPeakV: -0.45,
            inGapAmpA: 3.4e-9,
            posSuppA: -5.2e-9,
            negEdgeA: -6.5e-9,
          },
        ]
      : [
          {
            xPx: rows * 0.67 + driftX,
            yPx: cols * 0.34 + driftY,
            rPx: rows * 0.065,
            topoDeltaM: 0.35e-9, // 350 pm protruding adatom/substitutional complex
            inGapPeakV: -0.4,
            inGapAmpA: 4.1e-9,
            posSuppA: -6.8e-9,
            negEdgeA: -2.6e-9,
          },
          {
            xPx: rows * 0.29 + driftX,
            yPx: cols * 0.67 + driftY,
            rPx: rows * 0.085,
            topoDeltaM: -0.18e-9, // shallow 180 pm vacancy depression
            inGapPeakV: -0.4,
            inGapAmpA: 2.3e-9,
            posSuppA: -6.0e-9,
            negEdgeA: -8.9e-9,
          },
        ];

  // Pristine MoS2 baseline diode-like current in Amperes (with bandgap flat zone [-1.6V, +0.15V])
  const bgCurrentA =
    biasV >= 0.2
      ? 1.5e-9 + 9.2e-9 * Math.pow((biasV - 0.15) / 1.85, 1.35)
      : biasV <= -1.75
        ? -1.2e-9 - 8.5e-9 * Math.pow((-biasV - 1.7) / 0.3, 1.2)
        : 0.08e-9 * biasV;

  const clampSat = (valA: number) => Math.max(-20e-9, Math.min(20e-9, valA));

  for (let r = 0; r < rows; r++) {
    // Fast-scan line-to-line tip offset streak
    const rowStreakA = (rand() - 0.5) * 0.45e-9;
    const rowTiltM = (r / rows - 0.5) * 0.4e-9;

    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c;
      const colTiltM = (c / cols - 0.5) * 0.3e-9;

      // Subtle atomic terrace roughness (~45 pm)
      let zBaseM = rowTiltM + colTiltM + (rand() - 0.5) * 0.045e-9;
      let curTraceA = bgCurrentA + rowStreakA + (rand() - 0.5) * 0.32e-9;
      let curRetraceA = bgCurrentA + rowStreakA * 0.7 + (rand() - 0.5) * 0.34e-9;

      for (const d of defects) {
        const dx = c - d.xPx;
        const dy = r - d.yPx;
        const g = Math.exp(-(dx * dx + dy * dy) / (2 * d.rPx * d.rPx));
        // Retrace has small 1.2 px lateral piezo hysteresis shift
        const dxR = c - (d.xPx + 1.2);
        const gR = Math.exp(-(dxR * dxR + dy * dy) / (2 * d.rPx * d.rPx));

        zBaseM += d.topoDeltaM * g;

        let defectDeltaA = 0;
        if (biasV >= 0.25) {
          defectDeltaA = d.posSuppA * Math.min(1, (biasV - 0.15) / 1.1);
        } else if (biasV <= -0.15 && biasV >= -0.6) {
          // Bright in-gap resonance state (contrast polarity inversion!)
          const res = Math.exp(-Math.pow((biasV - d.inGapPeakV) / 0.14, 2));
          defectDeltaA = d.inGapAmpA * res;
        } else if (biasV <= -1.85) {
          defectDeltaA = d.negEdgeA * Math.min(1, (-biasV - 1.8) / 0.2);
        }

        curTraceA += defectDeltaA * g;
        curRetraceA += defectDeltaA * gR;
      }

      // Layer 0-1: Height (Trace / Retrace) in meters
      planes[0][idx] = zBaseM;
      planes[1][idx] = zBaseM + (rand() - 0.5) * 0.025e-9;
      // Layer 2-3: Deflection error (edge-enhanced gradient)
      const gradX = c > 0 ? zBaseM - planes[0][r * cols + (c - 1)] : 0;
      planes[2][idx] = gradX * 0.8 + (rand() - 0.5) * 0.01e-9;
      planes[3][idx] = -gradX * 0.8 + (rand() - 0.5) * 0.01e-9;
      // Layer 4-5: ZSensor (low hysteresis topography)
      planes[4][idx] = zBaseM * 0.98 + (rand() - 0.5) * 0.015e-9;
      planes[5][idx] = zBaseM * 0.98 + (rand() - 0.5) * 0.018e-9;
      // Layer 6-7: Current (Trace / Retrace) in Amperes (clamped at ±20 nA amplifier rail)
      planes[6][idx] = clampSat(curTraceA);
      planes[7][idx] = clampSat(curRetraceA);
    }
  }

  const noteLines = [
    `ScanSize: ${(scanSizeNm * 1e-9).toExponential(4)}`,
    `FastScanSize: ${(scanSizeNm * 1e-9).toExponential(4)}`,
    `SlowScanSize: ${(scanSizeNm * 1e-9).toExponential(4)}`,
    `ScanPoints: ${cols}`,
    `ScanLines: ${rows}`,
    `ScanRate: 1.00`,
    `DeflectionSetpoint: 0.25`,
    `SurfaceBias: ${biasV.toFixed(3)}`,
    `ImagingMode: ORCA C-AFM`,
    `AmplifierGain: 2e-9 A/V (Ceiling +-20 nA)`,
    `Instrument: Asylum Research Cypher S (UC Merced Hackathon 3 Format)`,
  ].join('\r');
  const noteBytes = new Uint8Array(noteLines.length);
  for (let i = 0; i < noteLines.length; i++) noteBytes[i] = noteLines.charCodeAt(i) & 0xff;

  // Build axis-2 dimension labels: slot 0 = "" (overall), slots 1..8 = channel names (32 bytes each)
  const labelSlotCount = 1 + layers;
  const dim2LabelsSize = labelSlotCount * 32;
  const dim2LabelsBytes = new Uint8Array(dim2LabelsSize);
  for (let ch = 0; ch < layers; ch++) {
    const lbl = DEFAULT_ASYLUM_CHANNELS[ch].label;
    const base = (ch + 1) * 32;
    for (let j = 0; j < Math.min(31, lbl.length); j++) {
      dim2LabelsBytes[base + j] = lbl.charCodeAt(j) & 0xff;
    }
  }

  const npnts = rows * cols * layers;
  const dataBytesLen = npnts * 4; // NT_FP32
  const wfmSize = 320 + dataBytesLen;
  const totalBytes = 64 + wfmSize + noteBytes.length + dim2LabelsSize;
  const buf = new ArrayBuffer(totalBytes);
  const view = new DataView(buf);
  const outBytes = new Uint8Array(buf);

  // BinHeader5 (64 bytes)
  view.setInt16(0, 5, le); // version = 5
  view.setInt32(4, wfmSize, le);
  view.setInt32(8, 0, le); // formulaSize
  view.setInt32(12, noteBytes.length, le); // noteSize
  view.setInt32(16, 0, le); // dataEUnitsSize
  view.setInt32(44, dim2LabelsSize, le); // dimLabelsSize[2]

  // WaveHeader5 (320 bytes starting at offset 64)
  const wh = 64;
  view.setInt32(wh + 12, npnts, le);
  view.setInt16(wh + 16, 0x02, le); // NT_FP32
  for (let j = 0; j < waveName.length; j++) {
    outBytes[wh + 28 + j] = waveName.charCodeAt(j) & 0xff;
  }
  view.setInt32(wh + 68, rows, le);
  view.setInt32(wh + 72, cols, le);
  view.setInt32(wh + 76, layers, le);
  view.setInt32(wh + 80, 0, le);

  const stepM = nmPerPx * 1e-9;
  view.setFloat64(wh + 84, stepM, le); // sfA[0]
  view.setFloat64(wh + 92, stepM, le); // sfA[1]
  view.setFloat64(wh + 100, 1, le);
  view.setFloat64(wh + 108, 1, le);

  // Write wData in Igor Fortran order: r + c * rows + l * rows * cols
  const dataOffset = 64 + 320;
  for (let ch = 0; ch < layers; ch++) {
    const plane = planes[ch];
    for (let c = 0; c < cols; c++) {
      for (let r = 0; r < rows; r++) {
        const flatIdx = r + c * rows + ch * rows * cols;
        view.setFloat32(dataOffset + flatIdx * 4, plane[r * cols + c], le);
      }
    }
  }

  // Write note and axis-2 dimension labels
  let cursor = 64 + wfmSize;
  outBytes.set(noteBytes, cursor);
  cursor += noteBytes.length;
  outBytes.set(dim2LabelsBytes, cursor);

  return buf;
}
