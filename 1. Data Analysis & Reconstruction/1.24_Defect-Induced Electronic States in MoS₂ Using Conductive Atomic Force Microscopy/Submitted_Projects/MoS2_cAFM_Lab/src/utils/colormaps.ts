import type { ColormapName } from '../pipeline/types';

function lerp(a: number, b: number, t: number): number {
  return Math.round(a + (b - a) * t);
}

function sampleStops(stops: Array<[number, number, number, number]>, t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  for (let i = 0; i < stops.length - 1; i++) {
    const [p0, r0, g0, b0] = stops[i];
    const [p1, r1, g1, b1] = stops[i + 1];
    if (x >= p0 && x <= p1) {
      const f = (x - p0) / (p1 - p0 + 1e-9);
      return [lerp(r0, r1, f), lerp(g0, g1, f), lerp(b0, b1, f)];
    }
  }
  const last = stops[stops.length - 1];
  return [last[1], last[2], last[3]];
}

const INFERNO_STOPS: Array<[number, number, number, number]> = [
  [0.0, 0, 0, 4],
  [0.2, 40, 11, 84],
  [0.4, 101, 21, 110],
  [0.55, 159, 42, 99],
  [0.7, 212, 72, 66],
  [0.85, 245, 125, 21],
  [0.95, 250, 193, 39],
  [1.0, 252, 255, 164],
];

const VIRIDIS_STOPS: Array<[number, number, number, number]> = [
  [0.0, 68, 1, 84],
  [0.25, 59, 82, 139],
  [0.5, 33, 145, 140],
  [0.75, 94, 201, 98],
  [1.0, 253, 231, 37],
];

const HOT_STOPS: Array<[number, number, number, number]> = [
  [0.0, 0, 0, 0],
  [0.375, 255, 0, 0],
  [0.75, 255, 255, 0],
  [1.0, 255, 255, 255],
];

const LUT_CACHE: Partial<Record<ColormapName, Uint8Array>> = {};

export function getColormapLUT(name: ColormapName): Uint8Array {
  if (LUT_CACHE[name]) return LUT_CACHE[name]!;
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let rgb: [number, number, number];
    if (name === 'hot') rgb = sampleStops(HOT_STOPS, t);
    else if (name === 'inferno') rgb = sampleStops(INFERNO_STOPS, t);
    else if (name === 'viridis') rgb = sampleStops(VIRIDIS_STOPS, t);
    else rgb = [i, i, i];
    lut[i * 3] = rgb[0];
    lut[i * 3 + 1] = rgb[1];
    lut[i * 3 + 2] = rgb[2];
  }
  LUT_CACHE[name] = lut;
  return lut;
}

export function getColormapCssGradient(name: ColormapName): string {
  const lut = getColormapLUT(name);
  const stops: string[] = [];
  for (let i = 0; i <= 8; i++) {
    const idx = Math.round((i / 8) * 255);
    stops.push(`rgb(${lut[idx * 3]}, ${lut[idx * 3 + 1]}, ${lut[idx * 3 + 2]})`);
  }
  return `linear-gradient(to top, ${stops.join(', ')})`;
}
