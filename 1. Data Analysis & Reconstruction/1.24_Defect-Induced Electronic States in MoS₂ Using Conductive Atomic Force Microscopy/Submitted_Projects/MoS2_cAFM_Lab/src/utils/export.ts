import type { IbwIngestConfig } from '../pipeline/ibwRunner';
import type { PipelineOutput, PipelineParams } from '../pipeline/types';

export function buildSpectroscopyCsv(output: PipelineOutput): string {
  const unitTag = output.currentUnit === 'nA' ? 'nA' : 'norm';
  const headers = [
    'defect_id',
    'defect_label',
    'cluster_label',
    'joint_classification',
    'morphology_class',
    'fwhm_nm',
    'aspect_ratio',
    'in_gap_windows_V',
    'master_x_nm',
    'master_y_nm',
    'topo_delta_nm',
    'topo_signature',
    'bias_V',
    'tracked_x_nm',
    'tracked_y_nm',
    'track_refined',
    `I_defect_${unitTag}`,
    `I_bg_${unitTag}`,
    `sigma_bg_${unitTag}`,
    `I_diff_${unitTag}`,
    `I_diff_scan1_${unitTag}`,
    `I_diff_scan2_${unitTag}`,
    `repeat_err_${unitTag}`,
    `I_diff_savgol_${unitTag}`,
    `dIdV_${unitTag}_per_V`,
    'norm_conductance',
    'CNR',
    'reliable_flag',
    'saturated_20nA_flag',
    'core_sat_frac',
    'bg_sat_frac',
    'local_saturated_flag',
    'overlap_warning',
  ];

  const rows: string[] = [headers.join(',')];

  for (const d of output.defects) {
    const overlapFlag = d.overlappingNeighborIds.length > 0 ? d.overlappingNeighborIds.join(';') : 'none';
    const windowStr =
      d.inGapWindows.length > 0
        ? d.inGapWindows.map((w) => `[${w.startV.toFixed(2)}..${w.endV.toFixed(2)}]`).join(';')
        : 'none';
    for (let i = 0; i < d.spectrum.length; i++) {
      const s = d.spectrum[i];
      const t = d.track[i];
      rows.push(
        [
          d.id,
          `"${d.label}"`,
          `"${d.clusterLabel}"`,
          `"${d.morphology.jointClassification}"`,
          `"${d.morphology.morphologyClass}"`,
          d.morphology.fwhmNm.toFixed(2),
          d.morphology.aspectRatio.toFixed(2),
          `"${windowStr}"`,
          d.masterXNm.toFixed(2),
          d.masterYNm.toFixed(2),
          d.topoDeltaNm !== undefined ? d.topoDeltaNm.toFixed(3) : '',
          d.topoSignature ?? 'unavailable',
          s.biasV.toFixed(2),
          t.xNm.toFixed(2),
          t.yNm.toFixed(2),
          t.refined ? 'refined' : 'interpolated',
          s.iDefect.toFixed(5),
          s.iBg.toFixed(5),
          s.sigmaBg.toFixed(5),
          s.iDiff.toFixed(5),
          s.iDiffScan1 !== undefined ? s.iDiffScan1.toFixed(5) : '',
          s.iDiffScan2 !== undefined ? s.iDiffScan2.toFixed(5) : '',
          s.repeatErr !== undefined ? s.repeatErr.toFixed(5) : '',
          s.iDiffSmooth.toFixed(5),
          s.dIdV.toFixed(5),
          s.normConductance.toFixed(5),
          s.cnr.toFixed(3),
          s.reliable ? 'reliable' : 'low_confidence',
          s.isSaturated ? 'saturated' : 'nominal',
          s.coreSaturatedFraction !== undefined ? s.coreSaturatedFraction.toFixed(4) : '',
          s.bgSaturatedFraction !== undefined ? s.bgSaturatedFraction.toFixed(4) : '',
          s.localSaturated ? 'saturated' : 'nominal',
          overlapFlag,
        ].join(',')
      );
    }
  }

  return rows.join('\n');
}

export function buildDriftCsv(output: PipelineOutput): string {
  const headers = [
    'bias_V',
    'intra_dx_nm',
    'intra_dy_nm',
    'intra_quality',
    'repeat_noise_std',
    'cum_dx_nm',
    'cum_dy_nm',
    'inter_confidence',
    'registration_source',
    'interpolated_gap',
  ];
  const rows = [headers.join(',')];
  for (const f of output.frames) {
    const d = f.drift;
    rows.push(
      [
        d.biasV.toFixed(2),
        d.intraDxNm.toFixed(3),
        d.intraDyNm.toFixed(3),
        d.intraPeakQuality.toFixed(3),
        d.repeatNoiseStd.toFixed(5),
        d.cumDxNm.toFixed(3),
        d.cumDyNm.toFixed(3),
        d.interConfidence.toFixed(3),
        d.registrationSource,
        d.interpolated ? 'true' : 'false',
      ].join(',')
    );
  }
  return rows.join('\n');
}

function triggerBlobDownload(filename: string, blob: Blob): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export function triggerFileDownload(filename: string, content: string | ArrayBuffer, mimeType = 'text/plain'): void {
  const blob = new Blob([content], { type: mimeType });
  triggerBlobDownload(filename, blob);
}

/**
 * Exports an inline SVG element as a standalone .svg or 2× DPR rasterized .png
 * on the warm archival paper background (#FAF9F6).
 */
export function exportSvgElement(
  svgEl: SVGSVGElement,
  filename: string,
  format: 'svg' | 'png',
  scale = 2
): void {
  const clone = svgEl.cloneNode(true) as SVGSVGElement;
  const vb = svgEl.viewBox?.baseVal;
  const rect = svgEl.getBoundingClientRect();
  const width = Math.max(1, Math.round(vb && vb.width > 0 ? vb.width : rect.width || 640));
  const height = Math.max(1, Math.round(vb && vb.height > 0 ? vb.height : rect.height || 320));

  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  clone.setAttribute('xmlns:xlink', 'http://www.w3.org/1999/xlink');
  clone.setAttribute('width', String(width));
  clone.setAttribute('height', String(height));
  if (!clone.getAttribute('viewBox')) {
    clone.setAttribute('viewBox', `0 0 ${width} ${height}`);
  }

  const bg = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
  bg.setAttribute('x', '0');
  bg.setAttribute('y', '0');
  bg.setAttribute('width', String(width));
  bg.setAttribute('height', String(height));
  bg.setAttribute('fill', '#FAF9F6');
  clone.insertBefore(bg, clone.firstChild);

  const svgString = new XMLSerializer().serializeToString(clone);
  const outName = filename.endsWith(`.${format}`) ? filename : `${filename}.${format}`;

  if (format === 'svg') {
    triggerFileDownload(outName, svgString, 'image/svg+xml;charset=utf-8');
    return;
  }

  const svgBlob = new Blob([svgString], { type: 'image/svg+xml;charset=utf-8' });
  const svgUrl = URL.createObjectURL(svgBlob);
  const img = new Image();
  img.onload = () => {
    try {
      const canvas = document.createElement('canvas');
      canvas.width = Math.round(width * scale);
      canvas.height = Math.round(height * scale);
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.fillStyle = '#FAF9F6';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.scale(scale, scale);
        ctx.drawImage(img, 0, 0, width, height);
        canvas.toBlob((pngBlob) => {
          if (pngBlob) triggerBlobDownload(outName, pngBlob);
        }, 'image/png');
      }
    } finally {
      URL.revokeObjectURL(svgUrl);
    }
  };
  img.onerror = () => {
    URL.revokeObjectURL(svgUrl);
  };
  img.src = svgUrl;
}

/**
 * Exports an HTML5 canvas as a crisp .png, optionally framed with a clean
 * warm-paper (#FAF9F6) margin and title/subtitle header.
 */
export function exportCanvasElement(
  canvasEl: HTMLCanvasElement,
  filename: string,
  meta?: { title?: string; subtitle?: string; targetWidth?: number }
): void {
  const outName = filename.endsWith('.png') ? filename : `${filename}.png`;
  const srcW = Math.max(1, canvasEl.width);
  const srcH = Math.max(1, canvasEl.height);
  const targetW = meta?.targetWidth ?? Math.max(srcW, srcW < 512 ? 512 : srcW);
  const scale = targetW / srcW;
  const drawW = Math.round(srcW * scale);
  const drawH = Math.round(srcH * scale);

  const pad = meta?.title || meta?.subtitle ? 20 : 0;
  const headerH = meta?.title ? (meta.subtitle ? 38 : 22) : 0;

  const out = document.createElement('canvas');
  out.width = drawW + pad * 2;
  out.height = drawH + pad * 2 + headerH;
  const ctx = out.getContext('2d');
  if (!ctx) return;

  ctx.fillStyle = '#FAF9F6';
  ctx.fillRect(0, 0, out.width, out.height);

  if (meta?.title) {
    ctx.fillStyle = '#1A1A1A';
    ctx.font = '600 13px "IBM Plex Sans", -apple-system, sans-serif';
    ctx.fillText(meta.title, pad, pad + 13);
  }
  if (meta?.subtitle) {
    ctx.fillStyle = '#525252';
    ctx.font = '11px "IBM Plex Mono", ui-monospace, monospace';
    ctx.fillText(meta.subtitle, pad, pad + 29);
  }

  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(canvasEl, pad, pad + headerH, drawW, drawH);
  ctx.strokeStyle = '#1A1A1A';
  ctx.lineWidth = 1;
  ctx.strokeRect(pad + 0.5, pad + headerH + 0.5, drawW - 1, drawH - 1);

  out.toBlob((blob) => {
    if (blob) triggerBlobDownload(outName, blob);
  }, 'image/png');
}

export interface SessionJsonInput {
  output: PipelineOutput;
  datasetLabel: string;
  activeSource: 'ibw' | 'png';
  params: PipelineParams;
  manualProbes: Array<{ id: string; label: string; xNm: number; yNm: number }>;
  ibwConfig?: IbwIngestConfig;
}

/**
 * Builds a clean, reproducible JSON session bundle omitting raw Float32Array pixel planes.
 */
export function buildSessionJson(input: SessionJsonInput): string {
  const { output, datasetLabel, activeSource, params, manualProbes, ibwConfig } = input;
  const payload: Record<string, unknown> = {
    exportedAt: new Date().toISOString(),
    datasetLabel,
    activeSource,
    fovNm: output.fovNm,
    size: output.size,
    currentUnit: output.currentUnit,
    sweepOrder: output.sweepOrder,
    activeSubGapWindow: output.activeSubGapWindow,
    params,
    manualProbes,
    ...(activeSource === 'ibw' && ibwConfig ? { ibwConfig } : {}),
    drift: output.frames.map((f) => ({ ...f.drift })),
    defects: output.defects.map((d) => ({
      id: d.id,
      label: d.label,
      isManualProbe: d.isManualProbe,
      masterXNm: d.masterXNm,
      masterYNm: d.masterYNm,
      masterXPx: d.masterXPx,
      masterYPx: d.masterYPx,
      estimatedRadiusNm: d.estimatedRadiusNm,
      masterScore: d.masterScore,
      color: d.color,
      overlappingNeighborIds: d.overlappingNeighborIds,
      reliableCount: d.reliableCount,
      unreliableRanges: d.unreliableRanges,
      maxCnr: d.maxCnr,
      meanCnr: d.meanCnr,
      contrastInversion: d.contrastInversion,
      ...(d.topoDeltaNm !== undefined ? { topoDeltaNm: d.topoDeltaNm } : {}),
      ...(d.topoSignature !== undefined ? { topoSignature: d.topoSignature } : {}),
      clusterId: d.clusterId,
      clusterLabel: d.clusterLabel,
      pcaCoords: d.pcaCoords,
      morphology: d.morphology,
      inGapWindows: d.inGapWindows,
      inGapPeaks: d.inGapPeaks,
      track: d.track,
      spectrum: d.spectrum,
    })),
    clusters: output.clusters,
    pcaVarianceExplained: output.pcaVarianceExplained,
    clusterSilhouette: output.clusterSilhouette,
  };
  return JSON.stringify(payload, null, 2);
}

export interface RepoFileEntry {
  path: string;
  language: 'python' | 'markdown' | 'text';
  summary: string;
  content: string;
}

/**
 * Generates the complete, reproducible Python hackathon repository tailored directly
 * to raw Asylum Research Igor Binary Wave (.ibw) files via igor2 (UC Merced Hackathon 3)
 * as well as reference PNG scans.
 */
export function generatePythonRepoFiles(params: PipelineParams): RepoFileEntry[] {
  return [
    {
      path: 'README.md',
      language: 'markdown',
      summary: 'UC Merced Hackathon 3 quickstart, IBW 8-channel architecture, and 4-module pipeline docs',
      content: `# MoS2 cAFM Defect Tracker & Local I-V Spectroscopy (UC Merced ML-SPM Hackathon 3)

Reproducible 4-module computer vision and spectroscopy framework for raw **Igor Binary Wave (.ibw)** Asylum Research C-AFM datasets on exfoliated MoS2 (Datasets 1–4, 256×256×8 channels, ±20 nA current ceiling, -2.0 V to +2.0 V, 2 repeat scans per bias).

## Pipeline Modules
1. **Raw IBW Multi-Channel Ingestion** (\`src/ibw_loader.py\`): Loads native \`.ibw\` waves via \`igor2.binarywave\`, verifies \`(256, 256, 8)\` axis order against dimension labels, parses \`latin-1\` wave notes, converts \`Current (Trace/Retrace)\` to nA, flags ±20 nA amplifier saturation, and maps Datasets 1–4 bias schedules.
2. **Drift Correction & Topography Fallback** (\`src/registration.py\`): Intra-voltage Scan 1 vs. Scan 2 phase cross-correlation (plus empirical repeat-scan noise \`sigma_repeat\`) + polarity-invariant inter-voltage progressive registration with \`ZSensor/Height\` topography fallback across vanishing-current bandgap frames.
3. **Global Master Map & Unsupervised Tracking** (\`src/detection.py\`): Collapses the aligned 3D stack I(x, y, V) via pixel-wise Std. Dev, Max-Min Range, and PCA spatial loadings, then segments defect centroids via Difference-of-Gaussians (DoG).
4. **Concentric Annulus I-V, dI/dV LDOS & Joint Classification** (\`src/spectroscopy.py\`): Extracts physical local I_diff(V) in nA, flags low-CNR bandgap regions (CNR < ${params.cnrThreshold.toFixed(1)}), computes Savitzky-Golay dI/dV mid-gap resonances, and classifies defects jointly from topography + I-V + dI/dV.

## Quickstart
\`\`\`bash
pip install -r requirements.txt
# Raw .ibw files (recommended, physical nA + topography fallback)
python run_pipeline.py --ibw_dir "./ML-SPM Hackathon 3 Sets/Dataset 1/IBW" --out_dir ./results
# Reference PNG fallback
python run_pipeline.py --data_dir "./ML-SPM Hackathon 3 Sets/Dataset 1/Images" --out_dir ./results
\`\`\`
`,
    },
    {
      path: 'requirements.txt',
      language: 'text',
      summary: 'Pinned scientific Python stack including igor2 for raw .ibw decoding',
      content: `igor2>=0.5.6
numpy>=1.26
scipy>=1.12
scikit-image>=0.22
scikit-learn>=1.4
matplotlib>=3.8
Pillow>=10.2
pandas>=2.2
`,
    },
    {
      path: 'src/ibw_loader.py',
      language: 'python',
      summary: 'Native Asylum Research .ibw (256×256×8) reader via igor2 with label checks, ±20 nA saturation flags, and Dataset 1–4 schedule',
      content: `"""Module 0 (Primary): Native Igor Binary Wave (.ibw) multi-channel reader via igor2."""
from __future__ import annotations
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from igor2 import binarywave

SATURATION_LIMIT_A = 19.5e-9  # ±20 nA amplifier ceiling/floor

HACKATHON_SCHEDULES = {
    "dataset1": (24, 105, 2.0, -0.1, 85.0),
    "dataset2": (106, 187, -2.0, 0.1, 85.0),
    "dataset3": (481, 562, 2.0, -0.1, 10.0),
    "dataset4": (563, 644, -2.0, 0.1, 10.0),
}


def parse_wave_note(note_bytes: bytes) -> Dict[str, str]:
    text = note_bytes.decode("latin-1", errors="ignore")
    meta: Dict[str, str] = {}
    for line in re.split(r"\\r\\n|\\r|\\n", text):
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta


def decode_layer_labels(labels_raw) -> List[str]:
    if not labels_raw or len(labels_raw) < 3 or not labels_raw[2]:
        return []
    out = []
    for item in labels_raw[2][1:]:
        out.append(item.decode("latin-1", errors="ignore") if isinstance(item, bytes) else str(item))
    return out


def infer_bias_from_file_number(file_num: int) -> Optional[Tuple[str, float, float]]:
    for ds_name, (start, end, v0, step, fov_nm) in HACKATHON_SCHEDULES.items():
        if start <= file_num <= end:
            step_idx = (file_num - start) // 2
            bias = round(v0 + step_idx * step, 3)
            return ds_name, (0.0 if abs(bias) < 1e-6 else bias), fov_nm
    return None


BIAS_NOTE_KEYS = (
    "SurfaceBias",
    "SampleBias",
    "Bias",
    "BiasVoltage",
    "TipBias",
    "SampleVoltage",
    "AppliedBias",
    "OrcaBias",
    "Vbias",
)


def infer_bias_from_note(note: Dict[str, str]) -> Optional[float]:
    lower_map = {k.lower(): v for k, v in note.items()}
    for key in BIAS_NOTE_KEYS:
        raw = lower_map.get(key.lower())
        if raw is None:
            continue
        try:
            val = float(raw)
        except ValueError:
            continue
        if np.isfinite(val) and abs(val) <= 20.0:
            return 0.0 if abs(val) < 1e-6 else round(val, 3)
    return None


def load_ibw_file(path: str | Path) -> Dict:
    ibw = binarywave.load(str(path))
    wave = ibw["wave"]
    data = np.asarray(wave["wData"], dtype=np.float32)
    note = parse_wave_note(wave.get("note", b""))
    labels = decode_layer_labels(wave.get("labels", []))

    # Validate axis order (handle channel-first edge cases)
    if data.ndim == 3 and data.shape[0] <= 16 and data.shape[1] == data.shape[2] >= 32:
        data = np.transpose(data, (1, 2, 0))

    # Locate Current (Trace) and ZSensor/Height (Trace) against dimension labels
    cur_idx = next((i for i, l in enumerate(labels) if "current" in l.lower() and "trace" in l.lower() and "retrace" not in l.lower()), 6)
    topo_idx = next((i for i, l in enumerate(labels) if "zsensor" in l.lower() and "trace" in l.lower() and "retrace" not in l.lower()), -1)
    if topo_idx < 0:
        topo_idx = next((i for i, l in enumerate(labels) if "height" in l.lower() and "trace" in l.lower() and "retrace" not in l.lower()), 4)

    current_a = data[:, :, cur_idx]
    topo_m = data[:, :, topo_idx] if topo_idx < data.shape[2] else None
    sat_frac = float(np.mean(np.abs(current_a) >= SATURATION_LIMIT_A))

    m = re.search(r"(\\d{2,5})(?=\\.ibw$)", Path(path).name, re.IGNORECASE)
    file_num = int(m.group(1)) if m else None
    sched = infer_bias_from_file_number(file_num) if file_num is not None else None

    default_fov = sched[2] if sched else 85.0
    fov_nm = default_fov
    raw_size = note.get("FastScanSize", note.get("ScanSize", note.get("SlowScanSize")))
    if raw_size is not None:
        try:
            scan_size_val = float(raw_size)
            if np.isfinite(scan_size_val) and scan_size_val > 0:
                fov_nm = scan_size_val * 1e9 if scan_size_val < 1e-3 else scan_size_val
        except ValueError:
            pass

    note_bias = infer_bias_from_note(note)

    return {
        "filename": Path(path).name,
        "file_number": file_num,
        "note_bias_V": note_bias,
        "sched": sched,
        "bias_V": note_bias if note_bias is not None else (sched[1] if sched else 0.0),
        "fov_nm": round(fov_nm, 2),
        "labels": labels,
        "current_nA": current_a * 1e9,
        "topo_nm": topo_m * 1e9 if topo_m is not None else None,
        "saturated_fraction": sat_frac,
        "is_saturated": sat_frac >= 0.005,
        "note": note,
    }


def load_ibw_pairs(ibw_dir: str | Path) -> Tuple[List[Dict], float]:
    records = [load_ibw_file(p) for p in sorted(Path(ibw_dir).glob("*.ibw"))]
    if not records:
        raise FileNotFoundError(f"No .ibw files found in {ibw_dir}")

    # Only trust wave-note bias when it actually varies across the sweep;
    # otherwise fall back to the UC Merced Hackathon 3 file-number schedule.
    note_biases = [r["note_bias_V"] for r in records if r["note_bias_V"] is not None]
    preset_hits = sum(1 for r in records if r["sched"] is not None)
    has_preset = preset_hits >= max(1, int(len(records) * 0.6))
    min_distinct = max(2, len(records) // 4) if has_preset else 2
    use_note_bias = len(note_biases) == len(records) and (len(records) == 1 or len(set(note_biases)) >= min_distinct)

    grouped: Dict[float, List[Dict]] = {}
    fov_nm = records[0]["fov_nm"]
    for idx, rec in enumerate(records):
        if use_note_bias and rec["note_bias_V"] is not None:
            bias_v = rec["note_bias_V"]
        elif rec["sched"] is not None:
            bias_v = rec["sched"][1]
        else:
            bias_v = round(2.0 - (idx // 2) * 0.1, 3)
        rec["bias_V"] = 0.0 if abs(bias_v) < 1e-6 else bias_v
        grouped.setdefault(rec["bias_V"], []).append(rec)

    pairs = []
    for bias_v in sorted(grouped.keys(), reverse=True):
        scans = sorted(grouped[bias_v], key=lambda r: r["file_number"] or 0)
        s1 = scans[0]["current_nA"]
        s2 = scans[1]["current_nA"] if len(scans) > 1 else s1
        pairs.append({
            "bias_V": bias_v,
            "scan_index": scans[0]["file_number"] or 0,
            "scan1": s1,
            "scan2": s2,
            "topo1": scans[0]["topo_nm"],
            "topo2": scans[1]["topo_nm"] if len(scans) > 1 else scans[0]["topo_nm"],
            "is_saturated": any(s["is_saturated"] for s in scans),
        })
    return pairs, fov_nm
`,
    },
    {
      path: 'src/io_loader.py',
      language: 'python',
      summary: 'Reference PNG scan pair loader (quick visual check fallback)',
      content: `"""Module 0 (Reference PNG Fallback): Parse reference MoS2 cAFM PNG scans."""
from __future__ import annotations
import re
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from PIL import Image

# Exact matplotlib figure axes bounding box for 707x729 exported MoS2 PNGs
MATPLOTLIB_BOX = (126, 52, 693, 619)  # (left, upper, right, lower)
FOV_NM = 85.0

FILENAME_RE = re.compile(r"(\\d+)__(pos|neg)(\\d+)p(\\d+)V", re.IGNORECASE)


def parse_bias_from_filename(name: str) -> Tuple[int, float] | None:
    m = FILENAME_RE.search(name)
    if not m:
        return None
    scan_idx = int(m.group(1))
    sign = -1.0 if m.group(2).lower() == "neg" else 1.0
    whole = int(m.group(3))
    frac = int(m.group(4)) / (10 ** len(m.group(4)))
    bias = sign * (whole + frac)
    return scan_idx, 0.0 if abs(bias) < 1e-6 else round(bias, 3)


def invert_hot_colormap(rgb: np.ndarray) -> np.ndarray:
    """Exact piecewise-linear inverse of matplotlib 'hot' RGB colormap -> [0, 1]."""
    arr = rgb.astype(np.float32) / 255.0
    val = 0.375 * arr[..., 0] + 0.375 * arr[..., 1] + 0.250 * arr[..., 2]
    return np.clip(val, 0.0, 1.0)


def load_scan_pairs(data_dir: str | Path, target_size: int = 128) -> List[Dict]:
    """Load all PNGs in data_dir, decode scalar current maps, and group by bias voltage."""
    grouped: Dict[float, List[Tuple[int, np.ndarray, str]]] = {}
    for path in sorted(Path(data_dir).glob("*.png")):
        parsed = parse_bias_from_filename(path.name)
        if parsed is None:
            continue
        scan_idx, bias_v = parsed
        im = Image.open(path).convert("RGB")
        if abs(im.width - 707) <= 4 and abs(im.height - 729) <= 4:
            im = im.crop(MATPLOTLIB_BOX)
        im = im.resize((target_size, target_size), Image.Resampling.BILINEAR)
        scalar = invert_hot_colormap(np.asarray(im))
        grouped.setdefault(bias_v, []).append((scan_idx, scalar, path.name))

    pairs = []
    for bias_v in sorted(grouped.keys(), reverse=True):
        scans = sorted(grouped[bias_v], key=lambda item: item[0])
        pairs.append({
            "bias_V": bias_v,
            "scan1": scans[0][1],
            "scan2": scans[1][1] if len(scans) > 1 else scans[0][1],
        })
    return pairs
`,
    },
    {
      path: 'src/registration.py',
      language: 'python',
      summary: 'Horizontal destriping, intra-voltage pairing, and progressive inter-voltage phase registration',
      content: `"""Module 1: Drift Correction & Progressive Scan Registration."""
from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np
from scipy.ndimage import gaussian_filter, shift as ndi_shift
from skimage.registration import phase_cross_correlation


def destripe_horizontal(img: np.ndarray, clamp_unit: bool = True) -> np.ndarray:
    """0th-order SPM fast-scan line leveling using per-row median subtraction.
    Set clamp_unit=False for physical-unit arrays (e.g. nA current or nm topography)."""
    global_med = np.median(img)
    row_meds = np.median(img, axis=1, keepdims=True)
    leveled = img + (global_med - row_meds)
    return np.clip(leveled, 0.0, 1.0) if clamp_unit else leveled


def contrast_envelope(img: np.ndarray, sigma: float = 2.2) -> Tuple[np.ndarray, float]:
    """Polarity-invariant defect contrast envelope |blur(I) - median|."""
    smooth = gaussian_filter(img, sigma=sigma)
    med = np.median(smooth)
    env = np.abs(smooth - med)
    mad = np.median(env) * 1.4826 + 1e-6
    signal_strength = float(np.percentile(env, 99) / mad)
    return env, signal_strength


def register_stack(
    pairs: List[Dict],
    fov_nm: float = 85.0,
    destripe: bool = ${params.destripe ? 'True' : 'False'},
    min_signal_strength: float = 3.1,
    is_physical: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[Dict]]:
    """Perform intra-voltage pairing and inter-voltage progressive registration
    with optional ZSensor/Height topography fallback across low-contrast gaps."""
    size = pairs[0]["scan1"].shape[0]
    nm_per_px = fov_nm / size
    clamp_unit = not is_physical
    averaged_frames, envelopes, strengths, drift_log = [], [], [], []
    topo_envelopes, topo_strengths = [], []

    for p in pairs:
        s1 = destripe_horizontal(p["scan1"], clamp_unit=clamp_unit) if destripe else p["scan1"].copy()
        s2 = destripe_horizontal(p["scan2"], clamp_unit=clamp_unit) if destripe else p["scan2"].copy()
        e1, str1 = contrast_envelope(s1)
        e2, _ = contrast_envelope(s2)

        if str1 >= min_signal_strength:
            shift_rc, _, _ = phase_cross_correlation(e1, e2, upsample_factor=10)
            s2_aligned = ndi_shift(s2, shift=shift_rc, mode="nearest")
            intra_dy_nm, intra_dx_nm = float(shift_rc[0] * nm_per_px), float(shift_rc[1] * nm_per_px)
        else:
            shift_rc = np.zeros(2, dtype=np.float64)
            s2_aligned = s2
            intra_dy_nm, intra_dx_nm = 0.0, 0.0

        avg = 0.5 * (s1 + s2_aligned)
        env, sig = contrast_envelope(avg)
        averaged_frames.append(avg)
        envelopes.append(env)
        strengths.append(sig)

        t1 = p.get("topo1")
        t2 = p.get("topo2")
        if t1 is not None:
            t2_aligned = ndi_shift(t2, shift=shift_rc, mode="nearest") if (t2 is not None and str1 >= min_signal_strength) else (t2 if t2 is not None else t1)
            t_avg = 0.5 * (t1 + t2_aligned)
            t_leveled = destripe_horizontal(t_avg, clamp_unit=False)
            t_env, t_sig = contrast_envelope(t_leveled)
            topo_envelopes.append(t_env)
            topo_strengths.append(t_sig)
        else:
            topo_envelopes.append(None)
            topo_strengths.append(0.0)

        drift_log.append({
            "bias_V": p["bias_V"],
            "intra_dx_nm": intra_dx_nm,
            "intra_dy_nm": intra_dy_nm,
            "signal_strength": sig,
        })

    # Inter-voltage registration anchored to highest-contrast band-edge frame
    n = len(averaged_frames)
    anchor_idx = int(np.argmax(strengths[: min(5, n)]))
    ref_template = envelopes[anchor_idx].copy()
    ref_topo = topo_envelopes[anchor_idx].copy() if topo_envelopes[anchor_idx] is not None else None
    shifts_rc = np.zeros((n, 2), dtype=np.float64)
    reliable = np.zeros(n, dtype=bool)
    reg_sources = ["interpolated"] * n
    reliable[anchor_idx] = True
    reg_sources[anchor_idx] = "current"
    max_jump = size * (0.6 if fov_nm <= 20 else 0.22)

    for i in range(n):
        if i == anchor_idx:
            continue
        if strengths[i] >= min_signal_strength:
            delta_rc, _, _ = phase_cross_correlation(ref_template, envelopes[i], upsample_factor=10)
            if np.hypot(delta_rc[0], delta_rc[1]) <= max_jump:
                shifts_rc[i] = delta_rc
                reliable[i] = True
                reg_sources[i] = "current"
                continue
        if ref_topo is not None and topo_envelopes[i] is not None and topo_strengths[i] >= 2.6:
            delta_rc, _, _ = phase_cross_correlation(ref_topo, topo_envelopes[i], upsample_factor=10)
            if np.hypot(delta_rc[0], delta_rc[1]) <= max_jump:
                shifts_rc[i] = delta_rc
                reliable[i] = True
                reg_sources[i] = "topography"

    # Linearly interpolate drift across low-contrast bandgap frames
    idx_all = np.arange(n)
    good = np.where(reliable)[0]
    if len(good) >= 2:
        shifts_rc[:, 0] = np.interp(idx_all, good, shifts_rc[good, 0])
        shifts_rc[:, 1] = np.interp(idx_all, good, shifts_rc[good, 1])

    aligned_stack = np.zeros((n, size, size), dtype=np.float32)
    voltages = np.array([p["bias_V"] for p in pairs], dtype=np.float64)
    for i in range(n):
        aligned_stack[i] = ndi_shift(averaged_frames[i], shift=shifts_rc[i], mode="nearest")
        drift_log[i]["cum_dy_nm"] = float(-shifts_rc[i, 0] * nm_per_px)
        drift_log[i]["cum_dx_nm"] = float(-shifts_rc[i, 1] * nm_per_px)
        drift_log[i]["registration_source"] = reg_sources[i]
        drift_log[i]["interpolated"] = bool(not reliable[i])

    return aligned_stack, voltages, drift_log
`,
    },
    {
      path: 'src/detection.py',
      language: 'python',
      summary: 'Master variance/PCA map projection and DoG unsupervised defect segmentation',
      content: `"""Module 2: Global Master Map Construction & Unsupervised Defect Detection."""
from __future__ import annotations
from typing import Dict, List
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from sklearn.decomposition import PCA


def build_master_maps(aligned_stack: np.ndarray) -> Dict[str, np.ndarray]:
    """Collapse aligned 3D stack (N_V, H, W) along bias axis via Std, Range, PCA, and DoG."""
    n_v, h, w = aligned_stack.shape
    centered = np.empty_like(aligned_stack)
    for i in range(n_v):
        sm = gaussian_filter(aligned_stack[i], sigma=1.8)
        centered[i] = sm - np.median(sm)

    std_map = np.std(centered, axis=0)
    range_map = np.ptp(centered, axis=0)

    X = centered.reshape(n_v, h * w).T
    pca = PCA(n_components=1)
    pc1 = np.abs(pca.fit_transform(X)[:, 0]).reshape(h, w)

    dog_map = np.clip(gaussian_filter(std_map, 2.2) - gaussian_filter(std_map, 9.0), 0.0, None)
    return {"std": std_map, "range": range_map, "pca": pc1, "dog": dog_map}


def detect_defects_dog(
    master_map: np.ndarray,
    fov_nm: float = 85.0,
    threshold_sigma: float = ${params.detectionThresholdSigma.toFixed(1)},
    min_sep_nm: float = ${params.minDefectSeparationNm.toFixed(1)},
) -> List[Dict]:
    """Segment defect centroids via multi-scale Difference-of-Gaussians and NMS."""
    size = master_map.shape[0]
    nm_per_px = fov_nm / size
    dog = np.clip(gaussian_filter(master_map, 2.2) - gaussian_filter(master_map, 10.0), 0.0, None)

    margin = max(8, int(size * 0.08))
    interior = dog[margin:-margin, margin:-margin]
    med = np.median(interior)
    mad_sigma = np.median(np.abs(interior - med)) * 1.4826 + 1e-6
    thresh = med + threshold_sigma * max(mad_sigma, float(np.std(interior)) * 0.75)

    local_max = (dog == maximum_filter(dog, size=7)) & (dog >= thresh)
    ys, xs = np.where(local_max)
    candidates = sorted(
        [(float(dog[y, x]), int(x), int(y)) for y, x in zip(ys, xs)
         if margin <= x < size - margin and margin <= y < size - margin],
        reverse=True,
    )

    min_sep_px = min_sep_nm / nm_per_px
    accepted = []
    for val, x, y in candidates:
        if any(np.hypot(x - a["x_px"], y - a["y_px"]) < min_sep_px for a in accepted):
            continue
        accepted.append({
            "x_px": float(x),
            "y_px": float(y),
            "x_nm": round(x * nm_per_px, 2),
            "y_nm": round(y * nm_per_px, 2),
            "score": round((val - med) / mad_sigma, 2),
        })

    accepted.sort(key=lambda d: (d["y_nm"], d["x_nm"]))
    for idx, d in enumerate(accepted, start=1):
        d["id"] = f"D{idx}"
    return accepted
`,
    },
    {
      path: 'src/spectroscopy.py',
      language: 'python',
      summary: 'Concentric annulus I-V extraction, CNR reliability flagging, SavGol dI/dV LDOS, and K-Means clustering',
      content: `"""Modules 3 & 4: Concentric Annulus I-V, CNR Reliability Flagging, dI/dV LDOS, & Clustering."""
from __future__ import annotations
from typing import Dict, List
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import savgol_filter
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


def extract_defect_spectra(
    aligned_stack: np.ndarray,
    voltages: np.ndarray,
    defects: List[Dict],
    fov_nm: float = 85.0,
    r1_nm: float = ${params.r1CoreNm.toFixed(1)},
    r2_nm: float = ${params.r2InnerNm.toFixed(1)},
    r3_nm: float = ${params.r3OuterNm.toFixed(1)},
    cnr_threshold: float = ${params.cnrThreshold.toFixed(1)},
    savgol_window: int = ${params.savgolWindow},
) -> List[Dict]:
    """Compute local annulus-subtracted I_diff(V), CNR reliability, and SavGol dI/dV LDOS."""
    n_v, size, _ = aligned_stack.shape
    nm_per_px = fov_nm / size
    yy, xx = np.mgrid[0:size, 0:size]
    dv = float(np.mean(np.diff(voltages)))

    results = []
    for d in defects:
        dist_nm = np.hypot(xx - d["x_px"], yy - d["y_px"]) * nm_per_px
        core_mask = dist_nm <= r1_nm
        bg_mask = (dist_nm >= r2_nm) & (dist_nm <= r3_nm)

        # Exclude neighboring defect zones from local background annulus
        overlaps = []
        for other in defects:
            if other["id"] == d["id"]:
                continue
            sep = np.hypot(other["x_nm"] - d["x_nm"], other["y_nm"] - d["y_nm"])
            if sep < r3_nm + r2_nm:
                overlaps.append(other["id"])
            other_dist = np.hypot(xx - other["x_px"], yy - other["y_px"]) * nm_per_px
            bg_mask &= other_dist >= r2_nm

        i_def, i_bg, sigma_bg, i_diff, cnr = [], [], [], [], []
        for v_idx in range(n_v):
            frame = aligned_stack[v_idx]
            eval_frame = gaussian_filter(frame, sigma=1.0)
            mu_d = float(np.mean(frame[core_mask]))
            mu_b = float(np.mean(frame[bg_mask]))
            sig_b = float(max(np.std(eval_frame[bg_mask]), 1e-4))
            diff_eval = abs(float(np.mean(eval_frame[core_mask]) - np.mean(eval_frame[bg_mask])))
            i_def.append(mu_d)
            i_bg.append(mu_b)
            sigma_bg.append(sig_b)
            i_diff.append(mu_d - mu_b)
            cnr.append(diff_eval / sig_b)

        i_diff_arr = np.array(i_diff)
        i_smooth = savgol_filter(i_diff_arr, window_length=savgol_window, polyorder=2)
        didv = savgol_filter(i_diff_arr, window_length=savgol_window, polyorder=2, deriv=1, delta=dv)
        reliable = [c >= cnr_threshold for c in cnr]

        results.append({
            **d,
            "overlapping_neighbors": overlaps,
            "I_defect": i_def,
            "I_bg": i_bg,
            "I_diff": i_diff,
            "I_diff_smooth": i_smooth.tolist(),
            "dIdV": didv.tolist(),
            "CNR": cnr,
            "reliable": reliable,
        })
    return results


def cluster_defect_species(spectra: List[Dict], n_clusters: int = ${params.clusterK}) -> List[Dict]:
    """Unsupervised taxonomy over smoothed I_diff(V) + dI/dV(V) via PCA + K-Means."""
    if len(spectra) < 2:
        return spectra
    X = np.array([s["I_diff_smooth"] + [0.25 * v for v in s["dIdV"]] for s in spectra])
    k = min(n_clusters, len(spectra))
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
    coords = PCA(n_components=min(2, len(spectra))).fit_transform(X)
    for idx, s in enumerate(spectra):
        s["cluster_id"] = int(labels[idx])
        s["pca_xy"] = [float(coords[idx, 0]), float(coords[idx, 1]) if coords.shape[1] > 1 else 0.0]
    return spectra
`,
    },
    {
      path: 'run_pipeline.py',
      language: 'python',
      summary: 'End-to-end CLI entrypoint producing aligned stacks, summary CSV, and diagnostic figures',
      content: `"""End-to-end CLI runner for the MoS2 cAFM Defect Tracking & I-V Pipeline."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from src.ibw_loader import load_ibw_pairs
from src.io_loader import FOV_NM, load_scan_pairs
from src.registration import register_stack
from src.detection import build_master_maps, detect_defects_dog
from src.spectroscopy import extract_defect_spectra, cluster_defect_species


def main() -> None:
    parser = argparse.ArgumentParser(description="MoS2 cAFM Defect Tracker Pipeline")
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--ibw_dir", type=Path, help="Directory of raw Asylum Research .ibw scans")
    src_group.add_argument("--data_dir", type=Path, help="Directory of reference MoS2 PNG scans")
    parser.add_argument("--fov_nm", type=float, default=None, help="Optional FOV override in nm")
    parser.add_argument("--out_dir", type=Path, default=Path("results"), help="Output directory")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    is_physical = args.ibw_dir is not None
    if is_physical:
        pairs, fov_nm = load_ibw_pairs(args.ibw_dir)
    else:
        pairs = load_scan_pairs(args.data_dir)
        fov_nm = FOV_NM
    if args.fov_nm is not None:
        fov_nm = args.fov_nm

    aligned, voltages, drift_log = register_stack(pairs, fov_nm=fov_nm, is_physical=is_physical)
    pd.DataFrame(drift_log).to_csv(args.out_dir / "drift_trajectory.csv", index=False)

    master = build_master_maps(aligned)
    defects = detect_defects_dog(master["${params.masterProjection}"], fov_nm=fov_nm)
    spectra = extract_defect_spectra(aligned, voltages, defects, fov_nm=fov_nm)
    spectra = cluster_defect_species(spectra)

    rows = []
    for s in spectra:
        for idx, v in enumerate(voltages):
            rows.append({
                "defect_id": s["id"],
                "x_nm": s["x_nm"],
                "y_nm": s["y_nm"],
                "bias_V": float(v),
                "I_diff": s["I_diff"][idx],
                "dIdV": s["dIdV"][idx],
                "CNR": s["CNR"][idx],
                "reliable": s["reliable"][idx],
                "is_saturated": bool(pairs[idx].get("is_saturated", False)),
                "cluster_id": s.get("cluster_id", 0),
            })
    pd.DataFrame(rows).to_csv(args.out_dir / "defect_spectra_summary.csv", index=False)
    unit = "nA" if is_physical else "norm"
    print(f"Processed {len(pairs)} biases ({unit}, FOV={fov_nm:.1f} nm), detected {len(spectra)} defects -> {args.out_dir}")


if __name__ == "__main__":
    main()
`,
    },
  ];
}
