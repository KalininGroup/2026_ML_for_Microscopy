import React, { useMemo, useState } from 'react';
import { Check, Copy, Download } from 'lucide-react';
import type { PipelineOutput, PipelineParams } from '../pipeline/types';
import {
  buildDriftCsv,
  buildSpectroscopyCsv,
  generatePythonRepoFiles,
  triggerFileDownload,
} from '../utils/export';

interface PythonRepoViewProps {
  output: PipelineOutput;
  params: PipelineParams;
}

export function PythonRepoView({ output, params }: PythonRepoViewProps) {
  const files = useMemo(() => generatePythonRepoFiles(params), [params]);
  const [selectedPath, setSelectedPath] = useState<string>(files[2]?.path ?? files[0].path);
  const [copied, setCopied] = useState(false);

  const activeFile = files.find((f) => f.path === selectedPath) ?? files[0];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(activeFile.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Fallback ignored in restricted clipboard contexts
    }
  };

  const handleDownloadJsonSummary = () => {
    const summary = {
      dataset: 'MoS2 bias-dependent cAFM (82 frames, +2.00 V to -2.00 V)',
      fovNm: output.fovNm,
      params,
      pcaVarianceExplained: output.pcaVarianceExplained,
      clusters: output.clusters,
      defects: output.defects.map((d) => ({
        id: d.id,
        label: d.label,
        masterXNm: d.masterXNm,
        masterYNm: d.masterYNm,
        estimatedRadiusNm: d.estimatedRadiusNm,
        clusterLabel: d.clusterLabel,
        reliableCount: d.reliableCount,
        maxCnr: d.maxCnr,
        contrastInversion: d.contrastInversion,
        unreliableRanges: d.unreliableRanges,
        inGapPeaks: d.inGapPeaks,
        spectrum: d.spectrum,
      })),
    };
    triggerFileDownload(
      'mos2_cafm_results.json',
      JSON.stringify(summary, null, 2),
      'application/json'
    );
  };

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-4 pb-5 border-b border-[#E5E5E5]">
        <div>
          <p className="kicker text-[10.5px]">Reproducibility</p>
          <h2 className="font-serif text-2xl font-medium text-[#1A1A1A] mt-0.5">
            Python Pipeline &amp; Results Export
          </h2>
          <p className="font-serif text-[14.5px] text-[#525252] mt-1 prose-measure">
            Modular Python implementation tailored to the{' '}
            <code className="font-mono text-xs text-[#1A1A1A]">MoS2_XXXX__pos/negXpXXXV.png</code>{' '}
            schema and synchronized to your currently tuned parameters.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={() =>
              triggerFileDownload('mos2_defect_spectra.csv', buildSpectroscopyCsv(output), 'text/csv')
            }
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs text-[#1A1A1A] border border-[#C9C6BE] hover:border-[#1A1A1A] transition-colors whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            Spectra CSV
          </button>
          <button
            type="button"
            onClick={() =>
              triggerFileDownload('mos2_drift_trajectory.csv', buildDriftCsv(output), 'text/csv')
            }
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs text-[#1A1A1A] border border-[#C9C6BE] hover:border-[#1A1A1A] transition-colors whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            Drift CSV
          </button>
          <button
            type="button"
            onClick={handleDownloadJsonSummary}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs text-[#1A1A1A] border border-[#C9C6BE] hover:border-[#1A1A1A] transition-colors whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            Full JSON
          </button>
        </div>
      </div>

      {/* Repository Layout + Code Viewer */}
      <div className="grid grid-cols-1 lg:grid-cols-[280px_1fr] gap-8 items-start">
        <aside className="border-t border-[#1A1A1A] divide-y divide-[#E5E5E5] border-b border-b-[#1A1A1A]">
          <div className="py-2.5 px-1">
            <h3 className="font-mono text-xs font-medium text-[#525252]">
              mos2-cafm-defect-tracker/
            </h3>
          </div>
          {files.map((f) => {
            const isSel = f.path === activeFile.path;
            return (
              <button
                key={f.path}
                type="button"
                onClick={() => setSelectedPath(f.path)}
                className={`w-full text-left py-3 px-2 transition-colors ${
                  isSel ? 'bg-[#EDF1F6]/80' : 'hover:bg-[#F3F1EC]/60'
                }`}
              >
                <div
                  className={`font-mono text-xs truncate ${
                    isSel ? 'text-[#1E3A5F] font-medium' : 'text-[#1A1A1A]'
                  }`}
                >
                  {f.path}
                </div>
                <p className="text-[11px] text-[#525252] mt-1 line-clamp-2">{f.summary}</p>
              </button>
            );
          })}
        </aside>

        <div className="min-w-0 border border-[#E5E5E5] bg-[#FFFFFF]">
          <div className="px-4 py-2.5 border-b border-[#E5E5E5] bg-[#FAF9F6] flex flex-wrap items-center justify-between gap-3">
            <div className="min-w-0">
              <span className="font-mono text-xs font-medium text-[#1A1A1A]">
                {activeFile.path}
              </span>
              <span className="text-xs text-[#525252] ml-2">· {activeFile.summary}</span>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleCopy}
                className="inline-flex items-center gap-1.5 px-3 py-1 text-xs text-[#1A1A1A] border border-[#C9C6BE] hover:border-[#1A1A1A] transition-colors whitespace-nowrap"
              >
                {copied ? <Check className="w-3.5 h-3.5 text-[#1E3A5F]" /> : <Copy className="w-3.5 h-3.5" />}
                {copied ? 'Copied' : 'Copy'}
              </button>
              <button
                type="button"
                onClick={() =>
                  triggerFileDownload(
                    activeFile.path.split('/').pop() || 'script.py',
                    activeFile.content,
                    'text/plain'
                  )
                }
                className="inline-flex items-center gap-1.5 px-3 py-1 text-xs text-white bg-[#1E3A5F] hover:bg-[#152B47] transition-colors whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5" />
                Download
              </button>
            </div>
          </div>

          <pre className="p-5 text-xs font-mono leading-relaxed text-[#1A1A1A] overflow-x-auto max-h-[600px] overflow-y-auto bg-[#FFFFFF]">
            <code>{activeFile.content}</code>
          </pre>
        </div>
      </div>
    </div>
  );
}
