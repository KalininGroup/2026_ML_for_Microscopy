import { runCompletePipeline } from './dsp';
import type { BiasPairInput, PipelineOutput, PipelineParams } from './types';

export interface PipelineWorkerRequest {
  requestId: number;
  pairs: BiasPairInput[];
  fovNm: number;
  params: PipelineParams;
  manualProbes: Array<{ id: string; label: string; xNm: number; yNm: number }>;
}

export type PipelineWorkerResponse =
  | { requestId: number; output: PipelineOutput }
  | { requestId: number; error: string };

const workerScope = self as unknown as {
  addEventListener: (
    type: 'message',
    listener: (ev: MessageEvent<PipelineWorkerRequest>) => void
  ) => void;
  postMessage: (message: PipelineWorkerResponse) => void;
};

workerScope.addEventListener('message', (event) => {
  const { requestId, pairs, fovNm, params, manualProbes } = event.data;
  try {
    const output = runCompletePipeline(pairs, fovNm, params, manualProbes);
    workerScope.postMessage({ requestId, output });
  } catch (err) {
    workerScope.postMessage({
      requestId,
      error: err instanceof Error ? err.message : 'Pipeline execution failed in worker.',
    });
  }
});
