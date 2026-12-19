"""Track T: block_estimate through segment_tip.reconstruct with no GPU visible; time per scan (simulation, tune list)."""
import os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from copilot.official import datasets
from copilot.detect.segment_tip import reconstruct
from copilot.learned.tip_map import block_estimate

assert not torch.cuda.is_available()
print("torch", torch.__version__, "threads", torch.get_num_threads(), "cuda visible:", torch.cuda.is_available(), flush=True)
calls = []
def timed(*a):
    t0 = time.perf_counter(); r = block_estimate(*a); calls.append(time.perf_counter() - t0); return r
done = 0
for i in range(600):
    lab = datasets.label("tune", i)
    if lab["degradation_class"] == 0 or not 100 <= lab["onset_line"] <= 600:
        continue
    s = datasets.generate(lab)
    calls.clear()
    t0 = time.perf_counter(); reconstruct(s["height_trace"], s["height_retrace"], lab["onset_line"], lab["pixel_size_nm"]); tv = time.perf_counter() - t0
    t0 = time.perf_counter(); reconstruct(s["height_trace"], s["height_retrace"], lab["onset_line"], lab["pixel_size_nm"], estimate=timed); tn = time.perf_counter() - t0
    print(f"tune {i}: onset {lab['onset_line']}, {len(calls)} network calls, network part {sum(calls):.1f} s "
          f"(slowest call {max(calls):.2f} s); reconstruct without / with the network {tv:.1f} / {tn:.1f} s", flush=True)
    done += 1
    if done == 4:
        break
