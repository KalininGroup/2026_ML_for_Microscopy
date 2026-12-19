"""Four-GPU pilot of the nuisance search with a CPU float64 correctness check and timings.

Workload: one real panel geometry (default Oh 2021 Fig. 1c, the largest), the full nuisance grid of the blind fit,
against IPT grid cascades. To keep the blind protocol intact the pilot compares numbers between back ends only;
it prints no fitted parameter of the real panel.

    python scripts/real_gpu_pilot.py --out results/real/gpu_pilot.json
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from chreal.panels import load_panel
from chreal.library import Library
from chreal.engine import fit_maps
from chreal.realfit import CONFIG, select, make_search

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="oh2021"); ap.add_argument("--panel", default="fig1c")
ap.add_argument("--n-ref", type=int, default=8, help="cascades in the CPU float64 reference")
ap.add_argument("--batch", type=int, default=16, help="maps in the batched throughput test")
ap.add_argument("--out", default="results/real/gpu_pilot.json")
a = ap.parse_args()

t0 = time.perf_counter()
lib = Library()
p = load_panel(a.dataset, a.panel)
bias, gate, X, nu = select(p)
S = make_search(p, bias, gate)
ref_items = list(range(0, len(lib), max(1, len(lib) // a.n_ref)))[: a.n_ref]
rep = dict(panel=p["key"], search=S.describe(), library=len(lib), load_s=round(time.perf_counter() - t0, 2),
           ref_items=ref_items, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
print(json.dumps(rep["search"]), flush=True)

# CPU reference (NumPy float64, one process)
t = time.perf_counter()
cpu = fit_maps(lib, S, X, devices=None, items=ref_items, topk=8, want_tables=True)
rep["cpu_float64"] = dict(seconds=round(time.perf_counter() - t, 3), cascades=len(ref_items),
                          s_per_cascade=round((time.perf_counter() - t) / len(ref_items), 3))
print("cpu", rep["cpu_float64"], flush=True)

import cupy as cp
names = [cp.cuda.runtime.getDeviceProperties(i)["name"].decode() for i in range(4)]
free = [cp.cuda.Device(i).mem_info[0] // 2 ** 20 for i in range(4)]
rep["gpus"] = [dict(id=i, name=n, free_MiB=int(f)) for i, (n, f) in enumerate(zip(names, free))]
fit_maps(lib, S, X, devices=(0, 1, 2, 3), items=ref_items[:4], topk=8)                 # prewarm (kernel compile)

rep["check"] = {}
for label, dt in (("gpu_float32", np.float32), ("gpu_float64", np.float64)):
    per = []
    for d in range(4):
        t = time.perf_counter()
        g = fit_maps(lib, S, X, devices=(d,), dtype=dt, items=ref_items, topk=8, want_tables=True)
        sec = time.perf_counter() - t
        diff = float(np.max(np.abs(g["tables"] - cpu["tables"])))
        same_best = bool(np.array_equal(g["cfg"], cpu["cfg"]))
        best_diff = float(np.max(np.abs(g["best"] - cpu["best"])))
        per.append(dict(device=d, seconds=round(sec, 3), s_per_cascade=round(sec / len(ref_items), 4),
                        speedup_vs_cpu=round(rep["cpu_float64"]["seconds"] / sec, 1),
                        max_abs_table_diff=diff, max_abs_best_diff=best_diff, same_argmin=same_best))
    rep["check"][label] = per
    print(label, json.dumps(per), flush=True)

# all cascades on four GPUs (float32), and the cascade ranking against a four-GPU float64 run
t = time.perf_counter(); g32 = fit_maps(lib, S, X, devices=(0, 1, 2, 3)); s32 = time.perf_counter() - t
t = time.perf_counter(); g64 = fit_maps(lib, S, X, devices=(0, 1, 2, 3), dtype=np.float64); s64 = time.perf_counter() - t
tot32, tot64 = g32["tk_tot"][:, 0, 0], g64["tk_tot"][:, 0, 0]
rep["four_gpu_full_library"] = dict(
    float32_s=round(s32, 3), float64_s=round(s64, 3), per_device=g32["timing"]["per_device"],
    cpu_extrapolated_s=round(rep["cpu_float64"]["s_per_cascade"] * len(lib), 1),
    speedup_vs_one_cpu_process=round(rep["cpu_float64"]["s_per_cascade"] * len(lib) / s32, 1),
    max_abs_total_diff_32_vs_64=float(np.max(np.abs(tot32 - tot64))),
    same_ranking_top10=bool(np.array_equal(np.argsort(tot32)[:10], np.argsort(tot64)[:10])),
    same_best_cascade=bool(tot32.argmin() == tot64.argmin()),
    min_gap_best_vs_second=float(np.diff(np.sort(tot64)[:2])[0]))
print("4gpu", json.dumps(rep["four_gpu_full_library"]), flush=True)

# batched throughput: many maps of the same geometry (bootstrap-like noisy copies of the panel)
rng = np.random.default_rng(0)
XB = X[None] * (1 + 0.05 * rng.normal(size=(a.batch,) + X.shape))
t = time.perf_counter(); fit_maps(lib, S, XB, devices=(0, 1, 2, 3), topk=8); sB = time.perf_counter() - t
t = time.perf_counter(); fit_maps(lib, S, XB[:2], devices=None, items=ref_items[:2], topk=8); sC = time.perf_counter() - t
cpu_per_map = sC / 2 / 2 * len(lib)
rep["batched"] = dict(maps=a.batch, four_gpu_s=round(sB, 2), maps_per_min_4gpu=round(60 * a.batch / sB, 1),
                      cpu_s_per_map_one_process=round(cpu_per_map, 1),
                      speedup_vs_one_cpu_process=round(cpu_per_map * a.batch / sB, 1),
                      speedup_vs_12_ideal_cpu_processes=round(cpu_per_map * a.batch / sB / 12, 1))
print("batched", json.dumps(rep["batched"]), flush=True)
rep["total_s"] = round(time.perf_counter() - t0, 1)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(rep, indent=1))
print("wrote", a.out)
