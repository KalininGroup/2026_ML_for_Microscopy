"""Write notebooks/C3_fastest_attractive_scan.ipynb (a beginner's walk-through) and run it.

  py -3.14 scripts/make_c3x_notebook.py
"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "C3_fastest_attractive_scan.ipynb"

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))      # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))       # noqa: E731

md("""
# Challenge 3: the fastest attractive-mode scan

Goal: image the sample as fast as possible while every pixel stays in the **attractive**
regime (phase > 90° after phase centring), the tip-sample force stays small and the image
still records the surface.  Four algorithms are compared in `docs/C3_report.md`:

| version | what it is |
|---|---|
| **A** | the original solution (`afmac.challenges.fastest_attractive`, unchanged) |
| **B** | physics-informed boundary search (`afmac/c3x/algo_b.py`) |
| **C** | B's window and gain stages + a Gaussian-process rate search (`afmac/c3x/algo_c.py`) |
| **D** | B's tuning + a final frame whose line rate adapts line by line (`afmac/c3x/guard.py`) |

Sections 1-5 run offline from saved data and a toy model.  Section 6 shows how to run on
the twin (needs an API key in `SMARTAFM_KEY` or `~/.smartafm/key`; not executed here).
Section 7 shows the live results.
""")
code("""
import sys, json, math
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display
from afmac import core
from afmac.c3x import features, algo_b, algo_c, drive, toy
NM = NN = 1e-9
""")
md("""
## 1. What limits the speed: physics in four numbers

The cantilever (AC240: k = 3.43 N/m, f0 = 60.5 kHz, Q = 120) is driven to a free amplitude
**A0**; the feedback holds the amplitude at **A_sp = r·A0**.

* **Tracking reserve** A0(1-r): how far the surface may drop under the tip before the
  amplitude returns to free and the tip loses the surface (it "parachutes" over a downhill).
* **Amplitude response time** τ = Q/(π f0) ≈ 0.63 ms: the oscillation needs about Q cycles
  to report a change in the surface.
* **Pixel dwell** = 1 / (2 · points · rate): one line is a trace and a retrace in 1/rate s
  (the twin's frame time is lines / rate: 32 s at 1 Hz).
* **τ / dwell**: once it approaches 1, a pixel is over before the amplitude has reported it.
""")
code("""
inst = core.Instrument(k=3.43, f0=60.5e3, q=120, drive_freq=60.4e3, m_per_drive_volt=500e-9,
                       amp_invols=54.5e-9, free_phase=90, A0_tune=20e-9, probe="AC240")
for rate in (1, 2, 4, 6.4, 10):
    p = features.physics(inst, 27.9 * NM, 0.4, rate, 1e-6, 128)
    print(f"{rate:5.1f} Hz: dwell {p['dwell']*1e3:.2f} ms, tau/dwell {p['tau_over_dwell']:.2f}, "
          f"tip speed {p['velocity']*1e6:.0f} um/s, frame {p['frame_seconds']:.1f} s")
""")
md("""
## 2. Attractive or not: every reading counts

A line has 2 × 128 readings (trace and retrace).  A reading is attractive when its phase is
**strictly** above 90°.  Each non-attractive reading gets a cause, which decides the remedy:
first pixel after a change, turnaround, **tracking loss** (amplitude halfway back to free: slow
down or add reserve), **repulsive touch** (force at that pixel: make the interaction gentler),
near the 90° reference, or switching.
""")
code("""
d = json.loads((ROOT / "results/bench/c01_lamellar_c3.json").read_text())
A0, r = d["choice"]["A0"], d["choice"]["r"]
im = features.image_features(d["lines"], A0, A0 * r)
print(f"A on c01: {im['readings']} readings, {im['nonatt']} not attractive -> {100*im['att_frac']:.3f} %")
print("causes:", {k: v for k, v in im["classes"].items() if v})
""")
md("""
## 3. What the original algorithm A did (saved runs, `scripts/c3x_offline.py`)
""")
code("""
import csv
rows = list(csv.DictReader(open(ROOT / "results/c3x/offline/A_runs.csv")))
for x in rows:
    print(f"{x['cond']:15s} rate {float(x['final_rate']):.2f} Hz  tuning {int(x['tuning_lines']):2d} lines = "
          f"{float(x['tuning_sim_s']):4.1f} s  total instrument time {float(x['total_sim_s']):5.1f} s (default 32 s)  "
          f"largest tuning peak {float(x['tune_fmax_nN']):5.0f} nN")
""")
md("""
A's final images are fast, but its tuning costs more instrument time than the frame saves,
and its gain search crosses the loop's stability limit (peaks of 100-240 nN during tuning).

## 4. Algorithm B on a toy model

`afmac/c3x/toy.py` is NOT the twin, only a few rules with the same shape (tracking error
grows with rate, the tip loses the surface on steep downhills).  B first finds an attractive
operating point, then raises the gain in two small steps, then searches the rate:
geometric steps up, then bisection between the fastest good and the first bad rate.
""")
code("""
for relief in (2 * NM, 20 * NM, 80 * NM):
    m = toy.Toy(relief=relief)
    ctx = drive.Ctx(inst, dict(scan_size=1e-6, points=128, lines=32, scan_rate=1.0, scan_angle=0), lambda *a: None)
    out = drive.simulate(algo_b.procedure(log=lambda *a: None), ctx, m)
    print(f"relief {relief/NM:4.0f} nm: A0 {out['A0']/NM:.1f} nm r {out['r']:.2f} gain {out['gain']:.1f} "
          f"final {out['rate']:.2f} Hz after {out['tuning_lines']} lines "
          f"({out['tuning_sim_seconds']:.1f} s); rates tried {[round(s['rate'], 2) for s in out['speed_steps']]}")
""")
md("""
## 5. Algorithm C: a Gaussian process over ln(rate)

C models how the fidelity constraint (trace-retrace error against the limit) grows with
ln(rate) and picks the next rate by expected gain × probability of being acceptable ÷ cost
of one line.  The final rate is always one that was **measured** good.
""")
code("""
x = np.log([1, 2, 4, 8]); y = np.array([-2.0, -1.4, -0.7, 0.2])
g = algo_c.GP1().fit(x, y)
xs = np.linspace(0, np.log(10), 100); mu, sd = g.predict(xs)
plt.figure(figsize=(5, 3)); plt.plot(np.exp(xs), mu); plt.fill_between(np.exp(xs), mu - 2*sd, mu + 2*sd, alpha=.3)
plt.scatter(np.exp(x), y); plt.axhline(0, color="k", lw=.6); plt.xscale("log")
plt.xlabel("rate (Hz)"); plt.ylabel("ln(trace-retrace / limit)"); plt.tight_layout(); plt.show()
""")
md("""
## 6. Running on the twin (not executed here)

```
py -3.14 -m afmac.c3x --algo B       # on whatever sample the account is set to
```
It refuses to start if a run is already queued or running, never changes the sample, and
saves the result under `results/c3x/runs/`.

## 7. Live results
""")
code("""
p = ROOT / "results/c3x/summary.md"
if p.exists():
    txt = p.read_text()
    display(Markdown(txt.split("## Per run")[0]))
for f in ("rate_time_dev.png", "rate_time_val.png", "rate_time_blind.png", "pareto.png", "tuning_traces_dev.png",
          "physics_tr_vs_tau_dwell.png", "d_line_rates.png", "images_blind.png",
          "rate_time_blind3.png", "images_blind3.png"):
    q = ROOT / "results/c3x/figures" / f
    if q.exists():
        display(Image(filename=str(q)))
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
NB.parent.mkdir(exist_ok=True)
ExecutePreprocessor(timeout=300).preprocess(nb, {"metadata": {"path": str(NB.parent)}})
nbf.write(nb, NB)
print("wrote", NB)
