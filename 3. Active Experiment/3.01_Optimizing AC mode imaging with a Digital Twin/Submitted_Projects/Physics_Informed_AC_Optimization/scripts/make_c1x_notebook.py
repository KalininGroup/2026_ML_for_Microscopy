"""Write notebooks/C1_force_limited_imaging.ipynb (a beginner's walk-through) and execute it.

  py -3.14 scripts/make_c1x_notebook.py
"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "C1_force_limited_imaging.ipynb"

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Challenge 1: the best AC-mode image under a maximum force

This notebook walks through the problem and the three algorithms compared in
`docs/C1_report.md`:

| version | what it is |
|---|---|
| **A** | the original solution (`afmac.challenges.best_image_under_force`, unchanged) |
| **B** | an improved deterministic search built from A's failure analysis (`afmac/c1x/algo_b.py`) |
| **C** | physics-informed, constrained Bayesian optimisation with Gaussian processes (`afmac/c1x/algo_c.py`) |

Everything up to section 6 runs offline from saved data. Section 6 shows how to run on the
twin; it needs an API key in `SMARTAFM_KEY` or `~/.smartafm/key` and is not executed here.
""")
code("""
import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, matplotlib.pyplot as plt
from afmac.c1x import features, quality, safety, surrogate, algo_b, algo_c, drive, gp
from afmac import engine
NM = NN = 1e-9
""")
md("""
## 1. The physics in four numbers

In amplitude-modulation AFM the cantilever is driven to a free amplitude **A0**; the feedback
loop holds the amplitude at the setpoint **A_sp = r·A0** by moving the tip up and down.

* **Tracking reserve A0(1 − r)**: how far the surface may drop under the tip before the
  amplitude saturates at A0 and the tip loses the surface ("parachuting").
* **Force scale k·A0·√(1 − r²)/Q**: the energy-balance estimate of the average tip-sample
  force. Lower r or larger A0 means harder tapping.
* **Amplitude response time τ = Q/(π f0)**: about 0.63 ms for an AC240 lever, against a
  pixel dwell of 3.9 ms at 1 Hz and 128 points.
* **Integral gain**: higher gain tracks better, until the loop goes unstable. On the twin
  this cliff gives no warning in the force, so its ceiling is taken from measurements.
""")
code("""
inst = surrogate.AC240        # the AC240 constants measured on the twin (k, f0, Q, calibration)
for A0, r in [(3e-9, 0.9), (10e-9, 0.6), (30e-9, 0.5)]:
    f = features.features(inst, A0, r, gain=20, rate=1.0, points=128, relief=10e-9, f_cap=3e-9)
    print(f"A0 {A0/NM:4.0f} nm, r {r}:", {k: round(v, 3) for k, v in f.items()})
print("gain ceiling at A0 = 3, 10, 30 nm:", [round(safety.gain_ceiling(inst, a * NM), 1) for a in (3, 10, 30)])
""")
md("""
## 2. Where algorithm A broke the cap while tuning

A's final images were all within the cap, but 4 of its 8 tuning runs had lines above it.
`scripts/c1x_offline.py` sorted the 13 over-cap lines by cause:
""")
code("""
import csv
rows = list(csv.DictReader(open(ROOT / "results/c1x/offline/violations.csv", encoding="utf8")))
for r in rows:
    print({k: r[k] for k in list(r)[:8]})
""")
md("""
## 3. Judging an image without the ground truth

During tuning an algorithm cannot see the true surface. It needs an observable stand-in for
image error. Several were compared against the true error on all saved development lines
(`results/c1x/offline/proxy_ablation.json`), then one was frozen:
**trace/retrace mismatch + a contact-loss term**.
""")
code("""
abl = json.load(open(ROOT / "results/c1x/offline/proxy_ablation.json", encoding="utf8"))
print(json.dumps(abl, indent=1)[:1500])
""")
code("""
from IPython.display import Image, display
display(Image(str(ROOT / "figures/c1x/proxy_validation.png"), width=700))
display(Image(str(ROOT / "figures/c1x/heatmaps_A0_r.png"), width=700))
""")
md("""
## 4. The force ledger: the cap is hard in every phase

Every line, tuning or final, goes through `safety.ForceLedger`:

* above the cap → recorded as a violation; the setting, and anything at least as aggressive,
  is banned, and the selection margin tightens;
* between the margin (half the cap) and the cap → "uncertain", measured once more;
* tuning and final compliance are reported separately.
""")
code("""
L = safety.ForceLedger(3 * NN)
L.record("tuning", 10 * NM, 0.5, 20, 1.0, 1.0 * NN)
L.record("tuning", 10 * NM, 0.4, 20, 1.0, 3.4 * NN)      # over the cap
print("banned: same setting", L.is_banned(10 * NM, 0.4, 20, 1.0), "| harder", L.is_banned(12 * NM, 0.3, 20, 1.0),
      "| gentler", L.is_banned(10 * NM, 0.5, 20, 1.0))
print("margin now", L.margin() / NN, "nN;", L.summary("tuning"))
""")
md("""
## 5. B and C on a toy model (offline, *not* the twin)

`afmac/c1x/surrogate.py` is a crude synthetic line model. It is only for checking that the
procedures run, stay in budget and never repeat an offending setting. Its numbers say
nothing about image quality on the twin.
""")
code("""
sample = surrogate.ToySample(depth=8 * NM, seed=3)
for name, mod in (("B", algo_b), ("C", algo_c)):
    led = safety.ForceLedger(3 * NN)
    ctx = engine.Ctx(inst, dict(scan_rate=1.0, gain=30.0, points=128), log=lambda *a: None)
    res = drive.simulate(mod.procedure(mod.Config(), led, log=lambda *a: None), ctx, led, sample)
    f = [s["fmax"] / (3 * NN) for s in ctx.lines]
    plt.plot(range(1, len(f) + 1), f, "o-", ms=3, label=f"{name}: A0 {res['A0']/NM:.1f} nm, r {res['r']:.2f}, gain {res['gain']:.0f}")
plt.axhline(1, color="k", ls="--", lw=0.8); plt.axhline(0.5, color="k", ls=":", lw=0.8)
plt.xlabel("tuning line"); plt.ylabel("line peak force / cap"); plt.legend(); plt.title("toy model only")
plt.show()
print(open(ROOT / "results/c1x/toy/toy_summary.md", encoding="utf8").read())
""")
md("""
## 6. Running on the twin (not executed here)

For an unknown sample already loaded on the twin, from the `ac_challenges` folder:

```
py -3.14 -m afmac.c1x --fmax-nN 3 --algo B
```

The benchmark (resumable, never overwrites results) and its evaluation:

```
py -3.14 scripts/c1x_benchmark.py --set dev --dry-run     # list the runs and the estimated twin time
py -3.14 scripts/c1x_benchmark.py --set dev
py -3.14 scripts/c1x_analyze.py
```
""")
code("""
# from afmac.client import SmartAFM
# from afmac.c1x import runner
# res = runner.run(SmartAFM(), 3e-9, algo="B")
# print(res["ledger"])
""")
md("""
## 7. Results

64 live runs of B and C, against A and the twin defaults, on 4 sets: dev, val, blind and
repeat. The full write-up is `docs/C1_report.md`.

* **Tuning force.** B kept every tuning line under the cap on 29 of 32 runs; A did so on
  11 of 32. A's tuning peaks reached 152x the cap.
  * 2 of B's 3 misses are AC160 conditions where even the gentlest setting breaks the cap,
    for any algorithm.
  * The third is a force jump with no warning (val v08, one line at 1.68x the cap).
* **Image quality.** B's final error is the same as A's: B/A has median 0.98 over 27
  paired conditions.
* **C, the Bayesian version,** was never measurably better than B, and worse on 11 of 29
  conditions. **B is the recommended algorithm.**
* **Infeasible caps.** When the cap cannot be met, the runner now takes no final image
  instead of imaging over the cap (the `postfix` set).

`results/c1x/summary.md` is regenerated by `scripts/c1x_analyze.py` from every saved run.
""")
code("""
p = ROOT / "results/c1x/summary.md"
print(p.read_text(encoding="utf8") if p.exists() else "no summary yet: run scripts/c1x_analyze.py")
""")
md("""
### Figures from the live runs

* **Pareto**: peak force during tuning (as a fraction of the cap) against the final image
  error relative to the twin's defaults. Points right of the dashed line broke the cap
  while tuning.
* **Convergence**: every tuning line's peak force, per algorithm.
* **Force model**: algorithm C's predicted against measured peak force for the lines it chose.
* **Images**: the final images side by side, one row per sample condition.
""")
code("""
for name in ("pareto.png", "convergence.png", "force_pred.png", "images_dev.png", "images_val.png", "images_blind.png"):
    f = ROOT / "figures/c1x" / name
    if f.exists():
        print(name); display(Image(str(f), width=800))
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
NB.parent.mkdir(exist_ok=True)
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(NB.parent)}})
nbf.write(nb, NB)
print("wrote", NB)
