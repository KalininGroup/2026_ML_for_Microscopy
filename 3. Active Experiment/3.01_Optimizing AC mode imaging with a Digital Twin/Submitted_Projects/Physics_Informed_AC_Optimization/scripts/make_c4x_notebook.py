"""Write notebooks/C4_self_tuning_feedback.ipynb (a beginner's walk-through) and run it.

  py -3.14 scripts/make_c4x_notebook.py
"""
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "C4_self_tuning_feedback.ipynb"

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))      # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))       # noqa: E731

md("""
# Challenge 4: self-tuning AFM feedback, explained from the ground up

**Goal:** set up the AFM's feedback with no operator input. That means choosing the
oscillation amplitude, the setpoint and the feedback gain, then keeping them suitable
while the image is scanned. The full report is `docs/C4_report.md`.

Sections 1-6 run offline, from saved measurements and a small toy model.
Section 7 shows how to run on the digital twin. It needs an API key and is not executed here.
Section 8 shows the live results.
""")
code("""
import sys, json, math
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display
from afmac import core
from afmac.c4x import features, states, rls, init, control, drive, toy
NM, NN = 1e-9, 1e-9
""")
md("""
## 1. How AC-mode (amplitude-modulation) feedback works

- The cantilever is driven near resonance and oscillates with a **free amplitude A0**.
- Near the surface, tip-sample forces reduce the amplitude.
- The feedback moves the sample in z so that the measured amplitude stays at the **setpoint**
  A_sp = r·A0, where r is the setpoint ratio.
- The z motion needed to do this is recorded as **Height**, which is the image.
- The **amplitude error** e = A_measured − A_sp is what the feedback has not yet corrected.

The digital twin's z loop is an **integral** controller: z changes at a rate proportional to
K·e. The API exposes only one feedback parameter, the integral gain K (0–100). There is no
proportional gain, derivative gain or bandwidth setting. Our Python controller cannot act
inside a line. It can only change settings *between* lines, while the twin runs its own fast
loop.

- **Tracking lag.** When the surface rises or falls, the loop needs time to follow. The
  trace (left-to-right) and retrace (right-to-left) images then disagree.
- **Response time.** The lever's own amplitude response time is τ = Q/(π f0), 0.63 ms on the
  AC240. That is short against the 3.9 ms a pixel takes at 1 Hz with 128 points.
""")
code("""
inst = core.Instrument(k=3.43, f0=60.5e3, q=120, drive_freq=60.4e3, m_per_drive_volt=500e-9, amp_invols=54.5e-9,
                       free_phase=90, A0_tune=20e-9, probe="AC240")
p = features.physics(inst, A0=13.3*NM, r=0.5, rate=1.0)
{k: (round(v*1e9, 2) if k in ('A_sp', 'reserve') else round(v, 6)) for k, v in p.items()}
""")
md("""
## 2. Gain: too low, right, too high

The saved runs show a very regular law. Below a critical gain, the amplitude error falls
exactly as **1/K**: the product err·K (we call it the *tracking demand* a) stays constant
within 1–3 %. Above the critical gain the loop does not degrade gradually. It **jumps**:
- in one line the error grows 2–7×;
- the error turns high-frequency (its sign alternates pixel to pixel);
- the peak force rises 10–100×.

The figure is the saved AC240 gain map, with every gain measured twice at two amplitudes.
""")
code("""display(Image(filename=str(ROOT/'results/c4x/figures/gain_map.png')))""")
md("""
**Noise versus oscillation.** On a flat, slightly rough sample, the error is spatially
"white", so its lag-1 autocorrelation is negative at *every* gain. The original rule
(A: lag1 < −0.15 means oscillation) therefore cut the gain 7 times on the flat sample, and
the error **rose** from 77 to 170 pm. The new rule asks for *growth* of err·K together
with a second signal: a rise in the high-frequency share, a force jump, or a lag drop.
""")
code("""display(Image(filename=str(ROOT/'results/c4x/figures/flat_false_alarm.png')))""")
md("""
## 3. Features and states

`features.line_features` turns one scanned line (trace and retrace) into about 40 numbers:
- amplitude-error RMS, percentiles, bias and autocorrelation at lags 1–3;
- the high-frequency fraction, the second-difference "ring" ratio and a noise estimate;
- trace/retrace disagreement and edge shift;
- relief and slope;
- peak and percentile forces, and phase.

`states.diagnose` turns those numbers into overlapping states, each with its evidence.
""")
code("""
ref = dict(a_demand=1e-9, hf_frac=0.2, lag1=0.5, ring=1.5, fmax=1*NN, f99=0.8*NN)
cfg = states.StateConfig()
examples = {
  'stable':               dict(a_demand=1.02e-9, hf_frac=0.21, lag1=0.48, ring=1.5, fmax=1*NN, f99=0.8*NN),
  'flat, noise-like':     dict(a_demand=1.05e-9, hf_frac=0.6, lag1=-0.4, ring=2.8, fmax=0.6*NN, f99=0.4*NN),
  'oscillating (jump)':   dict(a_demand=4e-9, hf_frac=0.8, lag1=-0.5, ring=3.0, fmax=60*NN, f99=40*NN),
  'force above budget':   dict(a_demand=1e-9, hf_frac=0.2, lag1=0.5, ring=1.5, fmax=8*NN, f99=6*NN),
}
for k, f in examples.items():
    print(f"{k:22s}", states.diagnose(f, ref, cfg)['states'])
""")
md("""
## 4. Online system identification with recursive least squares

The model is log(err) = θ0 + θ1·log K + θ2·log(slope / slope_ref). The slope term keeps a
steeper line from being blamed on the gain, and the expected value of θ1 is −1.

**Recursive least squares (RLS)** updates θ one line at a time. With features φ, a
measurement y, a forgetting factor λ and the covariance P:

    L = P φ / (λ + φᵀ P φ)        gain of the update
    θ ← θ + L (y − φᵀ θ)          move toward the new measurement
    P ← (P − L φᵀ P) / λ          less uncertainty, but λ < 1 forgets old data

- **λ = 1** remembers everything.
- **λ = 0.9** gives an effective memory of about 1/(1−λ) = 10 lines.

We chose λ = 0.90 offline, because it had the smallest one-step-ahead prediction error on A's
saved frames (0.90 to 1.00 tested). Each prediction is made **before** its update, so the
**residual** z = (measured − predicted)/uncertainty is an honest surprise measure. On A's ramps:
- z was 8–35 at the genuine instabilities;
- z was below 1 where A rejected a gain wrongly (flat, blazed).
""")
code("""
m = rls.RLS(2, lam=1.0, p0=1.0, theta0=[0.0, -1.0])
rng = np.random.default_rng(0)
for K in [10, 12.5, 15.6, 19.5, 24.4, 30.5]:
    y = math.log(1.3e-9 / K) + rng.normal(0, 0.02)
    yp, sd = m.predict([1, math.log(K)])
    m.update([1, math.log(K)], y)
    print(f"K {K:5.1f}  measured {math.exp(y)*1e12:6.1f} pm  predicted {math.exp(yp)*1e12:7.1f} pm")
print('theta1 =', round(m.theta[1], 3))
yp, sd = m.predict([1, math.log(38.1)])
print(f"an unstable line at K 38 measuring 236 pm would be z = {(math.log(236e-12)-yp)/sd:.0f} sigma above the model")
""")
display_code = """display(Image(filename=str(ROOT/'results/c4x/figures/rls_ramps.png')))"""
code(display_code)
md("""
**Change detection.** CUSUM adds up standardized residuals minus a small allowance k and
signals when the sum passes h. One edge on the surface does not trigger it; a persistent
shift does, for example a rougher region or a faster scan. D then re-learns rather than
resetting on every feature.
""")
code("""
c = rls.CUSUM(k=0.5, h=4)
print('one 3-sigma edge   :', [c.update(z) for z in [0.2, 3.0, -0.1, 0.3, 0.0]])
c = rls.CUSUM(k=0.5, h=4)
print('persistent +2 shift:', [c.update(z) for z in [0.2, 2, 2, 2, 2]])
""")
md("""
## 5. The algorithms

| | initial tuning | during the image |
|---|---|---|
| **A** (original) | amplitude ladder, then a gain ramp ×1.25 that *crosses* the boundary; gain = 0.6 × first unstable | gain ×0.8 on lag1 < −0.15; +10 % after 12 clean lines; r + 0.05 on every line over 5 nN |
| **fixed** | shared init (below) | nothing changes (the matched reference) |
| **B** | shared init | deterministic supervisor: severe → ×0.7 at once; a weak warning must repeat; force → setpoint; settling and dead band |
| **C** | shared init | RLS proposes K ×{0.9, 1, 1.1} within the verified range; a large residual cuts the gain |
| **D** | shared init | B's supervisor first; C's proposals only when confident; CUSUM; a model move followed by growth is reverted and locked |

The **shared initial tuning** (`init.py`) works in two steps:
1. **Operating point:** start at A0 13.3 nm (AC240) and measure r 0.7 and 0.5. Keep the
   most tracking reserve whose force is within 0.7 × budget, stepping one amplitude rung
   down after a force failure.
2. **Gain ramp:** ×1.25, then ×1.12 near an **estimated ceiling** of 0.8 × 160/√(A0/nm).
   That ceiling is fitted to every boundary observed in saved AC240 data. The ramp stops at
   the first precursor and never knowingly crosses the boundary. A force spike counts
   against the gain only if it is absent at the previous gain and comes back at the new one.
   The final gain is 0.85 × the highest verified gain.
""")
code("""
m = toy.Toy()                       # toy plant: err = a/K below K_c(A0); a jump above it
ctx = drive.Ctx(inst, dict(scan_size=1e-6, points=128, lines=32, scan_rate=1.0, scan_angle=0), lambda *a: None)
ch = drive.simulate(init.procedure(log=print), ctx, m)
print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in ch.items() if k in ('gain', 'gain_ok', 'ceiling_est', 'stop')},
      'A0', round(ch['A0']/NM, 1), 'nm; lines', len(ctx.lines), '; toy K_c', round(m.kc(ch['A0']), 1))
""")
md("""
## 6. Recovery from an unsuitable gain (toy)

Controller B starts at 0.3 × the tuned gain. It recognises **under-response**:
- the error is smooth (lag1 > 0.25);
- there is no growth;
- the gain is below the verified value.

On two such lines in a row it steps the gain up ×1.25, with one settling line after each change.
""")
code("""
c = control.B(inst, ch['A0'], ch['r'], 0.3*ch['gain'], 1.0, ref=ch['ref'], gain_ok=ch['gain_ok'])
c.K0 = ch['gain']
drive.simulate_frame(c, toy.Toy(seed=3))
g = [e['gain_next'] for e in c.log]
plt.figure(figsize=(5, 2.5)); plt.step(range(len(g)), g, where='mid'); plt.axhline(ch['gain'], ls=':')
plt.xlabel('line'); plt.ylabel('gain'); plt.title('B recovering from 0.3x the tuned gain (toy)'); plt.show()
""")
md("""
## 7. Running on the twin

```
py -3.14 -m afmac.c4x --algo B        # or D, C, fixed; --algo A = the original
```

The command:
- refuses to start if a run is queued or running;
- never changes the sample;
- requests no Truth.

Benchmarks: `py -3.14 scripts/c4x_benchmark.py --set val` (resumable; one tuning followed by
matched final frames), then `py -3.14 scripts/c4x_analyze.py`.
""")
md("## 8. Live results")
code("""
p = ROOT / "results/c4x/summary.md"
if p.exists():
    display(Markdown(p.read_text(encoding='utf8').split("## Per frame")[0]))
for f in ("ablation.png", "pareto.png", "tuning_cost.png", "images_val.png", "images_blind.png", "gain_vs_line_dynamic.png",
          "timeline_c01_lamellar_B_low.png", "timeline_c06_stiffsoft_D_rate.png", "rls_frames_D.png"):
    q = ROOT / "results/c4x/figures" / f
    if q.exists():
        display(Markdown(f"**{f}**")); display(Image(filename=str(q)))
""")
md("""
## 9. How to read the results

- **Matched comparisons.** Fixed, B, C and D share *one* tuning and start from identical
  settings, so their differences come only from what happens during the image. Pixels are
  not independent replicates; the unit of comparison is the condition.
- **What replay can show.** Offline replay shows how a detector would have judged recorded
  lines. It cannot show what a different control trajectory would have produced.
- **Estimated vs observed boundary.** The gain ceiling is an *estimated* boundary. It is fitted
  on AC240 at 1 Hz and is unverified on other probes and rates. It is never reported as observed.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
NB.parent.mkdir(exist_ok=True)
ExecutePreprocessor(timeout=300, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(NB.parent)}})
nbf.write(nb, NB)
print(f"wrote {NB}")
