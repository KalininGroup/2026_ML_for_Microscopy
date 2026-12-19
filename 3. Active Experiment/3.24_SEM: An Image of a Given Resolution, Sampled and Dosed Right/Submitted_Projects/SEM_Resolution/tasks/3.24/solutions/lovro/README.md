# 3.24 SEM S1: one image at a given resolution, Nyquist-sampled, with just enough dose

**Tool:** `s1_tool.py` (class `S1Tool`). **Evaluation:** `evaluate.py`, on the official harness (option B, in-process)
with the official scorer `mlm3.sem.score.score_s1`.

## Result: 36 / 36 runs pass, mean score 0.933

| task | runs (seeds 1–12) | pass | mean score | instrument time | probe d50 | pixel | CNR (min) |
|---|---|---|---|---|---|---|---|
| S1-a 15 kV, 2 nm | 12 | 12 | 0.910 | 5.9 s | 0.63–0.64 nm | 0.83 nm | 16.4 |
| S1-b 5 kV, 4 nm | 12 | 12 | 0.931 | 4.5 s | 0.88–1.25 nm | 1.67 nm | 11.5 |
| S1-c 15 kV, 10 nm (2048×1536) | 12 | 12 | 0.960 | 2.5 s | 2.7–6.7 nm | 4.17 nm | 14.3 |

(`eval_v4.log`, `eval_S1-a_S1-b_S1-c.json`.) Score = 1/(1 + t/60 s) for a passing image, 0 for a failing one.

## How it works (only images and SmartSEM read-backs: no twin truth, no `Twin*` calls)

1. **Keep the start-up beam** (20 µm aperture, ~8.7 nA). Its probe (d50 0.6–0.9 nm) is far below every target, and
   the large current makes every frame cheap. Changing aperture or condenser costs instrument time and buys nothing.
2. **Backscatter detector, all four segments (aBSD A+B+C+D).** Au/C contrast-to-noise per incident electron is about 9× the
   InLens's, so the fastest scan rate (rate 0) already gives CNR ≫ 5 on the final frame.
3. **Focus from images.** A multiscale through-focus search on 512×384 frames at the fastest rate:
   * a wide capture stage at a 20 nm pixel with 3 µm WD steps (seed 10 starts 6.8 µm out of focus; at the final
     pixel the image is then featureless, and the search lost the focus before this stage was added);
   * a 4 nm pixel with 0.8 µm steps, then the final pixel with 0.5 µm and 0.15 µm steps;
   * each scan walks outwards if the peak sits on an edge, and the peak position comes from a parabola vertex;
   * sharpness = band power (|k| 0.06–0.3 cycles/px) **minus the white shot-noise floor** (median power at
     |k| > 0.42), over the low-frequency power. The noise-floor subtraction makes it dose-independent: without it
     noise reads as "sharp" when the image is blurred.
4. **Stigmation** (2 nm and 4 nm targets): a coordinate search on AP_STIG_X/Y with parabola fits, then a refocus. For
   the 2 nm target a second, finer stig + refocus round (`PLAN_FINEST`). Without it seeds 3 and 5 ended at d50
   2.01 nm against the 2.00 nm target and failed. The 10 nm target tolerates the start-up astigmatism, so it skips
   stigmation (12 frames in all).
5. **One final frame** at the task's store, pixel = target/2.4 (inside the Nyquist window target/3…target/2), scan
   rate 0.

## What we learned along the way

* A pass is worth ~0.9 and a failure 0, so the frame budget was tuned for pass rate first and time second.
  Each extra focusing frame costs ~0.13 s, about 0.002 in score.
* Failures came from (a) losing focus when starting far out of focus: fixed by the 20 nm-pixel capture stage;
  (b) borderline resolution at 2 nm: fixed by the second stigmation round. Pass rate went from 34/36 to 36/36.
* CNR comes out at 11–18, well above 5. Scan rate 0 is already the fastest, so the dose cannot be cut further
  without a smaller store, and the store is fixed by the task.

## Reproduce

```bash
cd t3.24 && source ../.venv/bin/activate      # EDMORE (ext/EDMORE) + MLM3_Challenges (ext/) via envsem.py
python evaluate.py S1-a,S1-b,S1-c 1,2,3,4,5,6,7,8,9,10,11,12
```
On the real GeminiSEM 500 or the EDMORE twin (option A) the same tool runs unchanged: it only calls
`Get/Set/Execute/Grab`.
