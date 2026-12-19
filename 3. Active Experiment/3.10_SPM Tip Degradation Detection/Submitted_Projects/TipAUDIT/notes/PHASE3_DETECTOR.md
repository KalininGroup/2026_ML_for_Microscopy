# Phase 3 - the online detector

Numbers: [results/metrics.md](../results/metrics.md). Trade-off table:
[results/phase3_tradeoff.md](../results/phase3_tradeoff.md). Figures:
`results/figures/phase3_alarm_examples.png`, `results/figures/phase3_tradeoff.png`.
Reproduce everything with `.\scripts\reproduce.ps1`.

## The detector in one paragraph

`CombinedDetector` (in `src/tipdet/detectors.py`) runs two alarms on every incoming line
and fires when either one does.

1. **Spike alarm** - a statistical change detector. The scene changes smoothly from one
   line to the next, and a changed tip can only *add* height. So it measures the one-line
   upward jump `J = d(c) - (d(c-1) + d(c+1)) / 2` with `d(y) = z(y) - z(y-1)`, keeps only
   what stands out of the trace/retrace noise, discounts two-sided changes (a scene edge
   goes up *and* down), and divides by the largest such jump seen earlier in the same scan.
   It fires on the line after an abrupt change. About 0.3 ms per line.
2. **Network alarm** - a small causal CNN (59 k parameters, sees the last 33 lines,
   `src/tipdet/model.py`). It is trained only on scans made with the organizers'
   simulator, never on the public scans. Its score is the lowest damage logit of the last
   3 lines, so one odd line cannot fire it.
3. **Each scan is its own control.** No onset is possible in the first 10 % of a scan
   (organizers' sampling rule). If the network is already suspicious there, that start-up
   excess over a typical clean scan is subtracted from all later scores. This matters for
   real AFM images of DNA, which look "blunt" to the network from the first line.

`p_deg = sigmoid(largest evidence so far)`, where evidence 0 is the level each alarm is
allowed to reach on clean training scans. The alarm is `p_deg > 0.5`.

## Results (streamed line by line, official scoring code)

Validation, 50 scans (40 damaged, 10 clean); every threshold and constant set on the
training scans only.

| Detector | False alarms (clean) | Caught / premature / missed | Latency mean | Latency median | ms per line |
| --- | --- | --- | --- | --- | --- |
| Lower bound (flag at first visible line) | 0 of 10 | 39 / 0 / 1 | 22.0 | 0.0 | - |
| Organizers' baseline | 1 of 10 | 16 / 1 / 23 | 283.2 | 184.0 | 13.6 |
| Spike alarm only | 1 of 10 | 20 / 1 / 19 | 223.8 | 65.0 | 0.28 |
| Network only (v2) | 0 of 10 | 30 / 0 / 10 | 130.5 | 51.0 | 3.2 |
| **Combined (ours)** | 1 of 10 | **33 / 1 / 6** | **112.7** | **2.5** | 3.5 |

Combined detector by class, validation (caught of 10, median latency in lines):
blunting 9, 88 - fracture 9, 1 - double tip 7, 2.5 - debris 8, 1.

Training scans (150): combined 96 / 3 / 21, mean 116.0, median 1.5, 1 false alarm of 30
(organizers' baseline: 49 / 12 / 59, mean 323.8, median 238.0).

Real-time: about 3 ms per line on one CPU core (it varies a little from run to run with
machine load); a scan line takes hundreds of ms to acquire.

## How it was built

- **Simulated training data** (`scripts/make_sim_data.py`): 4,500 strips of 320 lines,
  drawn with the organizers' simulator (their tip sampler, confounders and line rates),
  with the onset inside the strip. The label for each line is "is damage visible in the
  last 33 lines?", using the organizers' own 0.3 nm observability rule.
- **Scene types.** 3,000 strips use the organizers' six analytic scene types. About one
  public scan in seven uses other sources (flat-topped shapes, DNA strands, large blobs,
  real DNA images). A network trained on the six types alone (v1) false-alarmed on those,
  which forced its threshold up everywhere. `src/tipdet/scenes.py` generates look-alikes;
  1,500 strips of them were added for v2.
- **v1 versus v2.** On simulated hold-out strips v2 scores lower than v1 (it has more
  variety to cover with the same size). On the real scans v2 is much better: network
  alone, validation mean latency 232.8 -> 130.5 lines.
- **Thresholds** (`scripts/calibrate_combined.py`): the official rule tolerates 1 false
  alarm on the 30 clean training scans. The script picks the pair (spike threshold,
  network threshold) that keeps both alarms together within that budget and has the
  lowest mean latency on the training scans. Result in `models/combined.json`.

## Trade-off: latency versus false alarms

`results/figures/phase3_tradeoff.png`. Allowing no false alarm at all on the clean
training scans roughly doubles the mean latency (112.7 -> 219.3 on validation). Beyond
the official budget the gain is small: allowing 6 of 30 lowers the validation mean from
112.7 to 96.2, and beyond that it gets worse again, because looser thresholds fire before
the onset, which the scoring treats like a miss.

## What is still wrong

Validation scans not caught within 30 lines (16 of 40), by cause:

- **Gradual blunting is slow** (6 scans caught 69-342 lines late, 1 missed). The damage
  only becomes visible 14-70 lines after the onset, and then grows slowly.
- **Small changes on thin fibers at 5 nm/px** (4 scans, changes of 1.9-2.7 nm): 3 caught
  44-261 lines late, 1 missed.
- **Double tip with little to see** (3 missed; one of them is never visible by the
  organizers' own criterion).
- **One debris pickup missed** on a large-blob scene, where the change first becomes
  visible 79 lines after the onset.
- **One premature alarm** on a flat-topped-shapes scene: the spike alarm fired when the
  scan line reached the flat top of a shape.

Separately, there is **one false alarm** on the 10 clean validation scans (a large-blob
scene, line 168). With 10 clean scans one false alarm reads as 10 %; pooled over all 40
public clean scans it is 2 of 40 = 5 %, exactly the limit.

## Honest caveats

- The constants are fitted on training scans only, but while designing the detector we
  looked at validation numbers for several variants. Validation is therefore not a fully
  untouched test; the organizers' hidden scans are.
- Tried and left out: letting small rises of the network score accumulate over many
  lines (CUSUM). With the v1 network it cut misses (validation mean 176 -> 118) but added
  premature alarms and worsened the median (5.5 -> 24.5). Worth revisiting once we know
  whether mean or median decides the ranking.
- Class probabilities currently come straight from the network's class head
  (macro-F1 0.54 on validation). Classification is Phase 4.

## The 90-degree scan

Not used. The detector interface `step(y, row_trace, row_retrace)` has no way to request
one; `rescan_perpendicular` exists only in the simulator.
A perpendicular scan could help confirm the network alarm on slow blunting.
