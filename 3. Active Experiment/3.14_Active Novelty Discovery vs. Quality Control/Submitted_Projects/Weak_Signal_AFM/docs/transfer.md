# When neighbouring measurements share a fault

Use Python 3.12 and install numpy, scipy, scikit-learn, matplotlib and mexpsimu==0.1.1.
The local run used NumPy 2.5.5 and scikit-learn 1.10.0. Run from the repository root.

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/transfer_benchmark.py
python scripts/report_transfer.py
```

[All 540 runs](../results/transfer.csv) use spread sampling, ten shared starting locations and a cap of 50 calls per run. Each pair shares a seed and the same measurement-index schedule of simulated artifacts until a stop. Sample locations may diverge. The reported error is RMSE over eligible pixels divided by the clean target's spatial standard deviation. The 11-pixel window excludes five pixels at each edge. Standard errors describe paired differences over seeds on fixed recordings. They do not measure variation across specimens.

## Conductive AFM

The cAFM replay uses the notebook's two planted regions and the logarithm of mean current over 1.0–1.25 V. Every reading has a lognormal gain multiplier with log standard deviation 0.05. A persistent fault multiplies current by a constant from its first affected call through the end. This is a stress test inspired by [Jiang et al.](https://doi.org/10.3390/ma12030459), not a physical model fitted to their experiment.

The baseline uses the four local checks. The additional check revisits the highest-current retained seed after at least eight observations, between decisions and only if two calls remain. A drop below half the original current triggers a second reference site. Two drops stop the run. The final fit excludes observations since the last successful reference check or the seed batch. Reference calls count toward the cap and do not train the model. A stop can discard good observations, and earlier decisions can use compromised measurements before the next check.

| Simulated condition | Paired starts | Local error | With references | Stops | Lower error with references |
|---|---:|---:|---:|---:|---:|
| Stable gain | 20 | 0.777 | 0.810 | 0 | 3 |
| Transient artifacts only | 20 | 0.825 | 0.834 | 0 | 8 |
| 30% loss | 20 | 0.805 | 0.821 | 0 | 4 |
| 90% loss | 20 | 2.212 | 1.038 | 20 | 20 |
| 75% loss plus transient artifacts | 20 | 1.522 | 1.044 | 20 | 20 |
| Variable loss plus transient artifacts | 80 | 1.020 | 0.915 | 33 | 41 |

The first five conditions use seeds 0–19 and, where relevant, onset uniformly sampled from calls 11–36. In the 90% loss condition the median alarm delay was four calls, measured as alarm index minus onset. No post-onset measurements remained in the final guarded fits. On stable runs the check used 79 of 1,000 calls. The mean paired error change was +0.033 ± 0.007 SE.

The additional stress test used seeds 100–179, gain uniformly sampled from 0.1–0.9 and onset from calls 11–50. The mean paired change was −0.105 ± 0.033 SE. The check caught 31/37 losses above 50% and triggered on 2/43 smaller losses. Late faults can fall after the last check. Median delay among all 33 alarms was five calls. Both controls depend on stable reference locations and healthy starting measurements. A spatially global sample change could look like instrument failure. Travel costs and physical recovery are outside this replay.

## PTO transfer

We used only the first overview channel and mapped the 95th minus 5th percentile of each response. The second channel encodes the average response. The original shape test expects rising current, so it often questions ordinary cyclic traces. The replacement finds the period from the voltage waveform and compares matching phases across sweeps. It flags extreme residuals, exact clipping and high median residuals relative to the span. These thresholds are heuristic. The unchanged model and neighbour checks run afterwards.

| PTO scan | No checks | Original checks | Cycle checks | Unmodified readings rejected, original → cyclic | Injected artifacts caught, original → cyclic |
|---|---:|---:|---:|---:|---:|
| 1.3 µm | 0.522 | 0.664 | 0.530 | 199 → 0 | 15 → 25 of 46 |
| 1.7 µm | 0.639 | 0.851 | 0.639 | 200 → 27 | 12 → 40 of 49 |
| 3 µm | 0.636 | 0.750 | 0.643 | 225 → 9 | 21 → 24 of 46 |

Each scan used seeds 0–19. Transients throughout these experiments use the existing 5% injector. Injected spikes, clipping, contact loss and noise are synthetic. “Unmodified” means no injected artifact. Native faults are unlabeled. The cycle check improves over transferring the original shape rule, with no consistent mapping gain over skipping checks. None of these tests establish the identity of real physical novelties.

### Why the PTO map does not get better

**There is almost nothing to gain.** We added a perfect check: it knows the label of every added artifact, so it catches all of them and rejects
no normal curve. Mean map error of the three scans, 100 new seeds per scan (100–199):

| Method | Map error | Against no checks (± SE) | Artifacts caught | Normal curves rejected |
|---|---:|---:|---:|---:|
| No artifacts at all | 0.581 | −0.007 ± 0.001 | - | - |
| No checks | 0.588 | - | 0 of 810 | 0 of 14,190 |
| Perfect check, no neighbours asked | 0.589 | +0.001 ± 0.002 | 810 of 810 | 0 of 14,190 |
| Perfect check, neighbours asked | 0.598 | +0.009 ± 0.003 | 810 of 810 | 0 of 14,190 |
| Cycle checks (ours) | 0.606 | +0.018 ± 0.003 | 482 of 810 | 283 of 14,190 |

- **An artifact does little harm here.** It changes the mapped PTO number by 0.55 to 0.71 standard deviations of the true map (root mean square),
  against 4.20 in conductive AFM. The PTO number is a 5th to 95th percentile range, which a short spike hardly moves. In conductive AFM
  we map the logarithm of a current, and a lost contact changes it by about 8 standard deviations.
- **A rejected reading is also a lost measurement.** Even without a single artifact the error would be only 0.007 lower, and the perfect check does
  not reach that, because the places it rejects stay empty.
- **Asking neighbours costs measurements.** About 6 of 50 go close to a point we already know instead of to a new place: 2 to neighbours and 3 to 4
  to the follow-up after a novelty. With the same perfect check the map is 0.009 worse when neighbours are asked. That is half of the
  difference between our cycle checks and no checks.

So on PTO the checks answer "is this reading an artifact?", and the map pays a small price for it. With seeds 0–19, as in the table above, the
cycle checks and no checks are too close to tell apart (+0.004 ± 0.005); the 100 new seeds show the price.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/pto_ceiling.py --workers 8   # about six minutes
python scripts/pto_ceiling.py --report
```

[All 1,800 runs](../results/pto-ceiling.csv), seeds 0–19 and 100–199.
