# One low reading, three possible causes

A conductive AFM tip that loses sensitivity also reports low currents at nearby pixels. Checking a neighbour can therefore reinforce a wrong decision. Going back to known sites tests whether the change followed the tip.

![Final decisions for three matched causes of the same low reading](same_reading.png)

## What changed when the microscope revisited two known sites?

In 200 matched simulations of severe tip loss, the local checks alone labeled the first weak reading a possible discovery 169 times. Adaptive reference visits stopped all 200 scans and removed the affected batch. **None of those 169 false discovery labels remained.** With a planted insulating patch instead, both policies flagged exactly the same 169 of 200 patches at the first low reading. Both rejected the same 167 of 200 one-time bad readings.

The reference visits let the system correct an early mistake. They do not prevent a provisional wrong label before the reference check. The median stop came four measurements after the first weak reading (range 4–19). No weak reading remained in the final fit in these severe-loss simulations. This does not imply a complete map.

| What changed at reading 11 | Outcome scored at the end | Spread, local → revisits | Random, local → revisits |
|---|---|---:|---:|
| A patch of low conductivity | Candidate discovery at 11 | 89 → 89 | 80 → 80 |
| A single faulty measurement | Rejection of reading 11 | 89 → 89 | 78 → 78 |
| Tip sensitivity fell and stayed low | False discovery label at 11 | 89 → 0 | 80 → 0 |
| No added change | Candidate discovery at 11 | 2 → 2 | 6 → 6 |

Each cell compares two policies on 100 matched starts. The no-change runs cost 2.17 reference readings on average (within the 50-call limit), with no warnings or stops. Unmodified readings may still be interesting. Their physical interpretation is unknown.

## How the comparison works

1. Use one recorded sample, `artificial_defect_cAFM` from Yongtao Liu’s [mexpsimu](https://pypi.org/project/mexpsimu/0.1.1/). Match the first ten sites and their full curves across conditions. The next site is chosen by the existing spread or random policy. No decision rule receives a simulated cause.
2. At that site give the loop exactly the same 128-point curve, scaled to 10% of the original signal, in three different simulations. For a patch, this reduction applies at all sites within three pixels of the target throughout the scan. For a one-off artifact, it applies only to call 11. For a weak tip, it affects every call from 11 onward. A fourth control has no reduction. Each reading has independent multiplicative jitter with log standard deviation 0.05, matched by call across conditions.
3. Run the published four local checks, then the same checks with the existing adaptive reference monitor. Each scan has at most 50 measurements including repeats and reference checks. The code asserts that the ten starting curves match and that the low curve is identical across the three causes and both policies. Only the final decision for reading 11 is scored here. Later visits may differ.
4. Use the first 100 eligible starts per strategy. The first ten curves must allow the loop to choose a new site at reading 11, and no initial site may be inside the proposed patch. All 100 spread starts from seed 31400 qualified. The random replication used 100 of 118 starts from seed 32400. This gave 129 distinct target pixels across 200 starts, with 1,600 runs including controls and both policies. The random replication was added after inspecting the spread results because spread often selects corners.

## What this result cannot establish

This is an exploratory stress test on a single recording with a large, deliberately identical signal drop at a fixed time. It is separate from the 400-scan benchmark and the AI test. The 167/200 one-off result concerns an early low reading with substantial budget left. In the broader [normal-shape benchmark](https://github.com/en-shuo-zhang/mic-hackathon-3/blob/4bc9504/docs/robustness.md), only 17% were caught. A global sample change can mimic tip failure. [Milder loss](https://github.com/en-shuo-zhang/mic-hackathon-3/blob/4bc9504/docs/step.md) can trigger a warning while leaving affected readings in the map. Planted patches test a known local change, not discovery of new physics.

## Smaller, noisier and weaker changes

We repeated the three-cause experiment on 100 fresh random starts (seeds 42000–42128, same three-pixel clearance filter). We reduced the radius to two pixels, raised log jitter from 0.05 to 0.12 and ran only the adaptive policy. We scored the same initial site after the scan. This tests the combined change, so we cannot attribute differences to noise alone.

| Simulated loss | Patches flagged | One-offs rejected | Weak tips warned | Weak tips stopped | First weak reading still labeled novel |
|---|---:|---:|---:|---:|---:|
| 90% | 78 | 77 | 100 | 100 | 0 |
| 65% | 44 | 39 | 100 | 100 | 1 |
| 30% | 13 | 5 | 92 | 0 | 13 |

Each column is out of 100. The same control is shared across losses and counted once. **10 of 100 healthy controls triggered warnings**, none stopped. A warning resets the batch boundary. A later stop can therefore leave an earlier weak reading in the fit. The 65% case illustrates that failure. [An optional stricter rollback](../docs/rollback.md) fixes that example at a cost to coverage. We also tested [shifts in voltage](../docs/voltage-shift.md). Moderate drops can escape the surprise threshold, and a 30% loss should normally warn without stopping. [All 1,000 scored runs](stress.csv) · [A test of correcting mild loss](../docs/gain-review.md)

## Did the agent and the rules see the same artifacts?

They chose different sites and stopped at different times in the [full comparison](https://github.com/en-shuo-zhang/mic-hackathon-3/blob/4bc9504/docs/agent.md). As a separate retrospective check, we compared only the first ten curves of each of the 24 saved scans (13–36). Their sites, measured curves and simulated faults were identical. We compared the two policies’ final decisions about those readings after allowing them to follow their own paths.

| Starting readings excluded from the final map | Agent | Rules |
|---|---:|---:|
| Four original artifact types | 12/12 | 11/12 |
| Five other types | 7/7 | 5/7 |
| No injected artifact | 0/221 | 0/221 |

The agent excluded 19/19 injected artifacts and the rules excluded 16/19. Only seven examples of the five other types appeared in this subset, across six scans. The two policies could collect different evidence after the first ten readings. This is a small check on the comparison, not a new independent trial or a test of identical follow-up measurements.

For a test with identical follow-up measurements, see [the first 24 blinded scans](review/README.md) and [the replication on 168 fresh scans across five recordings](validation/README.md).

## Reproduce

Open [the offline demo](../demo/index.html) in a browser. All styles, measurements and actions are inside the file. In *Investigate*, each extra test has fixed simulated noise, so taking tests in a different order cannot change the evidence. In the comparison view, early frames show visits on the original overview. Only the final frame of each run shows its fitted map. The overview is scaled between its 1st and 99th percentiles. Map predictions use the central 40 × 40 pixels on the same log scale. The *Claude replay* view reconstructs the curves from saved sites and replays actual commands. Only scan 29 has hand-written annotations. Try another case to move through a weak tip, a patch and a single bad reading. The guided example illustrates the method. The tables include every evaluation run.

From the repository root, use Python 3.12 and the numerical versions in [scripts/requirements-summary.txt](../scripts/requirements-summary.txt). No AI service is required. The commands overwrite generated outputs in this checkout. Other numerical environments may produce small differences.

```sh
python -m pip install -r scripts/requirements-summary.txt
python experiments/same_reading.py
python experiments/matched_agent.py
python experiments/stress.py
python experiments/figure.py
python scripts/reconstruct.py
python scripts/check_rollback.py
python scripts/voltage_shift.py
python scripts/build_demo.py
python scripts/decision_film.py
```

[All matched runs](same_reading.csv) · [Common starting readings](matched_agent.csv) · [Figure](same_reading.png) · [Experiment code](same_reading.py)

Additional analysis prepared with Codex during the hackathon. The existing checks, thresholds and saved agent decisions were unchanged.
