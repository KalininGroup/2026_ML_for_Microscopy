# A single joint probe after coordinate search

On the same recorded 4³ windows, the ranked probe raised the mean exact-stop rate from 89.08% to 93.86% at a cap of 25. The 4.78-point difference fell short of five. We left the conditional interaction arm closed. The comparison is exploratory because we examined these images and failure patterns before selecting the question.

## What the controller knows

The local grid runs from 0 to 3 along focus, X and Y. Both limits are visible. For each of 64 local starts the reference occupies all 64 possible settings equally often. The observer cannot identify the reference from the relative bounds alone. Recorded boundaries are sampling choices. They give no estimate of a microscope's actual motion limits.

Classical search uses its existing training-selected four-scale score and steps 2 then 1. Its final unit sweep measures the available individual directions. If at least two requests remain, rank unseen joint changes by the mean loss along their already measured component steps. Try the smallest loss first. A worse or equal score requires a paid return. A better score restarts unit search once. The extra probe can therefore cost more than one acquisition.

The evaluator tries each possible first choice on a separate copy of the state to obtain the exact mean for the two random policies. A deployed policy receives no scores from alternative trajectories. There are 8,407,806 such branches at 25. Each branch obeys its own cap. The arm averages use equal date weights, then equal volumes within date and equal placements within volume. The seven dates are descriptive clusters.

| Arm | Exact at 25 | Requests | Grid travel | Exact at 15 | Requests |
|---|---:|---:|---:|---:|---:|
| Unchanged classical | 89.08% | 13.55 | 27.76 | 86.41% | 13.04 |
| Ranked diagonal | 93.86% | 15.74 | 32.40 | 88.67% | 14.11 |
| Uniform unseen diagonal | 91.02% | 15.67 | 32.62 | 87.15% | 14.09 |
| Uniform unseen in-box setting | 90.06% | 15.62 | 36.11 | 86.73% | 14.09 |

## Decision

[Locked plan](Protocol.md) · [Decision and intervals](results/decision.json) · [Volume records](results/volumes.json)

- The paired improvement over classical was +4.782 percentage points. The descriptive 95% interval was +0.95 to +8.62. All seven date differences were positive. Omitting one date at a time gave +3.64 to +5.48.
- The gain over a random legal diagonal was +2.84 points. Its descriptive interval was −0.37 to +6.04. A common cap does not imply identical costs.
- The ranked first probe improved the score 2.83 points more often than a random diagonal among eligible stops. On 16,952 placements with at least one improving diagonal the advantage was 27.77 points. Only the evaluator could identify that subgroup.
- Four of the five gates passed. The primary five-point requirement failed. No interaction arm was evaluated. The 15-request sensitivity retains the schedule chosen at 25.
- Pooled counts rose from 145,516 to 152,616 of 163,840. None of the previously correct stops was lost. Already correct placements cost about 1.99 extra requests on average. These deterministic grids have a unique four-scale peak at the reference. Noise or drift may remove that property.

## Auditing the receipts

Use Python 3.12 and NumPy from the viewer requirements. Run from the repository root.

```sh
python -I -B diagonal/provenance.py
python -I -B diagonal/verify.py
python -I -B diagonal/reference.py
python -I -B diagonal/verify.py --rerun
```

The first invocation of the original verifier CLI failed after the experiment finished. Its default path referenced an undefined variable. We called its verification function directly on the original receipts. The [original source](initial_verifier.py.txt) and [input lock](results/lock.json) are preserved. Only the verifier's default argument changed to use the repeat directory. Both runs share all controller logic, decisions, inputs and gates. The provenance check compares every original and repeated volume file and both JSON tables byte for byte. The independent tuple implementation checks a fixed sample of 5,120 placements and 203,947 possible first choices across the two caps. The last command regenerates all branches in a temporary directory.

For a separate persistent reproduction, use a new destination.

```sh
python -I -B diagonal/run.py seal my_diagonal
python -I -B diagonal/run.py run my_diagonal
python -I -B diagonal/verify.py my_diagonal --write
```

Each NPZ contains records indexed by target, start, arm, metric. Arm and metric order are in the [lock](repeat/lock.json). Divide sums by the branch count. A copy of the unchanged stop with denominator one is stored when no probe is allowed. Paths hold the deterministic classical and ranked requests with −1 padding. The pick array holds the local probe index or −1. Index = 16 × Z + 4 × X + Y. The 25-request baseline must match every archived path before the new arms run.
