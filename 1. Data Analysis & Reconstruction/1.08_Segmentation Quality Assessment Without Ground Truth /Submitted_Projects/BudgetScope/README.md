# BudgetScope — accuracy per measurement, accuracy per human fix

**ML for Microscopy Hackathon 3** · Challenges 1.2 *Learning the Scan*, 1.8 *Segmentation QA without Ground Truth*, 3.19 *Know When to Stop*, 3.20 *Trust the Field*
Hiroto Yokoyama (Kansai University, Faculty of Business Data Science)

## The idea

Most microscopy ML is scored by accuracy at full measurement. Real instruments
and real experts do not have full measurement: scan time, dose, and expert
attention are budgets. BudgetScope evaluates and operates a microscope agent
under two explicit budgets:

1. **Measurement budget** — how many points the instrument may measure.
2. **Human-review budget** — how many tiles an expert may inspect and correct.

The agent proposes each batch of measurements and each human review with a
reason, waits for approval, and writes every proposal, approval, and budget
state to an append-only ledger (`agent.py`, `--require-approval` for human
approval; demo mode records auto-approvals so a session can be replayed and
audited from the ledger alone). This is the Orin pattern — *an agent that
does not act without approval, with evidence* — applied to a microscope,
combined with FixBudget: *fix the human-correction budget, then compare
accuracy*.

## What we measured

Sparse-scan simulation on four real images from scikit-image
(`data.cell()`, `data.immunohistochemistry()`, `data.retina()`,
`data.microaneurysms()`), block-averaged/resized to an 80×80
measurement grid. A Gaussian process (fixed RBF kernel) reconstructs the full
field from a measured subset. Five point-selection strategies are compared at
identical budgets (64–800 points, 3 seeds, common jittered-grid start,
batches of 32): random, grid/farthest-point, naive uncertainty (top-k GP
std), uncertainty + diversity discount (ours), and a naive oracle that picks
the largest true errors. Segmentation is Otsu thresholding of the
reconstruction vs. Otsu of the ground truth (F1 reported because the positive
class is 4.9% of the cell image).

Then, at a fixed scan budget of 256 points, the field is split into 100
tiles and a human corrects tiles to ground truth. Routing policies
(uncertainty, oracle, random over 20 seeds) are compared by accuracy and F1
per human review.

## Findings (measured, see `results.json`)

- **Naive uncertainty is a trap.** At 256 points on the cell image, top-k
  uncertainty sampling has *worse* reconstruction RMSE than random
  (0.122 vs 0.074, means over 3 seeds), because the batch clusters in one
  uncertain region and leaves the rest unmeasured. Even the naive oracle
  (largest true errors, batched) is worse than random. Batch selection
  without diversity collapses — this holds on both images.
- **Diversity discounting fixes it.** Uncertainty with a proximity penalty
  reaches the lowest RMSE on the cell image (0.036 at 256 points, vs grid
  0.039 and random 0.074) and matches grid on the harder IHC image
  (0.138 vs grid 0.139, random 0.294). Same model, same budget: the order
  and spacing of measurements change error by 2–5×.
- **Human reviews are worth routing.** On the cell image at 256 measured
  points, uncertainty-routed tile review raises segmentation F1 from 0.924
  to 0.995 with 5 reviews and 1.000 with 10. Random routing reaches only
  0.951 after 40 reviews. Expert attention, spent where the model is
  unsure, is 8x more efficient than unrouted attention here (5 reviews vs 40 to
  reach F1 ~0.95).
- **The pattern replicates on all four images.** At 256 points, naive
  uncertainty is worse than random on every image (cell 0.122 vs 0.074;
  IHC ~0.71 vs 0.294; retina 0.159 vs 0.150; microaneurysms 0.226 vs
  0.151), and diversity-discounted uncertainty is best or tied-best on
  every image (0.036 / 0.138 / 0.067 / 0.085). See `addendum_results.json`.
- **Noise separates the strategies further.** With Gaussian noise
  (sigma=0.05) added to measured values on the cell image at 256 points,
  diversity-discounted uncertainty keeps F1 0.938, while random collapses
  to 0.480 and naive uncertainty to 0.249. At sigma=0.02: 0.935 vs 0.774
  vs 0.446.
- **A stopping rule you can run.** Stop when the GP's own predicted RMSE
  (sqrt of mean posterior variance) crosses a target. On the cell image,
  target 0.04 stops at 160 points with actual RMSE 0.041–0.044 (3 seeds);
  target 0.03 stops at 192 points, actual 0.038–0.042. Predicted RMSE
  slightly underestimates actual RMSE, so the target should be set with
  that calibration offset — measured, not assumed. The budget curves
  (`figs/`) show where extra measurements stop buying accuracy.

## Honest limitations

- Simulation on four public images, block-averaged; no physical instrument,
  no challenge dataset, no dose or drift model. Base measurement is
  noiseless; noise robustness is measured separately (above).
- GP with a fixed kernel, chosen for calibrated uncertainty and
  interpretability; no learned inpainting model. The routing framework is
  model-agnostic: any reconstructor that reports uncertainty can replace
  the GP, and a learned model would raise all curves. The claim is about
  *selection and routing under a fixed budget*.
- Human correction is modeled as perfect tile correction, i.e. an
  upper-bound baseline. Real experts are noisy; the routing advantage
  should be re-measured with real reviewers (noisy-oracle model).
- 3 seeds for scan strategies; random routing uses 20 seeds.

## Run it

```bash
pip install numpy scipy scikit-learn scikit-image matplotlib
python experiment.py     # budget curves -> results.json, snapshots.npz (~7 min)
python addendum.py       # 2 more images, stopping rule, noise -> addendum_results.json (~20 min)
python make_figs.py      # figures -> figs/
python agent.py --measure-budget 256 --review-budget 10            # demo ledger
python agent.py --measure-budget 256 --review-budget 10 --require-approval
```

## Why this framing

The same budget protocol is what I use in acoustic sensing (rare-event
detection in poultry houses) and elder-care monitoring (measure only when
needed, route uncertainty to a human). Microscopy is the cleanest testbed
for it: the instrument, the model, and the expert each have a budget, and
the system should be scored on what it achieves *per unit of each*.
