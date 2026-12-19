# Mean brightness ratio (`mean_ratio`): everything we know (17 Dec)

**What it is:** after undoing the logged stage moves and cropping to the shared area, mean of last frame ÷ mean of first frame − 1. LR input = clip(±5%) × 50.
**Where it came from:** Dec 16 λ-tree features (`lambda_tree/lambda_features.py`). The code comment says "mass loss", but the tree used it as a detector-defect check ("brightness rose > 0.3% → instrument"). It became one of the LR's 6 image features from the first LR. It is **not** one of today's 4 beam features (that one is `mean_rate_med`, the median frame-to-frame change).
**On the dev cases:** most cases sit within ±0.3% in every class. Clear rises: MOF beam (up to +0.76%) and graphene instrument 073 (+0.76%). Some samples fall (Si 004 −0.33%, Au −0.25%). It's a weak, two-sided signal (both defects and beam damage raise brightness). LR weight: +0.30 toward beam.

## With vs without, both model versions
Train 300 sim (NF1+NF2). L2 chosen by 5-fold sim CV averaged over 3 different random splits (*). Dev = organizers' 30; NF3 = 300 unseen sim cases.
| Model | Mean ratio | L2 | Sim CV F1 | Dev | Official (dev) | NF3 | Official (NF3) |
|---|---|---|---|---|---|---|---|
| Current (no Thon ratio) | with | 3* | 0.859 | **28/30** | **92.4** | 263 | 86.3 |
| Current (no Thon ratio) | without | 3* | 0.870 | 27/30 | 90.8 | 265 | 87.5 |
| + Thon ratio (specz) | with | 3 | 0.884 | **28/30** | **92.4** | **272** | 89.0 |
| + Thon ratio (specz) | with | 10* | 0.888 | 27/30 | 86.0 | **272** | **89.4** |
| **+ Thon ratio (specz)** | **without** | **3*** | **0.893** | **28/30** | **92.4** | 271 | 88.8 |

## Findings
1. Mean ratio is weak: removing it changes 0-1 dev cases and ±1-2 NF3 cases.
2. In the current model, its only real job on dev is keeping Si 004 (a sample with lattice "hot pixels") as sample.
3. With the Thon ratio added, Si 004 stays right without mean ratio. That version has the **best sim CV (0.893)**, keeps **28/30 / 92.4** on dev, adds **+8 on NF3** (271 vs 263), and its own L2 pick (3) is the same as the current model's. It also gives 28/30 at every L2 from 0.01 to 3.
4. Remaining dev misses in every version: SrTiO3 021, protein 055.

Files: `grid.py`, `grid_results.txt`, `no_mean_ratio.py`, `results.txt` (this folder).
