# Did the reported precision classes match the reference?

**No closer overall agreement from the full correction.** On the 63 public practice instruments, the full method matched 2,193 of 3,276 reference labels. Displacement alone matched 2,194. The original solver matched 2,195. This is a secondary analysis of class frequencies, separate from the challenge’s numerical objective.

## Where the differences occurred

Exact matches by component, each out of 63. The reference calls gun height unresolved, gain well identified and rotation coarse.

| Method | Height | Gain | Rotation | Gun total /189 |
|---|---:|---:|---:|---:|
| Full correction | 1 | 62 | 0 | 63 |
| Displacement alone | 2 | 62 | 0 | 64 |
| No added gun-current term | 1 | 62 | 0 | 63 |
| Original solver | 63 | 2 | 0 | 65 |
| Physics, matched weighting | 63 | 41 | 0 | 104 |
| Constant offset, matched weighting | 4 | 61 | 0 | 65 |
| Physics | 63 | 57 | 0 | 120 |
| Constant offset | 2 | 63 | 0 | 65 |

The full method lost 62 height matches and gained 60 gain matches versus the original. It reported **all 63 rotations as well identified**. Matching the reference more often would not establish better parameter recovery. Equal counts can hide different classifications on individual instruments.

The other 49 properties accounted for 2,130 matches in 3,087 entries under every method. For the four upstream properties the reference called unresolved, all arms reported 251 well and one coarse in 252 entries. Those claims were common to the source model. They cannot be credited to the final gun correction.

## How to interpret the result

The [L3 challenge](https://github.com/christophys/MLM3_Challenges/blob/a0e4aeb06f9b2c3afc5e7696eb58410f3ee73bab/titan_column_L3/README.md) specifies SD divided by prior SD below .10 for well, .10 to below .50 for coarse and .50 or more for unresolved. Accuracy and interval quality determine the numerical result. The jury considers the map separately. The [published reference](https://github.com/ben-mengz/EDMORE/blob/main/challenges/column-reverse-engineering/reference/identifiability_L3.json) uses 87 settings and a [prior-regularized Fisher calculation](https://github.com/ben-mengz/EDMORE/blob/324595b30937f25ed0a83df09bc4f7fa627252bd/vendor/talos-twin/tem_twin3/column_oracle/identifiability.py) on nominal optics. The 102-image fit uses a different design and a normalized current channel missing from that reference.

A narrower reported class requires independent error checks. In a separate earlier 40-instrument simulation, three corrections fell back and two other gun-height errors exceeded 5 mm. Aggregate counts imply one of those two had a reported SD under 1 mm. Do not use a coarse label alone to clear a high-consequence height decision.

## Verify

Run `python3 -IBS check.py` from this folder. The standard-library checker requires only the five local CSV files. [Verification transcript](verification.txt).

- [Public ratios and class counts](released/margins.csv) · [Reference cross-tabs](released/ref_matrix.csv) · [Totals](released/summary.csv) · [Gun components](released/components.csv)
- [Change bounds](released/delta.csv) compare full minus each alternate. If a and b are matched counts, their shared count can range from max(0,a+b−63) to min(a,b). The bounds describe possible pairings. They do not recover which instruments changed.

This is post hoc. The class calculation was fixed before its access to the released counts. The 63 instruments are the units, not 3,276 independent trials. An interrupted supervisor seal was reconstructed from complete lane receipts. An import failure preceded a separate environment-only grading continuation. No observations were replaced. This summary checks classifications only, without identifying individual subjects, recalculating estimates or forecasting a jury decision.

The public reference JSON had SHA-256 `568ff35e71635183200f45d44fb97a6ee4007f1ed17baa9105c2b0e0271ccb8c`. The aggregate source properties.csv had SHA-256 `b64a74752b91ede93074ded616f1fb77d3c13b4992b316c3e58de165e54d725b`.
