# How much of the map can be reported?

**The common display policy must withhold.** The latest trial gave each of six map estimators four rankings, for 24 candidate procedures. Every procedure failed the first calibration step. Every one withheld all 1,920 assessment attempts despite paying for 61,440 simulated frames. Useful area was zero. Conditional risk was undefined. [Certified decisions](data/display/summary.csv) · [Failed gates](data/display/verdict.json)

![Forced four and thirteen tile displays, with a separate useful-area comparison](figures/reporting.png)

## The operator's loss

Divide the 112 × 112 interior into 49 tiles of 16 × 16 pixels. One pixel beyond the [80 mrad phase or 16 mrad/pixel derivative allowance](RECONSTRUCTION.md) spoils **every** shown tile on that display. An issue of k tiles has useful area k/49 only if all shown values are valid. A withdrawal earns zero. For n attempts, m issued fields and f spoiled displays at common size k, useful area is k(m−f)/(49n). For m positive the fraction of offered area spoiled equals f/m. Varying sizes would require a separate area-weighted check.

The intended policy needed at most 5% conditional risk in every population, at least 15% issuance per population and at least 20% useful area across attempts, before comparing with rivals. The ranking model predicts local error to sort the tiles. Its predicted 95th percentile is not a simultaneous 95% coverage statement.

## A small display versus a useful one

The latest primary used the learned adaptive map and an upper-tail error ranking. Fit the study's rankers on 640 new fields, then lock sizes on 2,560 different calibration fields before assessing 1,920 new fields. All four populations share the same information cutoff of 48 and one size. Beginning at four tiles, require each population to clear the lower binomial tail at 5% risk with significance .05/24. Stop permanently at the first failure. With 640 eligible calibration parents, at most 16 spoiled displays pass. The [primary lost 22 on abrupt changes](data/display/SCREEN.md). Its single-test tail of .03698 was too large for this requirement. A failed approval alone does not establish a population risk above 5%.

The [fixed-size diagnostics](data/display/sensitivity.csv) used the same held measurements. Unlike actual deployment, they forced a report on every eligible field. All 480 fields per population were eligible at 48.

| Forced size | Starter losses | Propagated stationary | Abrupt | Narrow abrupt | Pooled useful area |
|---|---:|---:|---:|---:|---:|
| 4 of 49 | 0 | 0 | 12 | 6 | 8.09% |
| 13 of 49 | 1 | 0 | 52 | 28 | 25.41% |

Four tiles give a single-method worst-population upper failure bound of 4.02%. Perfect four-tile reporting could cover only 8.16% of the attempted area. Thirteen tiles lost 81/1,920 overall or 4.22%, hiding the 52/480 abrupt losses or 10.83%. No larger nested display from any of these rankings could remove its earlier failures. At most nine tiles cannot reach the area floor even with perfect accuracy. Sizes 10–12 remain unresolved by the published endpoints. The original policy authorizes none.

**Stationary use is a narrower research question.** In a [separate retrospective calculation](UNCERTAINTY.md), the two stationary simulated populations each supported an upper conditional failure bound of 2.61% and a lower useful area bound of 25.83% at 13 forced tiles for this primary. Weighted reconstruction with a trained mean-risk ranking had zero failures on both. No adaptive advantage is established there. A quiet trace cannot certify stationarity. An independent study would need to establish the narrower use case in advance.

## A different study with a different physical map

On an earlier 2,400-field wave assessment the information floor was 96. A physical point estimate followed by a learned upper-tail ranking spoiled 23 of 2,059 issued displays against 39 for physical hazard ordering. Both showed only four tiles and withheld 341 fields. The gain was **0.0544 percentage points** of attempted area [0.0102, 0.1020], far below the required five. Neither achieved 20% useful area. The calibrated sizes and thresholds do not transfer to the latest estimator. These assessment fields also supplied the initial reconstruction comparison. Do not count them twice. [Earlier table](data/tiles/summary.csv) · [Earlier decision](data/tiles/verdict.json)
