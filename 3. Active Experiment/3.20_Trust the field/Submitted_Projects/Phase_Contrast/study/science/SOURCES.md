# Where the numbers came from

These tables hold aggregate results from the project studies. They contain no raw experimental stacks. No aggregate is an official organizer score. The software runs offline and has no microscope interface. The table [manifest](data/manifest.csv) records each file's byte digest and the digest of the archive or study ledger from which it was selected. The local [verifier](verify.py) pins this manifest and seven separate scalar files.

## Keep the population and denominator attached to the claim

| Evidence | Unit and exposure | What is independent |
|---|---|---|
| [Initial map comparison](data/phase/summary.csv) and [physical-map ranking](data/tiles/summary.csv) | 6,720 sequences including training and calibration, 215,040 simulated frames | Same 2,400 assessment parents for both questions. The ranking study uses the routed physical estimate. |
| [Switch comparison](data/repeat/summary.csv) | 640 static calibrations, 2,400 main and 800 stress attempts, 122,880 new frames | Fresh parents, earlier 1,920-sequence fit. The separate pulse stress is excluded from the main comparison. |
| [Later whole maps](data/display/maps.csv) and [selective reporting](data/display/summary.csv) | 640 new fitting histories, 2,560 calibration and 1,920 assessment, 163,840 new frames | Same assessment data for map estimates and reporting. Learned base estimates and switch also reuse 81,920 historical setup frames once. |
| [Scheduled forecast fitting and selection](FORECASTS.md) | 10,800 training histories, 28,800 for refusal cutoffs, 32,000 for audit, 24,000 for an earlier confirmation | Shared training observations for the two predictors. Only histories still below threshold entered each fit. All these stages precede the eight-condition comparison. |
| [Rate-matched scalar comparison](data/matched/summary.csv) | 9,600 calibrations, 19,200 main and 2,400 stress attempts | Equal main mixture of eight conditions, each controller only sees its prefix. The row named official varies counts and visibility. |
| [Recovery protection](data/protection/summary.csv) | 43,200 attempts across nine conditions | The controlled recovery histories share prefix information with steady histories. [Overlap counts](data/protection/twins.csv) |
| [Intermediate refusal](data/boost/summary.csv) and [combined refusal](data/union/summary.csv) | Two separate 36,000-attempt main panels, plus late-recovery stresses | Each main panel has 32,000 parent clusters because a pair of populations shares prefixes. |
| [Exact default and six demos](../evidence/recovery/README.md) | 4,200 different histories, 134,400 frames in the complete history bank | Full default and each setting have 600 independent parents. The demo mixture excludes the default. |
| [Magnetite](reference/README.md) and [vacuum-pair summaries](data/reference/summary.csv) | One recorded 30+30 stack session and a different collection of 38 pairs | Alternative processing choices on the same recorded data. Zero additional exposures. |

For scalar replay, full-history generation costs and each policy's observed-prefix charges are separate. A stopped policy cannot use later frames. For spatial recovery, each simulated estimate pays all 32 frames. The inputs to the successful changing-field comparisons contain training-represented kinds of motion. Repeating an assessment on another batch does not independently replicate model training.

## Integrity and reproducibility

- [Eight-condition results](eight-conditions.csv) retain the header and every `scope=eight` row of the [matched summary](data/matched/summary.csv). The [acquisition checker](../../check_acquisition.py) validates the extract and reconstructs pooled means and rates from the condition rows. [Calibration ranks and audit counts](FORECASTS.md) come from the earlier scheduled-controller design. Both additions are aggregate evidence outside the original 46-file numerical manifest.

- Power loss interrupted training preprocessing in the initial map experiment after all 1,920 training histories and 400 observations had been retained. A reviewed continuation verified 241 files and kept the existing work before any fit or evaluation. Those first 400 observation times were not recovered. The study covers one shared 6,720-history budget.
- The later [scalar evidence](../evidence/recovery/README.md) was recovered separately. All forecasts and timings were sealed first. The grading prefix was hashed as a set after interruption. The continuation retained 108 completed batches and processed 312 missing ones. Its [terminal receipt](../evidence/recovery/terminal.txt) and [integrity check](../evidence/recovery/check.py) preserve the distinction between evidence and cost. Never represent a partial trajectory as a new experiment.
- Aggregate checks reproduce identities, point estimates and figure inputs. A full rerun of training, calibration, original histories and resampling is outside this extract. The software examples in the parent package test execution and do not add scientific observations. Bootstrap seeds in decision summaries document the original analysis. No protected test access is required.

## Attribution

The [challenge and source review](../CHALLENGE.md) identifies the public benchmark version. The starter by Bashir Kazimi and collaborators is available in the [Trustworthy Holography repository](https://github.com/DL4EM/michack3-trustworthy-holography). Retain its [MIT notice](../STARTER-LICENSE.txt). The studies use Fourier reconstruction, paired replay and generator conventions from that work, with separate physical motion simulations, learned corrections and forecast tests.

The experimental summaries derive from Alexander Clausen and Malika Khelfallah's [Off-axis electron holography stacks and reconstruction results](https://doi.org/10.5281/zenodo.21108532) and Luo Ye's [Holograms](https://doi.org/10.5281/zenodo.22226804). See the associated [HoloDenoiser article](https://doi.org/10.1002/advs.77380). The datasets carry [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Processing details](REFERENCE.md) describe filtering, registration, phase reconstruction, coordinate changes and summary extraction. Preserve those credits on adapted graphics.

See the [research contributions](../../CONTRIBUTIONS.md) and [software, data and figure credits](../ATTRIBUTION.md).
