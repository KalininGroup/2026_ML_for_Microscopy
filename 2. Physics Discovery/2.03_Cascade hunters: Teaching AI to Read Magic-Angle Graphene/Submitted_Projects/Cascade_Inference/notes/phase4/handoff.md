# Phase 4 final handoff

Phase 4 is complete. The report and corrected figures were finalized at
`1ec176f`, and verification was recorded at `dcb9afe`. The requested
handoff update is for the existing private GitHub repository.
[Assignment](GOAL.md) · [Plan](plan.md) · [Numerical lock](methods.md) · [Run ledger](log.md)

## Completed deliverables

- [Report](report.md) and [numerical supplement](../../results/curated/phase4/tables.md)
- [Three figures and captions](../../figures/curated/phase4/README.md)
- [Experimental paragraph for the submission](submission-paragraph.md)
- [One-slide summary and speaker note](presentation.md)
- [Public reproducibility checklist](public-reproduction.md)
- [Review and rendering code](../../approaches/phase4/review.py) and
  [aggregate provenance](../../results/curated/phase4/provenance.json)

## Experimental estimates

The table gives the primary calibration-profiled IPT grid estimates.
The measured angle and device association were disclosed after the fit
seal. Pearson correlation measures the spectral agreement.

| STM scan | Grid angle | ε | w₀/w₁ | Measured angle | Best ρ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wong Fig. 1c, low resolution | 1.04° | 10 | 0.7 | 1.06° | 0.144 |
| Wong Fig. 1c, high resolution | 1.02° | 8 | 0.7 | 1.06° | 0.219 |
| Oh Fig. 1c, AA site | 1.06° | 10 | 0.8 | 1.13° | 0.065 |
| Choi Fig. 4a, AB site, scaled gate | 1.04° | 10 | 0.7 | 1.06° | 0.155 |

All four correlations fall below the lowest of 60 synthetic training
controls (0.793). Three triples lie within 0.01 correlation of both Wong
scan optima. These are the two scans of the same device. The supplied Oh
panel is from a different device, and its reported angle exceeds the
grid maximum of 1.10°. In the main CT-QMC reference, the dominant peak lies
within 4 meV of the Fermi level at 70% of sampled fillings on both sides,
versus 50% for the nearest IPT total spectrum. Widening the energy window
shifts the preferred ε from 6 to 10. The fitted triples describe grid
matches with limited ability to identify material parameters.
[Real-map results](report.md#real-map-estimates-and-calibration) · [Device comparison](report.md#which-device-was-repeated) · [Solver comparison](report.md#ipt-versus-ct-qmc)

All four experimental fits and their alternatives were sealed at
`d69907e675889bb73c5af3acfb0dd845ab304bc8` before disclosure. Angles and
device associations are now known. The launch prompt identified the
proposed Wong–Oh comparison. Nominal Wong instrument priors and
unlabeled support ranges were visible before sealing. Keep that
qualification and the record of the failed theory checks with the
results. [Freeze](freeze.json) · [Custody and disclosure order](log.md#controls-prediction-and-disclosure-order)

## Verification status

- **Software checks passed.** The locked offline environment check, 21
  Phase 4 tests and three submission tests passed. The submission tests
  used synthetic fixtures.
- **Exports matched byte for byte.** The review at `1ec176f` verified the
  experimental seal, source join and predecessor digests, then matched
  the three figures, supplement and aggregate provenance.
- **Frozen submission preserved.** The installed A4 artifact and the
  official prediction CSV matched their recorded SHA-256 digests.
  The frozen code, configurations and environment pins match the
  Phase 4 base.

[Verification record](log.md#final-verification) · [Frozen submission provenance](../phase3/handoff.md#local-submission)

## Submission CSV and private files

All paths below are relative to the original lead checkout. The CSV and
private records are ignored by Git. A clone of the private remote
contains the documentation and tracked aggregates.

| Item | Local path or value |
| --- | --- |
| Official Task 2 CSV | `submission/cascade_hunters.csv` |
| CSV schema and size | `id,theta,eps,w0w1`, 240 predictions plus header |
| CSV SHA-256 | `caf28173d211d7650ffeab4aa717357bae563296f4993daf15fe77d6e6b83513` |
| Attempt plan and receipt | `submission/.blind-attempt/plan.json` and `submission/.blind-attempt/record.json` |
| Frozen model artifact | `artifacts/a4/direct_s31.npz` |
| Experimental estimates | This handoff and the [report](report.md). Detailed alternatives are in the ignored review directory below. |

The CSV is the existing output from the single authorized A4 submission
run (seed 31). Its official score is unavailable. The Phase 4 STM
estimates are separate research results. [Phase 3 handoff](../phase3/handoff.md)

## Verify from the original checkout

The corrected render and private parameter alternatives are in
`runs/p4-f4373d2bbecd4974b95ac592e0e71ea8/`. The original post-disclosure
comparison is in
`runs/p4-f6253f37d01547f38d830b20f5facdd4/comparison.json`.
The `review` command needs the original ignored runs, pinned theory and
STM inputs, and the frozen A4 artifact. The input manifest and aggregate
provenance cover the study through the paired theory sensitivity check.
The review appends a new private run and reads the original sealed
evidence. It does not execute the experimental fit, train any model or
access the official blind cohort. [Review input digests](../../configs/phase4/review.json) · [Aggregate provenance](../../results/curated/phase4/provenance.json)

```bash
pwd
git branch --show-current
git status -sb
source env.sh
umask 077
export TMPDIR="$PWD/scratch" UV_OFFLINE=1 HF_HUB_OFFLINE=1
ulimit -v 6291456
taskset -pc 0,12 "$$"
.venv/bin/python -m unittest discover -s approaches/phase4 -t . -v
timeout 120 .venv/bin/python -m approaches.phase4.review --check
```

The CPU mask is specific to the lead machine. For the same check on
another authorized machine with the original records, use up to two
available logical CPUs.

## Remaining public-release requirements

1. Confirm contributor consent, choose a project source license and add
   notices and attribution. Verify rights for the sources of figures and
   derived outputs. Obtain permission for any redistribution of
   restricted experimental or QMC data.
2. Audit all reachable history and release assets for personal details,
   credentials, private paths and restricted files. Historical A2 and
   A4 commits contain absolute worktree paths. A sanitized export needs
   its own reviewed mapping to the private freeze and verification.
3. Rebuild A4 on the actual release candidate from the pinned theory and
   locked environment, then require an exact artifact digest match and
   passing synthetic fixture tests. Phase 3 already verified a
   byte-identical rebuild on the original numerical stack.
4. Provide a Phase 4 figure reproduction path using permitted derived
   inputs. Exact regeneration currently depends on the ignored records
   from the original checkout.
5. Obtain separate approval for the exact public release and any
   submission of the CSV or experimental paragraph.

[Public reproducibility checklist](public-reproduction.md)
