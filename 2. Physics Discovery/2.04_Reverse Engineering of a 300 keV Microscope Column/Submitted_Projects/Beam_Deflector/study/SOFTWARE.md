# Software identity, tests and limitations

The [Level 3 launcher](solve.py) at `study/solve.py` implements the [organizer interface](https://github.com/christophys/MLM3_Challenges/blob/a0e4aeb06f9b2c3afc5e7696eb58410f3ee73bab/titan_column_L3/README.md#submission-and-scoring). It runs against a simulator. The offline analysis and examples require no instrument. See the [launch and failure instructions](README.md#level-3-simulator).

## Which software was checked?

| Item | SHA-256 |
|---|---|
| Previously metered 61-member package, preserved separately | `1a923bb834b8256a19234b69902883c938c396981525efbbb151e34dea45b9dd` |
| `study/solve.py`, byte-identical to the metered candidate | `7e000664a890d9d5fa1829561b7b85ac51baff749b1cac4bb0e746d2de6cdb69` |

The [solver inventory](solver-inventory.json) identifies every retained source and records all eight omissions. The working tree keeps 53 unchanged members, including the solver, numerical code, coefficients, training-derived arrays, legal notices and upstream digests. It excludes the older competing launcher, its unit harness, old instructions and manifests, the superseded provenance file, and an unused practice table. Original archives are preserved separately. No official numerical rule, fallback branch, model weight, charge, team argument or class threshold was changed. The outer working tree differs from the original archive and has its own [code and fixture checksums](software.sha256). The [study manifest](PACKAGE.sha256) also covers guides and notebook outputs.

The original source's help text and references to an unmetered experiment predate the later verification. The engineering check ran this exact launcher against the pinned local server on **one repeated public Level 3 training fixture**. The four engineering paths cost 408 camera images or 204 full units together. They took about 591 seconds elapsed on that host. That result validates specific software behavior. It cannot estimate how often a failure will happen or what the score will be on a new instrument.

| Scenario | Exit | Fitted result | Accounting |
|---|---:|---|---|
| Normal completion | 0 | Updated solution matched the prior software reference | 102 images, 51 units |
| Optional adapter exception | 0 | Earlier complete solution retained | 102 images, 51 units |
| Final meter unavailable to client | 1 | Earlier file retained, unvalidated | Client unable to confirm final cost |
| Final image count disagrees | 1 | Earlier file retained, unvalidated | Client reports inconsistent receipt |

The independent harness obtained 102 images and 51 units from its own server record on each failure scenario. The unavailable or inconsistent reply was injected on the client side. No real service outage was inferred. The historical engineering completion-record digest is `16869e6ffcca8dd7ba59bdaea328ca9117a38cc2bc1e04f3d2a60a9d1506fa9c`. The record identifies the engineering test only. The [63-instrument practice comparison](science/CONFIRMATION.md) was separate. Neither involved hidden instruments.

## Local regression checks

- [verify.py](verify.py) checks source identities, the L3 argument names and published costs, exact boundaries in the idealized model and saved-position arithmetic. The [accounting tests](tests/test_receipt.py) use only constructed structures, including a missing final charge and a failed run. [receipt.py](receipt.py) is a read-only consistency checker for existing records. It is never called from the solver.
- [demo.py](demo.py) uses a [deterministic fixture](offline/fixture.py) from the public design and an illustrative hysteresis of .0025. The inverse and fixture share optical equations. The example deliberately includes a lower score after the correction and shows why marginal precision needs verification. [Input guard](offline/records.py) · [Centroid tests](test_support.py) · [Malformed records](tests/test_inputs.py) · [Detached numerical check](tests/detached.txt).
- The offline route fits all 52 values and checks the baseline and updated deflector arms for compatible inputs. It reuses the archived [joint fit](legacy/level324/study_blank.py), [marginal calibration](legacy/design_policy.py), [source correction](legacy/correction.py) and [optional update](guarded.py). Unsupported records are refused rather than replaced with an estimated result. The input route checks structure and numerical status. It cannot verify an operator's session declarations or measurement provenance.
- The [adapter inventory](adapter-origin.json) links the previous deterministic software-only checks to their working copies. Changes include moving the verified solver to the package root, updating source checks, separating the accounting check, adding the executed notebook and its aggregate arithmetic, and clarifying the guard. The separate simplified [finite-precision calculation](offline/linear.py) and [position comparison](offline/positions.py) are not acquisition policies.

The [notebook receipt](tests/notebook.json) records a detached execution in a new home directory on the same Mac, using 42 matching pins. Some Python packages were imported from the existing local wheel cache. The [saved-output test](tests/test_saved.py) verifies the original notebook input and output hashes and both embedded figures. It expects the original unedited notebook. Make an editable copy beside it for interactive work. The headless runner does not edit the saved version. The [published aggregate check](evidence/recovery/verify.py) recomputes arithmetic and checks digests without loading study subjects.

## Sources and notices

The public simulator interface is adapted from [MLM3 Challenges](https://github.com/christophys/MLM3_Challenges/tree/a0e4aeb06f9b2c3afc5e7696eb58410f3ee73bab/titan_column_L3). The external service version used here is [EDMORE](https://github.com/ben-mengz/EDMORE/tree/324595b30937f25ed0a83df09bc4f7fa627252bd). The [upstream checker](upstream_check.py) verifies selected [MLM3 files](legacy/MLM3-20261215.sha256) and [EDMORE files](legacy/EDMORE-pr11.sha256), not entire remote histories. It makes no connections. [MLM3 license](legacy/MLM3-LICENSE.txt) · [MLM3 notice](legacy/MLM3-NOTICE.txt) · [EDMORE license](legacy/EDMORE-LICENSE.txt) · [EDMORE notice](legacy/EDMORE-NOTICE.txt).

The retained local calibration used pre-existing public training-only records. The source correction used six public practice examples, and the gun-deflector fit used 32. The [frozen model](model.json) contains coefficients for several controls. The default uses the local displacement and spot-size correction plus the calibrated uncertainty model. The solver carries its original attribution and default team label for byte identity. The team argument must be supplied explicitly. See the [author’s acknowledgment](../CONTRIBUTIONS.md) and [software notices](ATTRIBUTION.md).

The optical code under `offline/emtwin/` is the following unmodified subset of EDMORE revision `324595b30937f25ed0a83df09bc4f7fa627252bd`. Its own [authorship and license history](offline/emtwin/NOTICE), [EDMORE notice](offline/NOTICE) and [Apache license](offline/LICENSE) accompany it.

| Local module | Pinned upstream source |
|---|---|
| [Package initialization](offline/emtwin/__init__.py) | [__init__.py](https://github.com/ben-mengz/EDMORE/blob/324595b30937f25ed0a83df09bc4f7fa627252bd/vendor/emtwin/emtwin/__init__.py) |
| [Ray integrator](offline/emtwin/RaySim.py) | [RaySim.py](https://github.com/ben-mengz/EDMORE/blob/324595b30937f25ed0a83df09bc4f7fa627252bd/vendor/emtwin/emtwin/RaySim.py) |
| [Numerical types](offline/emtwin/MicroscopeBuilder.py) | [MicroscopeBuilder.py](https://github.com/ben-mengz/EDMORE/blob/324595b30937f25ed0a83df09bc4f7fa627252bd/vendor/emtwin/emtwin/MicroscopeBuilder.py) |
| [Aberration support](offline/emtwin/aberrations.py) | [aberrations.py](https://github.com/ben-mengz/EDMORE/blob/324595b30937f25ed0a83df09bc4f7fa627252bd/vendor/emtwin/emtwin/aberrations.py) |

[offline/score.py](offline/score.py) contains the two exact functions `prior_sigma` and `score` from [EDMORE score.py lines 37–64](https://github.com/ben-mengz/EDMORE/blob/324595b30937f25ed0a83df09bc4f7fa627252bd/vendor/talos-twin/tem_twin3/column_oracle/score.py#L37-L64). The original file SHA-256 is `bb10f4733b4e5b73ff26d10eb745176e83bf9f25aac9671ce283bbf189c07aaa`. The unchanged two-function excerpt, including line endings, hashes to `561a8cda544647c5e29df4595dab9053fa711a95da969fd8628f2966268a56c3`. The offline module omits the oracle import and command-line interface. It defines the [published prior scales](https://github.com/christophys/MLM3_Challenges/blob/a0e4aeb06f9b2c3afc5e7696eb58410f3ee73bab/titan_column_L3/README.md#submission-and-scoring) directly.
