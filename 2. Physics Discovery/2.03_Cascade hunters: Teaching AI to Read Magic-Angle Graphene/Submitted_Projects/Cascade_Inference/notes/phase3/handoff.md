# Phase 3 · Blind inference and reproduction record

The lead completed one official blind pass on 17 December 2026 using the
[Phase 2 selection](../phase2/report.md). The [audit](../phase2/audit.md) and
[formal freeze](../../evaluation/freezes/phase2.json) remain the basis for the
decision. A4's 234 exact recoveries out of 240 broke the weighted tie with A1 on
the independent synthetic cohort. The official blind results consist of
predictions. The blind score is unavailable.

## Local submission

| Field | Value |
| --- | --- |
| Run | `20261217T195657Z-1597c6956e4341fcaa1d46f7d16fda96` |
| Execution revision | `754699e086df35d243d9274e6382092958c629b5` |
| Phase 2 report revision | `525c78b96fbf93b096124939f734b07522349083` |
| Formal freeze revision | `5c2cd1cced3e16f2385714a33890a387f4a08189` |
| Predictor | `a4/direct`, seed 31, `artifacts/a4/direct_s31.npz` |
| SHA-256 of config | `629ea1847892af9cb0933c8aac4bbaa99f067c96ff28c2766cbc5cc4070d037e` |
| SHA-256 of artifact | `b1ba3d7943a9ee598b4965f4cbbfa0f4b3d04f107b6e195f942074ceabee8f9f` |
| Dataset revision | `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc` |
| Full snapshot SHA-256 | `40905a503652ef00f309d7902e80c751d1fc2c2d65c47f4f4c894d754314e505` |
| Starter revision | `8939a6f1ddae4e637b2b1c8d1a9452294f72674d` |
| Lock SHA-256 | `49076b577022edcd26ab0c19927475c5fa533cfce9039e9b3201ef892fd1b7c9` |
| Output | `submission/cascade_hunters.csv` |
| CSV SHA-256 | `caf28173d211d7650ffeab4aa717357bae563296f4993daf15fe77d6e6b83513` |
| Worker calls and cases | One invocation, 240 cases, zero exclusions |
| Runtime | 5.16 s command wall time, 1.76 s for the isolated prediction call, 262,156 KiB peak RSS |

The coordinator verified the snapshot as opaque bytes and used the directory
names to identify the cohort. It loaded only the four physical arrays from each
blind map, passed them in shuffled order to the canonical isolated worker, and
joined predictions to IDs after the worker exited. The CSV has four columns
`id,theta,eps,w0w1` and all 240 official IDs exactly once. The strict round-trip
check verified each finite value against the worker's output. A separate
read-only check confirmed the digest, header, row count, official ID coverage,
numeric validity and compatibility with the starter's CSV reader. The CSV and
attempt record have mode 0600 and sit in directories with mode 0700. The
checkout's attempt marker prevents another pass in this checkout. The dataset,
CSV and private run records stay outside Git.

## Reproduction checks

The frozen evaluation, all method code, method configurations, simulator and
environment pins have no diff from the freeze. Offline lock, environment,
package compatibility and starter source checks passed on CPython 3.12.3,
uv 0.9.3, NumPy 2.5.5 and SciPy 1.18.1.

The isolated artifact check `20261217T195246Z-75651d8b54074ea09cf770257b44b930`
used the committed trainer and the fixed training indices [0, 4128) and
calibration indices [24000, 24240). It ran for 145.44 s with a maximum RSS of
530,220 KiB. The resulting 1,637,694-byte NPZ matched the freeze and installed
artifact byte for byte. The original model remained in place. A clean local
clone installed the 111 locked packages offline from the existing cache. With
the verified theory and independent rebuild product provisioned, that clone
passed the provenance gate and all eight shared tests using synthetic fixtures.
Obtaining the pinned dataset and packages on a new machine requires access to
their upstream sources or a verified mirror.

All 53 tests in the lead checkout passed, covering the shared harness,
submission format and guards, all four approaches and the Phase 2 statistics.
The submission test ran the isolated A4 worker in both orders on a 240-row
synthetic fixture cohort and compared the sorted CSV bytes. These runs took
78.65 s in total. They used no official blind data. The real-panel smoke test
was outside this phase.

The following commands record the execution on the provisioned lead machine.
The 0,12 CPU mask is local to that machine. For a clean reproduction use the
[installation guide](../../README.md#reproduce-the-selected-pipeline), then use
`scripts.rebuild_a4 --install` when the artifact path is absent. The blind
command records the completed pass. A further execution requires a separate
authorization and a checkout with no prior attempt.

```bash
source env.sh
taskset -pc 0,12 "$$" >/dev/null
ulimit -v 6291456
umask 077
mkdir -p scratch
export TMPDIR="$PWD/scratch" UV_OFFLINE=1 HF_HUB_OFFLINE=1
uv lock --offline --check
uv sync --offline --locked --check
uv pip check --offline
timeout 1500 .venv/bin/python -m scripts.rebuild_a4
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m unittest discover -s approaches/a1/tests -v
.venv/bin/python -m unittest -v approaches.a2.test_a2 approaches.a3.test_a3 approaches.a4.test_a4 notes.phase2.test_stats
timeout 1900 .venv/bin/python -m scripts.blind --authorized-once
sha256sum submission/cascade_hunters.csv
```

## Release boundaries

Review of Git history includes every commit reachable from main, including the
four merged research histories. Current A2 and A4 records use portable paths
and commands. Their original absolute worktree paths remain in historical
commits. Keep the original records and review those paths and commit author
metadata before any public release. The repository contains the aggregate
holdout statistics. The private key and individual records remain local.

Before a separately authorized public release, confirm contributor consent and
the project's source license and attribution. The starter's MIT license and
the dataset's CC BY 4.0 terms apply to their respective covered material.
Experimental datasets have separate terms. The organizer requires a team
entry, method description, validated CSV and a public reproducible repository.
Check the submission window and obtain approval for the public repository and
CSV delivery. [Official instructions](https://github.com/omniscale-ai/cascade-hunters/blob/8939a6f1ddae4e637b2b1c8d1a9452294f72674d/submissions/README.md)

The spent synthetic cohort supports performance on fresh simulated distortions
of the shared IPT library. It does not establish accuracy on unseen materials,
other forward solvers or experimental devices. Bitwise regeneration was
verified on the local numerical stack. It can depend on platform and libraries.
