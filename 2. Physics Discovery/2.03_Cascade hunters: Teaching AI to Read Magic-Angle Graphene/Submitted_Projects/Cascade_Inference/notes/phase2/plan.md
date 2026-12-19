# Lead protocol for Phase 2

Approved by the user in the Phase 2 launch on 2026-12-17. Lead checkout main, starting at
`fa18a9f236b0fe132e334d579085e25d02b9063a`. The project protocol v1 and user instruction govern.
No agent writes, blind inference, real measurements, retraining, new candidate, external transfer or submission.
Use `source env.sh`, `.venv/bin/python`, CPU 0,12, one job, single-thread math, 6 GiB RAM,
8 GiB additional disk, 2,700 elapsed compute seconds, worker timeout 1,800 s inside that budget.
Inspect timings, process peak RSS and storage between stages. Stop on material defects,
inconsistent evidence, leakage, loss of isolation, ownership conflict or budget. Keep all failures.

## Ordered gates

1. Read-only provenance and integrity checks against the four clean worktrees. Check the approved
   snapshots, commits, complete tuning records, hashes and decisions against the registered rules.
   Verify pinned dependency state and snapshot. The full checksum treats restricted files as opaque bytes.
   Omit tests/smoke.py because it loads real data. Run the shared unittest suite including its isolated fixtures.
2. If eligible, integrate the four reviewed tips without rewriting them. Verify existing A4 products by digest
   and numerical structure, install identical ignored copies in main. Audit the A2 fitted scalar and A3 config
   against training products. Run each method's tests. No scientific code or configuration edits.
3. Reproduce the locked tuning matrix in historical order A1, A2, A3, A4 with the canonical runner on
   the fixed 60. Use one shared baseline replay and one per distinct locked spec, including negative controls
   (27 method specs and one baseline). Compare full metric dictionaries and sorted CSV digests to the original
   randomized transports. Only aggregates and cryptographic digests, no reading tuning rows or reconstructing
   truth. No selection or changes. Investigate mismatches before advancing.
4. With complete checks, one canonical official development diagnostic per locked approach, in fixed order
   a1/extension, a2/window2, a3/core, a4/direct. Use the two identical Phase 0 official baseline runs
   reverified by checksum and scoring. Record all outcomes, no reranking, debugging or experimentation.
5. Only after these gates commit a formal five-way freeze under evaluation/freezes. Test whether weighted
   near hits improve over baseline on 240 fresh cascade-v1 draws (80 per level). Minimum gains of
   0.03/0.02/0.02/0.02 respectively. Secondary A1 vs A4. Use paired stratified bootstrap
   (20,000 replicates, seed 3102), adjust across five contrasts and distinguish practical from
   statistical support. Exact hits, parameter errors and time in that order resolve ties.
   One invocation only. Keep the private file in the runner's protected, ignored directory. No retry or
   inspection before completion. Stop on failure. See the formal freeze for the full decision and analysis.

## Initial lead ledger

Job `fc9db83b16c74fe6bc86878d113ccd08` covers the Phase 0 verification and pre-integration record audit.
Use the commit containing this plan. Run uv lock --offline --check, uv sync --offline --locked --check,
uv pip check --offline, evaluation.check . and unittest discover -s tests -v, then check the existing
records against the fixed roster. No new scientific comparisons. Expect identical pins and unchanged evaluator.
For all stages use dataset `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`, lock SHA-256
`49076b577022edcd26ab0c19927475c5fa533cfce9039e9b3201ef892fd1b7c9`,
starter `8939a6f1ddae4e637b2b1c8d1a9452294f72674d`. Job logs in ignored scratch/phase2.

### Build identification and test plan

The extra provenance assertion in `57015ba93d2c12c959de823dd8ac0f0b02e8c035` failed
2026-12-17 15:48:21 UTC (0.23 s, 34,680 KiB) before any replay. All 31 Phase 1 and both
Phase 0 records show CPython 3.12.3 built Aug 31 2026 10:18:26 with GCC 13.3.0.
All five environments point to /usr/bin/python3.12, now Ubuntu 3.12.3-1ubuntu0.19
built Dec 15 2026 18:28:39 with GCC 13.3.0. The historical interpreter binary is unverified.
Check historical strings, current release and compiler explicitly. Protocol pins remain identical.
The same digest and metric acceptance criteria stand. No shared safeguard changed.
The earlier inspection of the learning curve used a nonexistent curve_points key, corrected to curve.
The locked roster has 6+8+7+6 non-baseline specs.

After integration run job `581ae910c2fd416db3aacbf42fb36406` for copying verified A4 products
and checking all suites, exact same pins and resources. Run unittest discover -s separately on
tests, approaches/a1/tests, approaches/a2, approaches/a3 and approaches/a4, using the
respective unchanged test fixtures. Expect no inference or evaluator changes. No model fits
outside unit fixtures. Then replay exactly the ordered roster by canonical CLI. Keep the
full runner records and per-launch time logs. No dev launch until every replay matches.

### Decision and analysis lock before dev

The [decision draft](decision.json) specifies the analysis before the first new development diagnostic.
Only the subsequent formal freeze enables confirmation. The 2 point indifference band matches
the smaller original practical threshold. It prevents one or two hard cases from automatically
outweighing exact recovery and is a decision convention. It cannot establish statistical equivalence.
Compare scores by integer ticks. No development measurement will change the decision procedure.
Use both verified historical development baseline runs for scoring checks, the first lexically
for descriptive timing and identical predictions for pairings.

Analysis job `b7f75577810f48a3a7a7fd9f476d341f` covers arithmetic tests
(`-m unittest notes.phase2.test_stats -v`) and the pre-confirmation aggregates
(`-m notes.phase2.analyze dev results/curated/phase2`) at this commit. Check every scored
metric against the runner, both baseline records, input and output hashes. No dev confidence
claims. Report all strata and errors. Process only completed predictions.

Confirmation analysis job `fd1462d09f4c435a9dc7d87c5a195ad6` is conditional on the one
successful canonical holdout at the formal freeze SHA. Run
`-m notes.phase2.analyze RUN_ID results/curated/phase2` at that same revision.
Reconstitute exactly those inputs and answers privately by protocol, verify digest and
reconcile all metrics without further predictions. Use the identical predeclared contrasts,
thresholds, uncertainty and tie rules in the formal freeze. No unpaired significance tests.

### Official development denominators

All four canonical development records completed. The first aggregate export at 15:57:28 UTC
failed a lead analysis assumption (1.60 s, 105,368 KiB), after writing tuning.json and before
development aggregation. The official set balances difficulty only. For miscalibrated, mixed,
noisy-tip and warm-broad the observed cell counts are 6/4/4/6 easy, 6/4/7/3 medium and 5/5/7/3
hard. Use these denominators and compute any profile-specific weighted rate from the three
level rates. Retain the 20-per-cell requirement for the synthetic holdout. Re-export to a
fresh ignored directory and compare the original tuning export. No new runner calls, model,
scorer, holdout rule or candidate changes. Same analysis job, pins and limits.

### Post-confirmation reporting

The sole completed [cohort](20261217T160235Z-59c8a82f753549e2aca840c7480cc6f3.md) at
`5c2cd1cced3e16f2385714a33890a387f4a08189` is spent. No new experiments.
Job `2f84a0cffd374488b84cbdd4619a6a86` covers deterministic presentation exports and
verification only. Same pinned environment and limits. Use the commit adding figures.py,
run `.venv/bin/python -m notes.phase2.figures scratch/phase2/plates` against reviewed
aggregate tables. Confirm arithmetic from the strata, review the plates, repeat to a
separate ignored directory for digest comparison, then promote only reviewed small
figures and aggregate tables. Retain any failed render or revision in the ledger.
