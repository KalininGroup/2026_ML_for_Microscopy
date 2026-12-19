# Phase 3 · Reproduction and local blind packaging

The user authorized the lead on 17 December 2026 at main
`525c78b96fbf93b096124939f734b07522349083` to verify the selected method, run one
official blind pass and synchronize reviewed main to the existing private repository.
The [decision](../phase2/report.md) and [freeze](../../evaluation/freezes/phase2.json)
at `5c2cd1cced3e16f2385714a33890a387f4a08189` stand. The holdout is spent.
No selection, new research, experimental analysis, submission or public release.

## Verification gates

1. Check clean history, earlier outputs, pins, starter, theory and frozen implementation.
   Preserve the original seed-31 product. Regenerate only the selected bytes from scratch
   with the committed training functions on cascade-v1 train indices 0–4127 and
   calibration indices 24000–24239. No caches, learning curve, other variants or
   performance comparison. The sole criterion is SHA-256 equality. Keep the separate
   verification product and logs in ignored scratch. Stop on mismatch.
2. Test the shared protocol, A4 and the packaging code. Exercise the isolated worker
   and official four-column CSV path with synthetic training fixtures only, including
   a full 240-row format check, shuffled transport, wrong IDs and malformed predictions.
   No scoring. Skip the real-panel smoke test. Check all of this before blind access.
3. Verify the pinned snapshot as opaque bytes. On clean lead main reserve a unique,
   exclusive local attempt before prediction. Accept only `a4/direct` from the freeze,
   one worker invocation on all 240 official test IDs, physical arrays alone. Keep
   mapping and CSV in the coordinator. Require exactly the official IDs once each,
   the three finite coordinates returned by that worker, exact round trip and no
   uncertainties. Retain the plan, status, timings and checksums privately. Any
   existing attempt or output, failed guard, invalid row, incomplete run, resource
   limit or integrity failure stops the pass. No retries, exclusions or edits.
4. Review all outgoing commits, objects, exports and ignore rules. Verify private
   origin and ancestry again before a normal main-only push. Stop on any material
   privacy or history conflict. Recheck visibility and tip after synchronization.

## Execution record

Source `env.sh` from the root. Use local Python, offline dependencies, umask 077,
ignored scratch as TMPDIR, one CPU job on logical CPUs 0 and 12, single-thread math,
6 GiB memory, 8 GiB added storage, 2,700 cumulative compute seconds and 1,800 s
worker timeout. Dataset `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`, lock SHA-256
`49076b577022edcd26ab0c19927475c5fa533cfce9039e9b3201ef892fd1b7c9`.
The verification and inference commands write run-specific plans before computation.
Record exact execution revisions, commands, times, limitations and deviations in
the lead ledger. Publish no individual outputs or private run contents to Git.

Before implementation the submission directory contained only its tracked placeholder.
All 35 earlier run plans were accounted for by 28 tuning, six development and one
synthetic confirmation run. No other blind prediction CSV, attempt or Git record was
found in this checkout.
