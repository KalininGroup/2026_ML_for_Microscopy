# Public reproducibility checklist

This checklist covers the software and evidence needed for a separately
authorized release. The report and aggregate figures are already tracked.
The A4 rebuild has been verified on the original numerical stack. Exact
regeneration of the Phase 4 exports currently uses private run records.
There is no tracked repository-level source license at this checkpoint.
[Phase 3 verification](../phase3/handoff.md#reproduction-checks) · [Phase 4 review](report.md#review-and-credits)

## Freeze and clean-environment check

- [ ] Identify the release revision and publish a readable manifest of
  upstream starter SHA, dataset revision and subset, lock digest, candidate
  config digest, seed and expected artifact digest. Retain the checked
  provenance for both the Phase 2 selection and Phase 3 execution.
  [Freeze](../../evaluation/freezes/phase2.json) · [Phase 3 provenance](../phase3/handoff.md#local-submission)
- [ ] Verify the environment from a clean Linux x86-64 clone with Landlock
  ABI ≥4. The verified stack uses Python 3.12.3, uv 0.9.3, NumPy 2.5.5 and
  SciPy 1.18.1. Use the locked packages, pinned starter and prescribed
  numerical-library thread limits. Provision official theory from its
  pinned upstream revision under `data/$CASCADE_REVISION`. The artifact
  rebuild checks the entire `theory` subtree, including the supplied QMC
  portion. Confirm that a fresh reviewer has legitimate access and that
  the subset matches the expected digest. Keep data and environments
  outside Git. [Installation instructions](../../README.md#reproduce-the-selected-pipeline) · [Theory digest check](../../evaluation/check.py)
- [ ] **Reconstruct A4 in the fresh clone.** With the verified snapshot and
  environment in place, run the commands below. The committed trainer
  uses seed 31, synthetic train indices `[0, 4128)` and calibration
  indices `[24000, 24240)`. The rebuild checks the generated NPZ against
  the frozen digest before exclusive installation at
  `artifacts/a4/direct_s31.npz`. Use the command without `--install` if
  the artifact already exists. Its bytes can depend on the platform and
  numerical libraries. Record failures against the original digest and
  reproduce on the verified stack. [Rebuild code](../../scripts/rebuild_a4.py) · [Prior byte-for-byte rebuild](../phase3/handoff.md#reproduction-checks)

  ```bash
  source env.sh
  umask 077
  mkdir -p scratch
  export TMPDIR="$PWD/scratch" UV_OFFLINE=1 HF_HUB_OFFLINE=1
  uv lock --offline --check
  uv sync --offline --locked --check
  uv pip check --offline
  .venv/bin/python -m evaluation.check theory
  .venv/bin/python -m scripts.rebuild_a4 --install
  sha256sum artifacts/a4/direct_s31.npz
  .venv/bin/python -m unittest discover -s tests -p test_submission.py -v
  ```

  Expected A4 SHA-256 is
  `b1ba3d7943a9ee598b4965f4cbbfa0f4b3d04f107b6e195f942074ceabee8f9f`.
  The submission tests use synthetic fixtures. The original submission
  CSV and official blind run remain separately controlled.
- [ ] Document the authorized reproduction entry point and CSV schema
  `id,theta,eps,w0w1` with 240 official IDs. Keep the existing freeze and
  one-pass guard. A later official replay needs an eligible checkout,
  the full pinned snapshot and explicit authorization. The form asks for
  the team, CSV, method description and a public repository link with
  reproduction instructions. Confirm organizer availability before any
  separate submission. [Phase 3 handoff](../phase3/handoff.md#local-submission) · [Pinned submission instructions](https://github.com/omniscale-ai/cascade-hunters/blob/8939a6f1ddae4e637b2b1c8d1a9452294f72674d/submissions/README.md)
- [ ] **Provide an independent Phase 4 reproduction path.** Reviewers can
  inspect the tracked figures, tables and digests now. The current
  `approaches.phase4.review --check` binds to exact local run IDs and
  their private inputs. For public figure regeneration, export and
  validate a narrowly scoped set of licensed derived plotting inputs
  without source keys, private rows or dense experimental spectra.
  Document how an authorized independent reviewer can rebuild the
  Phase 4 analysis from lawfully obtained sources and compare its
  unordered sealed digest at the locked fit revision. Keep the private
  historical run and the post-disclosure report distinct from any
  independent replication. [Recorded review inputs](../../configs/phase4/review.json) · [Phase 4 seal](freeze.json)

## Licensing and attribution

- [ ] Confirm contributor consent and rights in the project code and
  reports. Add an approved project source license and a notices or
  citation file. Preserve the pinned starter's MIT copyright and
  permission notice wherever its covered material was copied or adapted.
  Inventory any other reused code and check its conditions. [Starter license](https://github.com/omniscale-ai/cascade-hunters/blob/8939a6f1ddae4e637b2b1c8d1a9452294f72674d/LICENSE) · [GitHub repository licensing guide](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)
- [ ] Label data and figure rights by source. Credit the creators and
  pinned input versions, link the license and document conversions,
  smoothing, feature extraction and derived visualizations where
  applicable. The dataset card identifies generated IPT, pseudo-experiments
  and the Wong, Oh and Choi sources as CC BY 4.0. Check each source README.
  The QMC directory calls for attribution to Lorenzo Crippa and the
  corresponding papers. Confirm permission before redistributing its
  spectra. Xiao and Yu granted hackathon-specific access. Obtain the
  authors' written permission for any redistribution of those files.
  [Dataset terms](https://huggingface.co/datasets/omniscale-ai/cascade-hunters/blob/1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc/README.md) · [QMC notes](https://huggingface.co/datasets/omniscale-ai/cascade-hunters/blob/1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc/theory/qmc/README.md) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- [ ] Credit the team members and individual method contributions, the
  challenge organizers and solver authors, the theory parameter source
  and each experimental paper and repository used in the report.
  Retain the original figure attributions for slide and article reuse.
  [Project credits](../../README.md#attribution-and-reuse) · [Phase 4 source credits](report.md#review-and-credits)

## History and publication review

- [ ] Audit the exact release refs and every reachable commit and blob,
  including the four merged method histories, any topic branches or tags
  to be exposed, and Git LFS objects. Separately inspect release assets,
  CI artifacts and any other files the hosting release would expose.
  Check author names and emails, commit messages, deleted files,
  notebooks, embedded outputs, absolute paths, credentials, restricted
  inputs, association keys, row-level predictions and model binaries.
  The existing Phase 3 record flags absolute worktree paths in historical
  A2 and A4 commits. [Prior history review](../phase3/handoff.md#release-boundaries)
- [ ] If any history is unsuitable for release, prepare a separately
  approved sanitized export and retain the private history as the audit
  trail. The frozen A4 verifier checks historical ancestry as well as
  digests. A history-free export would require a reviewed provenance
  mapping and release-specific verification that proves the original
  predictor, config, artifact and pins match. Demonstrate this on a
  clean clone of the actual release candidate. [Verifier](../../scripts/frozen_a4.py) · [Reproduction record](../phase3/handoff.md#reproduction-checks)
- [ ] Approve the exact release revision, license, redactions and scope
  with the lead and contributors. Verify the documented build and
  fixture commands from the candidate public tree before publishing.
  Record which claims a reader can reproduce from tracked artifacts
  and which rely on restricted inputs or independent authorization.
