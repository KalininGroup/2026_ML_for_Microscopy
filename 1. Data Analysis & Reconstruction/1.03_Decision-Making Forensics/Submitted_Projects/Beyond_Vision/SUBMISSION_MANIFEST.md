# Submission copy — manifest

- **Profile:** `public` — without organiser files, AFM imagery or figures showing held-out choices
- **Built:** 2026-12-17T02:52:47+01:00 by `scripts/make_submission_export.py` from research commit `402cfa261f3b4ec2b37c3caf919bd47b736cb00b`
- **Files:** 134 (+ this manifest), 7.4 MB
- **Not a copy of the research repository's history.** The research history stays local as the audit record. The commit ids below are provenance; they are not commits of this copy.

## Provenance (research repository, local)

| What | Commit |
|---|---|
| Source code state from which the final freeze record was built | `bd02b08ec3c02148dd6a7b8dc77975e0ca2675ea` |
| Commit that contains the sealed final freeze record; the evaluation ran at this commit | `abbf351f848e10bb5dcc5b6fcd2145f5154e1d43` (abbf351 is the last commit touching the record) |
| Commit that contains the result of the single held-out evaluation | `c807913d82a1553825aedbc1096fe71672500718` |
| Commit this copy was built from | `402cfa261f3b4ec2b37c3caf919bd47b736cb00b` |

Final freeze record seal `4663b9707f9f1b95215250f49ac1d01eecc0f39347966c04701561db27f7b1eb`; reviewed preview seal `58f8355a5deda32fdd8a2a5b848bba63f20994927978e149f42904c54d1f5a30`; evaluation run 2026-12-16T21:51:27+01:00.

## What is not in this copy

| File or input | Reason |
|---|---|
| `data/` (eleven organiser files) | raw data, distributed by the organisers; never tracked |
| `1.3_README.md` | not in the public profile: organiser file |
| `Introduction.md` | not in the public profile: organiser file |
| `llm_decision_making.ipynb` | not in the public profile: organiser file |
| `notebooks/final_report.ipynb` | not in the public profile: shows held-out choices on the organisers' image or patches |
| `reports/figures/feature_probe.png` | not in the public profile: shows the organisers' AFM image or patches |
| `reports/figures/final_chosen_vs_predicted.png` | not in the public profile: shows held-out choices on the organisers' image or patches |
| `reports/figures/final_preference_maps.png` | not in the public profile: shows held-out choices on the organisers' image or patches |
| `reports/figures/utility_maps_dev.png` | not in the public profile: shows the organisers' AFM image or patches |
| `reports/locked_eval_per_step.json` | never exported: held-out (LOCKED) choices, step by step |
| `reports/video/01_title.png` | not in the public profile: shows the organisers' AFM image or patches |
| `reports/video/05_rewards.png` | not in the public profile: shows the organisers' AFM image or patches |
| `reports/video/06_maps.png` | not in the public profile: shows held-out choices on the organisers' image or patches |
| `reports/video/assets/06_map_panels.png` | not in the public profile: shows held-out choices on the organisers' image or patches |

The per-step file's SHA-256 is recorded in `reports/locked_eval.json` (`a3277e08a65bf80d…`), so a holder of the file can show that it is the one written by the evaluation.

## Files that differ from the research commit

- `README.md`: 2 embedded figure(s) that are not in this copy replaced by a one-line note
- `docs/reviews/presentation/PRESENTATION_MANIFEST.md`: an e-mail address quoted from the organisers' files removed
- `docs/reviews/round2/REVIEW_PACKAGE_MANIFEST.md`: an e-mail address quoted from the organisers' files removed
- `docs/reviews/round2/REVIEW_PACKAGE_MANIFEST_update1.md`: an e-mail address quoted from the organisers' files removed
- `docs/reviews/round3/REVIEW_PACKAGE_MANIFEST.md`: an e-mail address quoted from the organisers' files removed
- `docs/reviews/round4/REVIEW_PACKAGE_MANIFEST.md`: an e-mail address quoted from the organisers' files removed
- `notebooks/final_report_aggregate.ipynb`: rebuilt and executed inside this copy (its integrity output describes this copy: no raw data, no per-step file)
- `reports/gpt2_own_dev.log`: the absolute path of the project folder on the research machine replaced by a relative path
- `reports/gpt2_transfer_dev.log`: the absolute path of the project folder on the research machine replaced by a relative path

## Checks run on this copy (no raw data, no per-step file present)

- `scripts/make_final_report.py --aggregate`: passed; `reports/final_results.md`, `reports/figures/final_contrasts_locked.png`, `reports/figures/final_reward_functions.png`, `reports/figures/final_transfer_locked.png` rebuilt byte-identical to the committed files
- `scripts/build_notebook.py --aggregate`: wrote notebooks/final_report_aggregate.ipynb: 24 cells, 11 executed
- `python -m pytest -q`: 74 passed, 20 skipped in 4.32s (tests that read the organisers' data are skipped here; all run in the research repository)
- No file with a forbidden location or type; no per-step content; no secret-like string; no local user path; no JSON array that looks like a column of choices (30, 70 or 100 integers in 0–19).
- Images embedded in notebook outputs: `notebooks/final_report_aggregate.ipynb` 4.
- E-mail-like strings (listed, not blocking): none.

## Data-sharing notes for whoever publishes this copy

- A copy without labels is not automatically a copy without data. Files in this copy that show the organisers' AFM image, patches or choices: none.
- Result files contain model coefficients, aggregate statistics, and (in the freeze records) model predictions for the held-out candidate sets; they contain no selection.
- The organisers' licence and data-sharing terms were not established by this project; check them before making any copy public.
- If a fresh Git repository is created from this copy, its commit carries the committer's name and e-mail address.

## Files

| File | Bytes | SHA-256 |
|---|---|---|
| `.gitignore` | 845 | `5ad9a5ee15c5c41e6eb1970e80928c55a9daf43482af0e3a1e36f5e81edb186d` |
| `CLAUDE.md` | 11419 | `a1942120ffd2e1f6416a6a135c06f167188438cb1f0584423baa2141b26bc5bc` |
| `README.md` | 18199 | `3dcf2a3d46db1b6c324bce0cf433a99bb3cab3750177a8c060b5b551a4430b63` |
| `configs/dev_experiments.json` | 673 | `b8ead9de1e32649c02aa80cdd4b9f0d837634c17a2f108e1e693b31936e0e3ad` |
| `configs/final_eval_frozen.json` | 822062 | `1c4c17a3a2652a655d97c3d6caef04802c1e80f6a547a7879a62be0f5d99d839` |
| `docs/ABSTRACT.md` | 5896 | `f0181dcb15e89394ca58fbf7cfc3896d271467a5dba44b485bb5822eb0344a51` |
| `docs/DATA_AUDIT.md` | 18726 | `4d7c4d9b683f31b09df9d42c0cdb5cb84db3af6966fd524edd097742c966750f` |
| `docs/DECISION_LOG.md` | 44241 | `1451e36d876ca360e78bde6be3506994d76190c6d799edfb90674d4d4df2fedb` |
| `docs/EXPERIMENT_LOG.md` | 52964 | `a1e7a1337bbaf8e719029cb87ab62931091afb30e86e9a16ddfde53cbc5b6671` |
| `docs/FINAL_EVAL_PROTOCOL.md` | 19940 | `a7c7d3b10b9098a359a047e366bdd0f40f3d072e500b8309b70875d7d8fb3785` |
| `docs/GPT2_TRANSFER_PROTOCOL.md` | 11274 | `7dd850df4e2014ee519aea8d8c0ad3d1b30d261dc2ca60f101837158f0cdd198` |
| `docs/RECOVERY_BENCHMARK.md` | 10722 | `6e73f7b897e4da61313131d06243e627f11b841e4c069952670590d52011f68e` |
| `docs/RESEARCH_PLAN.md` | 24351 | `c7718c6edfb78fa13dd193c80257420484d9aaeb7e9a0e6981afdfdb2a25da6c` |
| `docs/REVIEW_LOG.md` | 61228 | `53c544f991f9b06d5740b1ee948d4611b5b7270220c06e2e87bd564e49326772` |
| `docs/SUBMISSION_CHECKLIST.md` | 10032 | `d0f8de7c868bb5e78586663714d0acc63e64755bb3d4e94471b5baa0fb524433` |
| `docs/VIDEO_SCRIPT.md` | 6733 | `28ff1d0c864301daa909d668580c7c4b0fb10e37bc16dba664584d4de1c994a1` |
| `docs/abstract/Beyond_Vision_Abstract.docx` | 82826 | `b6d30f5bc6c3c78cc0dda19d721157b976225a81632866ed62a58d68923a60fa` |
| `docs/abstract/Beyond_Vision_Abstract.html` | 108024 | `92bd04837470b9eed1523f158bd84ffea52d8287ed032c329c6c427888f3b791` |
| `docs/abstract/Beyond_Vision_Abstract.pdf` | 199535 | `7f1f2d75b60d924e9a48ad514e34a870c39202cb1bd6466e57f7710c0006a02b` |
| `docs/abstract/fig1_heldout_accuracy.png` | 75014 | `67feae9f48f125c14b7bb63534b2130a4bd37a44d308570a220b67c4b0563e1d` |
| `docs/archive/ABSTRACT_v1_2026-12-16.md` | 5985 | `3f30a4a18ee78bf238a2fa1467287004ab28c3356d9d3f314f073287cdb97743` |
| `docs/archive/ABSTRACT_v2_2026-12-16.md` | 5032 | `e6a862e74c41032a855190f090dad9251442b951f4a244d94fa801c08e270b91` |
| `docs/archive/FINAL_EVAL_PROTOCOL_draft_2026-12-15.md` | 12639 | `6bed82ddd4be4c43193f5c92b1dc73c7b98293356dc5b5a02a99d2f7ea9d9ce0` |
| `docs/archive/GPT2_TRANSFER_PROTOCOL_draft_2026-12-15.md` | 7795 | `75c47b741c08ba75b4ad3ff6cf8ea1e02b16c78331a48216d6dd2498f2ef62f8` |
| `docs/archive/RESEARCH_PLAN_v0.1.md` | 33922 | `88d9fa39fb2b9671075297189d8c5c300a9ac0cb9b232651ce7f3420539b19b6` |
| `docs/archive/VIDEO_SCRIPT_v1_2026-12-16.md` | 3747 | `7dcdafecfde634c3fe1b9ccba4fdd08b3d13e1c844f0ccb732b0be197e698b09` |
| `docs/archive/VIDEO_SCRIPT_v2_2026-12-16.md` | 3825 | `704505a82604b72541aad9c8d9404bdf4114e58e3e74d4047a73d842c018afc5` |
| `docs/reviews/presentation/PRESENTATION_MANIFEST.md` | 22178 | `8bad21a5d943f14bfdb834e01c0578241dd1c4b658fb6236f37839f116ee32c0` |
| `docs/reviews/round1/PEER_REVIEW_ROUND_1.md` | 10939 | `a6ffae41c829da4180770e1ec49444b11bd04c394a34a78195bb73f9304a9e92` |
| `docs/reviews/round1/reviewer_dev_check.py` | 3299 | `6bd4103f9cbf9fe9aa1e3b3bdf34b13000c21bd49a0c1352782def0b70e97bb5` |
| `docs/reviews/round2/PACKAGE_NOTES.md` | 10795 | `aa6c7e2aa4cc47825ba27222a33083be2f5173fb059f7436505e567bd7b96044` |
| `docs/reviews/round2/PEER_REVIEW_ROUND_2.md` | 17912 | `beadddde0d99ccb9913750460bde030226cbd337751f6b96738f6b2b5d727eb6` |
| `docs/reviews/round2/REVIEW_PACKAGE_MANIFEST.md` | 16591 | `b8f9c7acd0c1ee948e16fb08974946701caf97cf0b4cb797761f1877f3c6e1b0` |
| `docs/reviews/round2/REVIEW_PACKAGE_MANIFEST_update1.md` | 24180 | `cec24f026eb8fdb1041f1a97bd1edef1d2a899e4b468bf27f75d09bee75f2af6` |
| `docs/reviews/round3/PACKAGE_NOTES.md` | 9681 | `9e18f1975afc6341e8fd875126db5b80e53b23d1b3d1281e6a9de2f7b161da0a` |
| `docs/reviews/round3/PEER_REVIEW_ROUND_3.md` | 12679 | `d2358d92f8165ea6ac790ca52323f7e4422899c0ab7598ff448a6a79f59ef788` |
| `docs/reviews/round3/REVIEW_PACKAGE_MANIFEST.md` | 29833 | `640b1ffb6165a31b03e140f13d8d2b9cce70f1c929cb46a57ad527b2890a39dc` |
| `docs/reviews/round4/PACKAGE_NOTES.md` | 5279 | `108d3b69f6f17bb205f24a1e2d3b3f9c90a43dcebb764a1f4d316af11db8a3e4` |
| `docs/reviews/round4/PEER_REVIEW_ROUND_4.md` | 12102 | `922cff47c5a2e4e4cca9f7fd61c97115f180c8e931b31e101fadd868724d867c` |
| `docs/reviews/round4/REVIEW_PACKAGE_MANIFEST.md` | 30609 | `baa1c5f28b3f7dd6ee943fc06182dfd40340d0c0e78a98c2abd59b18b8cac9fc` |
| `notebooks/final_report_aggregate.ipynb` | 917963 | `d4fc921fc208003f0ab96c1311d1baa5478f8b8f1468310c897ff50b8c9af0aa` |
| `pyproject.toml` | 522 | `6eea9c5e166d49debbce1b1aa408afd5cd5fb3523b3ea133c18271c90c320c9e` |
| `reports/data_audit_summary.json` | 16296 | `f5fa4d218cf48050c409e2804d176aafab644ff5150e81ef4afe3c2bea4a48a7` |
| `reports/drift_deterministic_rules.json` | 17446 | `441e494780e6f1e480181edaf8aa62d2025fa05669d527bbf89d561397efa764` |
| `reports/drift_diagnostics_dev.json` | 76731 | `d5611ad46bd8dc936d1055e9131f9fc4a9bf6152dc5a0a999afb99c69220f744` |
| `reports/explanation_models_dev.json` | 16593 | `5f9b3bb2a7b2df391bc87e4ca6fd904a0e6caa8e23f1195868abec92926e5010` |
| `reports/feature_probe_synthetic.json` | 5466 | `c309467ae44c3a06c5bb24b5963459bc12f01a7e3a6fd6e6412f71f821716db0` |
| `reports/figures/coefficients_gpt01_dev.png` | 121876 | `070975cafc8fbf30b1d226f14d3374b516566e1de2e34ff00a49d9b20a060b1e` |
| `reports/figures/explanation_models_dev.png` | 156806 | `907c1e9c46089ef7885dfea6c1048956474c074f98b093b9b2ed923b819535e2` |
| `reports/figures/final_accuracy_locked.png` | 193979 | `46e3f32b140e1d535eaf01159a81cae592be204dfaf51fadbda0026243d8e54c` |
| `reports/figures/final_contrasts_locked.png` | 142024 | `0466e49f0e80f33f21042804922bcae68e76a1acaecae49f5131c5bd50dcb9f8` |
| `reports/figures/final_reward_functions.png` | 175584 | `55641f7982442c95c88d0a6432c74c25f3dd2c5662d0bb0ce5d84bd121bdb913` |
| `reports/figures/final_transfer_locked.png` | 145403 | `db59b82796f698619e180322cc6d7c2a467a888af9711148be66cc7e6d86491f` |
| `reports/figures/gpt2_transfer_dev.png` | 194166 | `7e10392695b357ad92036d714ac369bf4e104b9cb0e7da79b0fdb5908fa012b7` |
| `reports/figures/leading_feature_dev.png` | 113316 | `7fc7084f58789b37177b0a2f961f3fa984caa75a0302e79eb161cafa79f9085e` |
| `reports/figures/pooling_by_representation_dev.png` | 106247 | `d700ce11298a9c6444d635564808874498f64fd320e21d6efd3bc89a5157deef` |
| `reports/figures/recovery_benchmark.png` | 133006 | `a2f409747eabbf7f96df97a554abd1603e351ea2a8dc1cdafea62ef7e8ce38e7` |
| `reports/final_eval_preview.json` | 822500 | `de9f10d2dfbe4dbf98fff13ab024f584d51e6c4e7652837f2cce2ee13cd9c2ce` |
| `reports/final_results.md` | 10622 | `ea8b692364053b212160f5cb47d703866ff513a9c9568af1e915431bd70dae3a` |
| `reports/frozen/gpt01_content_models.json` | 22391 | `da930b1714fcb8ee65170014573eb352a516bf6dc8a14c20377a7ae601e21893` |
| `reports/gpt01_freeze_preview.json` | 22434 | `0a94a274bcf94485b8023acc47dc7dcd02967c7808fc17bebc835d59c0f905ed` |
| `reports/gpt2_own_dev.json` | 25838 | `165ae776317e1b67fd3b8ed93c060fbb650d33d6191d89d6d24bfbe6d4bf50e0` |
| `reports/gpt2_own_dev.log` | 4249 | `2746d01772ea02f9de165791d649e2c7b87a24e8e1b7363756534026a728b9a9` |
| `reports/gpt2_transfer_dev.json` | 12555 | `3303cc62612086cdc417121ff319313faa4d8f552046f269c297df6d97dca816` |
| `reports/gpt2_transfer_dev.log` | 2195 | `bb98a52b8b828f05b28f0d33c9e502f799a79adaef588e1144cce0c3b6584af5` |
| `reports/gpt2_transfer_power.json` | 8247 | `52c3a881455116a5182b420d68875ac4af51c27090c4728ba5842173b6ccf339` |
| `reports/history_drift_dev.json` | 5701 | `59cf26b6da25c24399191d883519e6acf6e95cb67a8179fe91349cd5f420da80` |
| `reports/label_access_log.jsonl` | 7130 | `131b1f17321e9470b8ac47dd53402e165f033d52c79aff0a6e5e44d98b2cc7ca` |
| `reports/leading_feature_dev.json` | 21212 | `8072a2b7dab89272d204a7f8aca0e3ac481695e28f110e7c4dd4875774c5ce05` |
| `reports/locked_eval.json` | 53781 | `74c0750598fb1eb8a0bde8c7d93166d52b7a21d87728136d3b612bcece7d6c21` |
| `reports/locked_eval_attempt.json` | 492 | `163bb67646055c1cd8f678fc69994f3c5cac5d5970a387bc52f07006cb3c3f9e` |
| `reports/locked_eval_dryrun.json` | 22422 | `a521016c2ccfef6e262bb0a2b6e4061a2ff4f3029d93ddf87ad0fbb92f1527a5` |
| `reports/optimizer_checks_dev.json` | 24700 | `26e89a0dca92da7fd91c38601135793cdb499374cfd9978bc9d7aeba447f1689` |
| `reports/per_trace_dev.json` | 12663 | `b5bc2f048c1b0c1ce82645c49add71ea4a6535348ebb845478950ff2f1f8d594` |
| `reports/pooling_gpt01_dev.json` | 9545 | `954e72198f149562070729e657ae5cdc7ef75696f1a2ee407f1eb60125d5d3c7` |
| `reports/recovery_benchmark.json` | 74379 | `c58faf57b928f212d1e3ef97127b13ae4f09f45ec905829bfddec07d9e6fad60` |
| `reports/representation_dev.json` | 31386 | `9d2ffa6c1ac25fd971211cf16c46537442e23688dfb0ec38a2c63943cab64f1b` |
| `reports/scan_dev.json` | 20257 | `aa150680dd1af29b32790a3a403e43e750095f38de7e0aba0b3601e94a4d281e` |
| `reports/video/01_title_public.png` | 123070 | `c35ebd05b688e8e06fa746bffae5e8dd1ad724db9689aa1c07ef52e6c2099035` |
| `reports/video/02_model.png` | 137864 | `3204a42387e8ddae71451bbb8f26ff342c465f6c5e5a9a6657b3e51d649696ef` |
| `reports/video/03_protocol.png` | 117636 | `a74404a6b8084e26d6f255d0ed70364c63fad01d722add6626bfd3f0a89b4d1f` |
| `reports/video/04_accuracy.png` | 152782 | `046b053310072606866c3a8d2db88c80ecd459ef3be6bc98c7a5f8ce6d3680e4` |
| `reports/video/05_rewards_public.png` | 190766 | `4a5ce57a73ec19e830c1f9ebdc5c56acfb64ded6e459a13594ff63c9eb47d3ce` |
| `reports/video/06_maps_public.png` | 127670 | `cd417878fec6009d7712ca38847ac0d4123372d920412cee512147ddc984a9a5` |
| `reports/video/07_contrasts.png` | 161425 | `7640ed9dee32ce7a2941c22660a944ea7a7efa8ec466faf25acfb2a27b3ef869` |
| `reports/video/08_transfer.png` | 178460 | `4c1a828f77f2eee24c1e60b091670efc0841b8cfb631e6638e3565b463dfc47b` |
| `reports/video/09_limits.png` | 128589 | `76890b078701c0c278fefea48fc72c281117843a83ecb9690971de68491545dd` |
| `requirements-notebook.txt` | 27 | `84881b0d3bebbdf8d262d1c1542587b689e1f81691c5eb12e8d04b4c132f78f5` |
| `requirements.txt` | 159 | `b09958970f35b8d44bbfc068d50df0498d23ab38672f21c84575cffa1d6535b7` |
| `scripts/audit_data.py` | 15508 | `3222e1970958b8fd0f30489a5dfff8992d09f64bcebd48ca6627efc2d26f4c4f` |
| `scripts/build_abstract.py` | 7006 | `0d28c904d357d11b79a0b8e39f7d042952cd6e7d6ec0a8c812cde0678c97590a` |
| `scripts/build_notebook.py` | 18178 | `56688bccea40a32392224e2904684a3cb4bcaccad6300ae14e9a97f294b8bc34` |
| `scripts/freeze_final.py` | 17422 | `5e6f2a3463c824a6bb4f28ba2abadb3d8be8f783df7973c8d04d97614549171d` |
| `scripts/freeze_gpt01.py` | 7286 | `d911284102d430940e27e127507a3819aa8ddc648d2709037a428306b2590206` |
| `scripts/make_figures.py` | 20591 | `c0ae6d1a3bea835dcc772d37067f315a69e680b7d87326414815884a28750da3` |
| `scripts/make_final_report.py` | 35697 | `a6fe0631df23d82d068c97d95856881bcc2e2d26f72b3532edcfe4dc7495f849` |
| `scripts/make_presentation_package.py` | 28122 | `f7ca5ded1bb21520ad21db0ca7f4504d0d8142c8f64b94e5cff205840b700afa` |
| `scripts/make_review_package.py` | 12381 | `9c492d1b35ab641f39a290c9fe2ff8f3a3f8d9beec55df660523feabc27ea62a` |
| `scripts/make_submission_export.py` | 19590 | `3cbb033ab2bbd787c83f0b527df3f60f9416adc58e77cf1372ca6d389c9a97bd` |
| `scripts/make_video_assets.py` | 39478 | `5db8b936fe7aa7608a0d09fb6f66d742aace97509b2021778710b04c59d638a9` |
| `scripts/run_drift_deterministic.py` | 2201 | `aee8e9dc85953a9d48de50d14bc01017a5e17795eb61b1b75edcac812a622da5` |
| `scripts/run_drift_diagnostics.py` | 9016 | `4b13b5236284000f47bc9e7a7e7ca617479d6f4a04ade2140eb8502b9fded67f` |
| `scripts/run_explanation_models.py` | 4644 | `e781497682ebeb69c879800d29150466e5b25b9fa06b527aa4e1468af7f7fe8e` |
| `scripts/run_feature_probe.py` | 4847 | `868f1f8b979f49e242bdfbaf065b9964ce466b8d945f9bd91856fd1eb2a57d9e` |
| `scripts/run_gpt2_own.py` | 13323 | `99818d5ea27e1ad83c549ab464a81218609823c612d1bd8cc9626f675dce3356` |
| `scripts/run_gpt2_transfer.py` | 13059 | `d6443104c394c5370e690f343123ca434034cc825b5c8ce95e5bb6d028be190a` |
| `scripts/run_history_drift.py` | 4392 | `25f577c0a3371aa20862309c7dfb03027c666c228317c79b7c12aaa64833dd08` |
| `scripts/run_leading_feature.py` | 5019 | `623e9f926f4adaab6fa86e29f8186ecf98315c3323354c47d14017dad9e42e91` |
| `scripts/run_locked_eval.py` | 13745 | `6beacd55797c4086de18cbe45a098455dd97275ab7d825b7fa33b3e88210e0ae` |
| `scripts/run_optimizer_checks.py` | 7673 | `4a74cd1bcf74bababdebdde089e13d755e6ecd2ce63345644266ac779689cfa9` |
| `scripts/run_per_trace.py` | 5862 | `ce5c396b6e870978a9ec58701a49dc70104e9716a607da5a8a843ebdcb1051d5` |
| `scripts/run_pooling.py` | 4228 | `de9991b68363f7a83b7890b0359b19cc928c5e5c75d8f197acb83885efdb8102` |
| `scripts/run_recovery.py` | 9189 | `c42e752ef7ebb2909157abd06b7e5ff311f3e695a1893378c9d08ddb30bf2320` |
| `scripts/run_representation.py` | 7719 | `097527fb71d0236d3099a10839b91642512350d0480541eff9631437c2f3f401` |
| `scripts/run_scan.py` | 2867 | `07f9e03eb442ce84466ed3bc2019129982ca18809bc65b994a6ccc6ff06d46a8` |
| `src/dmf/__init__.py` | 111 | `b5c89df5c76c98a52081a041cda8cf7724227ea3c12ba12c0ce8fc3d54a53447` |
| `src/dmf/choice.py` | 7123 | `6a76de6c230791ec012c260390790dae87ea1843d5d95dadd3a0603682d3ee75` |
| `src/dmf/dataset.py` | 5612 | `3da38f397d7f71155ebfcf8ee44232f9085cb3b520b4697ab528b7af7148c88a` |
| `src/dmf/evaluate.py` | 10668 | `9e98b494ed406d458a861978736474e8372e7a90f7a6d19a64ad6bb8f4299ff3` |
| `src/dmf/experiment.py` | 2024 | `fcd8248b3c0eb023f293b6f7c7b835270758f269472b04e6a7ddb9ece849f49a` |
| `src/dmf/features.py` | 8099 | `7fcc6dcc2c8732f80588b44358d965e2f220ff371c35626447975ef5518ed45c` |
| `src/dmf/final.py` | 14919 | `1b71d34750138cd601a6db7371585f5af3916928410ebdefe94f12ed3abcb319` |
| `src/dmf/io.py` | 4805 | `37723197c72fa50ae534e75c66adc12bbb515169bca7af8cc806c26ba07a1069` |
| `src/dmf/protocol.py` | 9107 | `5ec8a5d741d4faca8edec4ef4a57da0ba24de00e48ce25b3bb6cb29e5f0b2113` |
| `src/dmf/transfer.py` | 2073 | `c92545316c88c572463d426f2e240252da0b9ff674e697202d71bc31f95b116d` |
| `tests/conftest.py` | 3683 | `6af3abf125ee9a09537db120eb235c7ca3de97a72a4effbc2b87cc64fa747216` |
| `tests/test_choice_evaluate.py` | 11530 | `bb19d26e2a9676c0643650f93a86aee75bae270f04b3034395a22ccf2bf216df` |
| `tests/test_features.py` | 4198 | `5188b1e5dc296d0a9e2ecdb706ea1d7f2cc12abd46a29f9e8eb1df95bafedc00` |
| `tests/test_final.py` | 8086 | `db2bf8559079538264b2665248b57410a450105d380229d875b4aaec2433970e` |
| `tests/test_io_dataset.py` | 2697 | `7be25e533bb3f2b23cca9a77264412402ef0921962bace7e2a55422a4049af0e` |
| `tests/test_locked_eval.py` | 10877 | `281fa1e9339166ddc5441c2ed7e326f27ba7de7bad05cfa3c865e3877bf2b4e7` |
| `tests/test_presentation_package.py` | 2549 | `f04737f7a7aff733db0c8033239512ff2fca2bb9a294a2d2607bc534bdedbbce` |
| `tests/test_protocol.py` | 7873 | `5bf94cc10b090e9e41aa3680acc8fa2e330737b4e13dccb33987936fcc54ee75` |
| `tests/test_report_and_export.py` | 4633 | `e6bfd73c4a8d2186458c577c98cc520e916ad552a6ca2c94028b9ab0af859aa5` |
