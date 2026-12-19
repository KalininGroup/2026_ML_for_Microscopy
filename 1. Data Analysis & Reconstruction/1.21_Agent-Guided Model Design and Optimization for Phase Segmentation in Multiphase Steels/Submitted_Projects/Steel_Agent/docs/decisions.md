# Decisions

One line per team decision that changes the spec, split or rules. Newest at the bottom.

| Date | Decision | Why | Who |
|---|---|---|---|
| 15 Dec | Raw data (171 pairs) kept in git under `data/raw/` | Zenodo is a 3.6 GB zip and hard to reach; 35 MB is fine | team |
| 15 Dec | Damage pixels (yellow) -> 255 ignore (final) | Challenge has only ferrite/martensite/ignore; organiser did not answer | team |
| 15 Dec | Split stored as folders `data/raw/{train,val,test}` (144/20/7) instead of lists | Easier to see and use | team |
| 16 Dec | Environments managed with uv: dependencies in `pyproject.toml`, exact versions in `uv.lock`; `requirements.txt` kept for pip/Colab | Everyone (and the client) gets the same library versions | Arthur |
| 16 Dec | Metric tests added (`tests/test_metrics.py`) and Dice martensite added to the report (Dice = 2 IoU / (1 + IoU), from the frozen pooled IoU) | The proposal requires Dice; the frozen scoring code stays unchanged | Arthur |
| 16 Dec | `agent/` changed after the freeze to finish B2/B3 (loop, logging, sandbox, prompt) | Agent was not runnable yet. B1 does not use it; B2 and B3 run the identical version | team |
| 16 Dec | Opus effort `high` for B2 and B3 (B2 was `medium`) | Only difference between B2 and B3 should be the model choice per task | team |
| 16 Dec | Models: B2 = Fable 5.2 (effort high) for every step. B3 = Fable 5.2 plans, Opus 5.5 writes code, Haiku 5.5 summarises and searches. Plan and code are now two separate calls in both | Same strongest model in both; B3 aims at efficiency vs B2. Fable plans: planning decides the approach and is the hardest step. Opus codes: the changes are small (config.yaml, model.py). Haiku summarises and searches: cheap and good enough for that | team |
| 16 Dec | Cost cap 50 $ per variant, 110 $ in total (was 25 / 100) | Fable costs 2x Opus. Total has 10 $ room because the cap is checked before each call and can overshoot by one call | team |
| 16 Dec | Note for the report: during the tries each config is trained once (seed 0) and scored on only 20 val images, so differences of ~0.002 mIoU are mostly chance. Therefore the best config of each variant is retrained with seeds 0, 1, 2 at the end, reported as mean ± std, then scored once on the test images. Also compare B1/B2/B3 by how many tries were kept and by how much they gained: B0 is already solid (val mIoU 0.859), the room is mainly martensite (IoU 0.79) | Fair, honest comparison | team |
| 16 Dec | Keep 144 training images (171 Zenodo pairs − 20 val − 7 test) instead of the brief's 143 | The brief says 170 pairs but Zenodo has 171; no official list and the organiser could not be asked, so no image is dropped | Arthur |
| 16 Dec | Test set sealed: SHA-256 of the 14 test files in `test_set.sha256`, checked by `scripts/seal_test_set.py` together with the test-use log | Proves the test set was never changed and each final run was evaluated on it only once | Arthur |
