# Scoring record

The original [lock](record.json) captures the matched-mask protocol and the first scorer. During scoring the shared metrics routine required a stopping field that these paths did not use. I set that unused field to zero. I also converted NumPy scalars for JSON serialization and changed the intermediate filename suffix to draws.json. The corrected research scorer had SHA-256 `2c04a90e215d496aa93c2cdad8dc41ee89242ae0fafbcb684bc8d8636a2c2171`.

The movements, masks, split, eligibility, weights and decision rule stayed fixed. The [portable scorer](../../code/scored.py) omits the private launcher. Run `python -I -B control_test.py` from the extracted root to regenerate the comparisons in a temporary directory. The [independent summary](../../results/agreement/independent.json) records the separate count of accepted and adverse steps. The [primary decision](../../results/agreement/decision.json) includes individual checks.
