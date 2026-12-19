# A1 • stats-tests • 6c0dfbdde8084de99ddfed24bec7818b

Validate paired intervals and selection ties, repeat the method checks.

- Owner A1 on agent/a1, started 2026-12-17T07:38:01.015716+00:00.
- Revision `ada7f7e14877e7bae40707b1f92c5716b900f20f`.
- Dataset `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`, cascade-v1.
- Lock SHA-256 `49076b577022edcd26ab0c19927475c5fa533cfce9039e9b3201ef892fd1b7c9`.
- Analytic fixtures and theory only.
- See [plan](PLAN.md) and [design](DESIGN.md). Applicable seeds are A1 31, official 0, injections 3101 and paired resampling 3102. Checks use their committed fixtures.
- complete, exit 0. Wall 8.3080 s of 90 s cap, CPU 8.3530 s, peak process RSS 611508 KiB, monitored folders 624 → 636 KiB. CPUs 0 and 12, single-thread libraries.
- Preceded by [9df86a27977b45a38850a6df5d552a2b](9df86a27977b45a38850a6df5d552a2b.md).

```bash
.venv/bin/python notes/a1/job.py stats-tests 90 'Validate paired intervals and selection ties, repeat the method checks' 'Analytic fixtures and theory only' -m unittest discover -s approaches/a1/tests -v
```

## Interpretation and limits

Nine tests passed including paired resampling and shrinkage/extension tie rules. No additional measurements. Proceed to the training comparison.

No missing or excluded observations. Level metrics apply only to scored populations. No change to the registered selection or stopping rules.

## Local evidence

Files under `scratch/a1/6c0dfbdde8084de99ddfed24bec7818b/`. The plan was created before launching the command. See [the report](REPORT.md) for population-specific metrics and follow-up.

| File | SHA-256 |
|---|---|
| `console.txt` | c2b97132068633dc2fea7cee7d195752a3bc78aa9d5f0ed8b54a3ca4d18f1368 |
| `plan.json` | 0d891a3ec44588b52029fd63f79ee5e8e33f294ebfedb138a8ac0887568d6da6 |
| `record.json` | f627f57d1ce695cd99c3fe7ef192e0e7024d1cb3abb42fb5dd0dcccbd04d8488 |
