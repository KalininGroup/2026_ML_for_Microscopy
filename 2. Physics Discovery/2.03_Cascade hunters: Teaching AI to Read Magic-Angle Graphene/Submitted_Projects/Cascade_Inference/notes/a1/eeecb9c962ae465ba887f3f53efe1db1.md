# A1 • pilot • eeecb9c962ae465ba887f3f53efe1db1

All-template scores agree with direct Pearson and 240-map cost is feasible.

- Owner A1 on agent/a1, started 2026-12-17T07:33:52.861811+00:00.
- Revision `975604d6e18518ed0cb6b448aff00eb033a5ad0b`.
- Dataset `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`, cascade-v1.
- Lock SHA-256 `49076b577022edcd26ab0c19927475c5fa533cfce9039e9b3201ef892fd1b7c9`.
- Engineering only, training 0-11, all ARMS in lab.py.
- See [plan](PLAN.md) and [design](DESIGN.md). Applicable seeds are A1 31, official 0, injections 3101 and paired resampling 3102. Checks use their committed fixtures.
- complete, exit 0. Wall 84.1193 s of 245 s cap, CPU 84.1312 s, peak process RSS 813944 KiB, monitored folders 296 → 364 KiB. CPUs 0 and 12, single-thread libraries.
- Preceded by [3a6a460599904b8293201307f04df356](3a6a460599904b8293201307f04df356.md).

```bash
.venv/bin/python notes/a1/job.py pilot 245 'All-template scores agree with direct Pearson and 240-map cost is feasible' 'Engineering only, training 0-11, all ARMS in lab.py' -m approaches.a1.lab
```

## Interpretation and limits

All arms met the timing screen. Maximum score discrepancy was 6.66 × 10⁻¹⁶ across 11,352 fitted correlations. Reverse-order affine and joint checks agreed. The timing table in REPORT.md is an engineering projection from 12 maps. All extensions proceed.

No missing or excluded observations. Level metrics apply only to scored populations. No change to the registered selection or stopping rules.

## Local evidence

Files under `scratch/a1/eeecb9c962ae465ba887f3f53efe1db1/`. The plan was created before launching the command. See [the report](REPORT.md) for population-specific metrics and follow-up.

| File | SHA-256 |
|---|---|
| `affine.json` | bffbec6400ca9ba8675b263e85b68f776ba72137cfe1d2a4455e82526ede9df2 |
| `bias.json` | 9fa353f4677189ec48c2a2cad41b833ea495b4a5806c42b925828ca377235681 |
| `console.txt` | 0f82c6df8c6c99a967faa2d3e2ee468e05de500f9ac1fc63166f1eb37d68485b |
| `curve.json` | ba7982a5035979d3cb105d25e7b0f7fa00d2f24b3aa3b6d9c708c17102462536 |
| `interior.json` | fc5bf2e7254183e379ecfafcdc100f9dd573dc0b33b6b294b0f158e6b780f093 |
| `joint.json` | 22c512fcee784a3fffb0dfe86a11d9e3421f9cf51d8d0d7962b3c5cb1cddbf1b |
| `nominal.json` | c33c31e370013566b82c8f28463827daad7cc18090d2a226533977a25065c067 |
| `official.json` | 53488beb6e2f27d919de87d01e56e7672718393a8f24fcf6478daa0c333275c4 |
| `offset.json` | 83bb5c48cb355fb066241f8e6ab2b172d2ec365a72ba4e6a9bc5b82ff7560b57 |
| `pilot.json` | c09f158888b74e6c584729c44b97a69a19efa22a32a2ab3c8ea19c74d3586afd |
| `plan.json` | e82b4922679c38cb893d76e36413cc2797968aa6d3402f5b9bfa479267729fc3 |
| `reg1.json` | d4f68d81e173b2a6c518b3d2245a6095dbf9c2780948ab2f6ad936e8b43db728 |
| `reg2.json` | 3e8b476e319dfca6fb08c3d7447db405bcb4c554b54a0faff304ba6fb24ec2a8 |
| `reg3.json` | cb9b6aba0c80b20948d64f5100a6180f529bc33f93204ad10e2255d37c9d2c9b |
| `scale.json` | c366858251e06162ddb5b611af1a49d1073700240fb803086742f971ea088be5 |
| `tip.json` | 48b744b8c2df9519d7843afc6150427f3c76fb0a7c4ae4e348afccdffba59703 |
| `record.json` | 7cc63efeef1633a5f66834431b2795260580c61acfa0e5af73b7220f53c8be84 |
