# Curvature error bars

T = 0.07327 (sqrt T = 0.2707) from 23 placed standard-benchmark tomograms.


- hard: no reliable > 4 nm: FAIL
- standard: <= 1 correct reliable demoted: PASS
- IsoNet: no reliable demoted: FAIL
- coverage of the 90% bar: standard (20, 23), harder (16, 22)
- labels after the check: {'isonet': {'reliable': 4, 'uncertain': 9, 'unreliable': 1}, 'raw': {'reliable': 4, 'uncertain': 8, 'unreliable': 2}, 'deconv': {'reliable': 3, 'uncertain': 10, 'unreliable': 1}, 'standard': {'reliable': 22, 'uncertain': 1, 'unreliable': 29}, 'hard': {'reliable': 20, 'uncertain': 2, 'unreliable': 2}}
- **NOT ADOPTABLE**


## Standard benchmark

| tomogram | label | after check | 90% error bar (nm) | true error (nm) |
|---|---|---|---|---|
| bench_c25_00 | reliable | reliable | 3.0 | 0.5 |
| bench_c25_01 | reliable | reliable | 2.9 | 1.2 |
| bench_c25_02 | reliable | reliable | 3.2 | 1.4 |
| bench_c25_03 | unreliable | unreliable | 6.3 | 235.8 |
| bench_c25_04 | uncertain | uncertain | 3.6 | 1.6 |
| bench_c25_05 | reliable | reliable | 2.5 | 0.7 |
| bench_c25_06 | reliable | reliable | 3.0 | 2.2 |
| bench_c25_07 | reliable | reliable | 2.5 | 0.8 |
| bench_c35_00 | reliable | reliable | 1.9 | 0.8 |
| bench_c35_01 | reliable | reliable | 2.4 | 1.1 |
| bench_c35_02 | reliable | reliable | 3.8 | 0.9 |
| bench_c35_03 | reliable | reliable | 1.9 | 1.9 |
| bench_c35_04 | reliable | reliable | 1.2 | 1.2 |
| bench_c35_05 | reliable | reliable | 2.5 | 0.5 |
| bench_c35_06 | reliable | reliable | 1.9 | 2.3 |
| bench_c35_07 | reliable | reliable | 3.0 | 0.5 |
| bench_c45_00 | reliable | reliable | 3.9 | 0.5 |
| bench_c45_01 | reliable | reliable | 2.0 | 0.8 |
| bench_c45_02 | reliable | reliable | 2.1 | 2.1 |
| bench_c45_03 | reliable | reliable | 3.2 | 0.9 |
| bench_c45_04 | reliable | reliable | 2.4 | 0.6 |
| bench_c45_05 | reliable | reliable | 3.1 | 0.8 |
| bench_c45_06 | reliable | reliable | 2.6 | 0.4 |
| bench_c45_07 | reliable | reliable | 2.1 | 0.4 |
| ull_mirror_001 | unreliable | unreliable | inf | None |
| ull_mirror_002 | unreliable | unreliable | inf | None |
| ull_mirror_003 | unreliable | unreliable | 14.1 | None |
| ull_mirror_004 | unreliable | unreliable | inf | None |
| ull_mirror_005 | unreliable | unreliable | 12.0 | None |
| ull_mirror_006 | unreliable | unreliable | 4.8 | None |
| ull_mirror_007 | unreliable | unreliable | 10.4 | None |
| ull_mirror_008 | unreliable | unreliable | inf | None |
| ull_mirror_009 | unreliable | unreliable | 6.2 | None |
| ull_mirror_010 | unreliable | unreliable | 14.5 | None |
| ull_mirror_011 | unreliable | unreliable | 12.6 | None |
| ull_mirror_012 | unreliable | unreliable | 16.7 | None |
| ull_mirror_013 | unreliable | unreliable | inf | None |
| ull_mirror_015 | unreliable | unreliable | 6.2 | None |
| null_rot90_001 | unreliable | unreliable | 9.5 | None |
| null_rot90_002 | unreliable | unreliable | inf | None |
| null_rot90_003 | unreliable | unreliable | 14.2 | None |
| null_rot90_004 | unreliable | unreliable | 15.5 | None |
| null_rot90_005 | unreliable | unreliable | inf | None |
| null_rot90_006 | unreliable | unreliable | 8.8 | None |
| null_rot90_007 | unreliable | unreliable | 7.4 | None |
| null_rot90_008 | unreliable | unreliable | 17.2 | None |
| null_rot90_009 | unreliable | unreliable | 10.7 | None |
| null_rot90_010 | unreliable | unreliable | inf | None |
| null_rot90_011 | unreliable | unreliable | inf | None |
| null_rot90_012 | unreliable | unreliable | 3.5 | None |
| null_rot90_013 | unreliable | unreliable | 5.9 | None |
| null_rot90_015 | unreliable | unreliable | inf | None |

## Harder benchmark

| tomogram | label | after check | 90% error bar (nm) | true error (nm) |
|---|---|---|---|---|
| hard_c25_00 | reliable | reliable | 1.8 | 1.8 |
| hard_c25_01 | reliable | reliable | 3.4 | 2.9 |
| hard_c25_02 | reliable | uncertain | 4.4 | 1.5 |
| hard_c25_03 | reliable | reliable | 2.7 | 1.3 |
| hard_c25_04 | reliable | reliable | 2.4 | 3.1 |
| hard_c25_05 | reliable | reliable | 3.1 | 1.4 |
| hard_c25_06 | unreliable | unreliable | 9.6 | 548.7 |
| hard_c25_07 | reliable | reliable | 2.7 | 1.8 |
| hard_c35_00 | reliable | reliable | 2.1 | 1.0 |
| hard_c35_01 | reliable | reliable | 2.0 | 1.7 |
| hard_c35_02 | uncertain | uncertain | 1.9 | 6.3 |
| hard_c35_03 | reliable | reliable | 2.1 | 5.8 |
| hard_c35_04 | reliable | reliable | 2.1 | 2.1 |
| hard_c35_05 | reliable | reliable | 1.6 | 3.1 |
| hard_c35_06 | reliable | reliable | 1.4 | 4.1 |
| hard_c35_07 | reliable | reliable | 2.5 | 0.9 |
| hard_c45_00 | reliable | reliable | 2.3 | 1.0 |
| hard_c45_01 | reliable | reliable | 2.5 | 2.5 |
| hard_c45_02 | reliable | reliable | 3.3 | 2.0 |
| hard_c45_03 | reliable | reliable | 1.7 | 0.9 |
| hard_c45_04 | reliable | reliable | 3.8 | 1.3 |
| hard_c45_05 | reliable | reliable | 2.5 | 0.8 |
| hard_c45_06 | unreliable | unreliable | 9.8 | 64.7 |
| hard_c45_07 | reliable | reliable | 1.4 | 1.2 |

## Real: isonet

| tomogram | label | after check | 90% error bar (nm) | vs reference (nm) |
|---|---|---|---|---|
| _001_11__00Apx | reliable | reliable | 3.1 | 1.3 |
| _002_11__00Apx | uncertain | uncertain | 5.5 | 0.8 |
| _003_11__00Apx | reliable | uncertain | 5.0 | 0.2 |
| _004_11__00Apx | reliable | reliable | 3.9 | 0.2 |
| _005_11__00Apx | uncertain | uncertain | 7.9 | 0.3 |
| _006_11__00Apx | uncertain | uncertain | 3.4 | 7.9 |
| _007_11__00Apx | reliable | reliable | 1.8 | 0.1 |
| _008_11__00Apx | unreliable | unreliable | 3.1 | 5.8 |
| _009_11__00Apx | reliable | uncertain | 5.2 | 0.4 |
| _010_11__00Apx | uncertain | uncertain | 10.7 | 3.1 |
| _011_11__00Apx | reliable | uncertain | 8.0 | 0.1 |
| _012_11__00Apx | reliable | uncertain | 6.0 | 0.1 |
| _013_11__00Apx | reliable | uncertain | 8.1 | 0.1 |
| _015_11__00Apx | reliable | reliable | 2.0 | 0.9 |

## Real: raw

| tomogram | label | after check | 90% error bar (nm) | vs reference (nm) |
|---|---|---|---|---|
| _001_11__00Apx | reliable | reliable | 2.7 | 1.3 |
| _002_11__00Apx | uncertain | uncertain | 5.5 | 0.8 |
| _003_11__00Apx | reliable | uncertain | 5.1 | 0.2 |
| _004_11__00Apx | reliable | reliable | 3.6 | 0.7 |
| _005_11__00Apx | reliable | uncertain | 7.5 | 5.1 |
| _006_11__00Apx | unreliable | unreliable | 3.7 | 5.8 |
| _007_11__00Apx | reliable | reliable | 1.9 | 0.3 |
| _008_11__00Apx | unreliable | unreliable | 3.1 | 5.5 |
| _009_11__00Apx | reliable | uncertain | 5.0 | 0.4 |
| _010_11__00Apx | reliable | uncertain | inf | 8.5 |
| _011_11__00Apx | reliable | uncertain | 7.6 | 1.5 |
| _012_11__00Apx | reliable | uncertain | 5.9 | 0.3 |
| _013_11__00Apx | reliable | uncertain | 7.8 | 1.0 |
| _015_11__00Apx | reliable | reliable | 2.0 | 1.6 |

## Real: deconv

| tomogram | label | after check | 90% error bar (nm) | vs reference (nm) |
|---|---|---|---|---|
| _001_11__00Apx | reliable | reliable | 2.7 | 1.3 |
| _002_11__00Apx | reliable | uncertain | 4.5 | 7.3 |
| _003_11__00Apx | reliable | uncertain | 4.9 | 0.3 |
| _004_11__00Apx | reliable | reliable | 3.5 | 0.9 |
| _005_11__00Apx | reliable | uncertain | 6.0 | 10.7 |
| _006_11__00Apx | uncertain | uncertain | 2.5 | 8.0 |
| _007_11__00Apx | uncertain | uncertain | 2.6 | 0.9 |
| _008_11__00Apx | unreliable | unreliable | 3.4 | 6.1 |
| _009_11__00Apx | reliable | uncertain | 4.8 | 1.4 |
| _010_11__00Apx | uncertain | uncertain | 8.5 | 2.3 |
| _011_11__00Apx | reliable | uncertain | 6.9 | 1.7 |
| _012_11__00Apx | reliable | uncertain | 5.1 | 0.8 |
| _013_11__00Apx | reliable | uncertain | 7.6 | 1.6 |
| _015_11__00Apx | reliable | reliable | 2.0 | 1.4 |
