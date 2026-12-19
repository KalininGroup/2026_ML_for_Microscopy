# 1.24 · Independent synthetic identity test

Paired tracking tests whether the same column finds both readings and keeps its identity across a movie.

**No method passed all three gates.** The planned three-way vote reached 0.95304. Geometry plus drift was the strongest two-method comparison. It avoided 118 false claims at the cost of 29 more missed pairs compared with the prior tracker. It recovered 30 of 33 gap events, compared with 32 for the prior.
Highest observed pair F1 was 0.95979 for geometry+drift. The prior tracker scored 0.94727. The primary target was 0.981. A separate tenfold reduction in error would require 0.99473.

## Ranked movies

The test pools complete pairs from 50 movies in 38 independent groups. One reported repeat still costs a claim. The gates require F1 of at least 0.981, at least 95% of motion events retained, and fewer than 5% of substitutions joined.

| Method | Pair F1 [95%] | Change vs prior [95%] | Motion kept | False joins | Coverage | Abstained | Gaps recovered | Blank claims |
|---|---|---|---:|---:|---:|---:|---:|---:|
| tracking | 0.94727 [0.9180, 0.9685] | +0.00000 [0.0000, 0.0000] | 42/42 | 3/42 | 98.5% | 1.5% | 32/33 | 3 |
| discovery | 0.85737 [0.8150, 0.9121] | -0.08991 [-0.1412, -0.0237] | 42/42 | 42/42 | 85.5% | 14.5% | 32/33 | 0 |
| drift | 0.95215 [0.9242, 0.9727] | +0.00488 [-0.0043, 0.0134] | 42/42 | 3/42 | 98.8% | 1.2% | 30/33 | 3 |
| geometry | 0.94960 [0.9217, 0.9697] | +0.00233 [-0.0054, 0.0116] | 42/42 | 2/42 | 98.8% | 1.2% | 33/33 | 0 |
| fingerprint | 0.93623 [0.9020, 0.9622] | -0.01104 [-0.0222, -0.0024] | 42/42 | 3/42 | 97.1% | 2.9% | 29/33 | 3 |
| geometry+drift | 0.95979 [0.9342, 0.9777] | +0.01252 [0.0046, 0.0216] | 42/42 | 2/42 | 98.4% | 1.6% | 30/33 | 0 |
| geometry+fingerprint | 0.94871 [0.9185, 0.9708] | +0.00143 [-0.0049, 0.0072] | 42/42 | 2/42 | 97.0% | 3.0% | 28/33 | 0 |
| drift+fingerprint | 0.95117 [0.9218, 0.9724] | +0.00390 [-0.0042, 0.0108] | 42/42 | 2/42 | 97.0% | 3.0% | 26/33 | 3 |
| geometry+drift+fingerprint | 0.95304 [0.9246, 0.9738] | +0.00577 [-0.0025, 0.0151] | 42/42 | 2/42 | 98.5% | 1.5% | 32/33 | 3 |

## Integration

The highest score is a descriptive comparison across methods, with no change to the predeclared integration rule. geometry+drift made 183 false claims and missed 78 pairs, versus 301 and 49 for the prior. Its false join rate was 4.76% with a group resampling interval of [0.0000, 0.1818] on a 0 to 1 scale. The point estimate alone offers little assurance that the true rate stays below 5%.

The predeclared vote used geometry+drift+fingerprint. It scored 0.95304, a change of +0.00090 against the strongest new single component (drift). It made 3409 claims, including 107 partials. It earned 3146/3193 hits. Of 47 missed pairs, 20 lacked a correct complete local match and 27 were lost under the whole-movie assignment. The largest total error count came from replace movies (100 false positives, 38 misses).

Each plus sign denotes a vote over the listed components. The anchor has the highest summed agreement with its peers. It emits a position only with aligned support from another component. The same rule applies to every subset.

Every expected handoff and prediction completed.

## Opposite sweep check

A shared site must appear under a common column in both acquisition directions. The special two-argument call is scored separately on the same eight movies.

| Method | Pair F1 | Common sites linked |
|---|---:|---:|
| tracking | 1.00000 | 17/17 |
| discovery | 0.98242 | 17/17 |
| drift | 1.00000 | 17/17 |
| geometry | 0.99595 | 17/17 |
| geometry_sweeps | 0.94929 | 15/17 |
| fingerprint | 1.00000 | 17/17 |
| geometry+drift | 1.00000 | 17/17 |
| geometry+fingerprint | 1.00000 | 17/17 |
| drift+fingerprint | 1.00000 | 17/17 |
| geometry+drift+fingerprint | 1.00000 | 17/17 |

Separate sweep input changed geometry F1 by -0.04666 [-0.1464, 0.0000] on these eight movies.

## Identical pixels, incompatible labels

The same saved outputs were scored twice. Both readings of truth are excluded from ranking.

| Method | F1 as motion | F1 as substitution | Substitutions joined |
|---|---:|---:|---:|
| tracking | 0.50000 | 1.00000 | 0/4 |
| discovery | 1.00000 | 0.50000 | 4/4 |
| drift | 0.50000 | 1.00000 | 0/4 |
| geometry | 0.50000 | 1.00000 | 0/4 |
| fingerprint | 0.50000 | 1.00000 | 0/4 |
| geometry+drift | 0.50000 | 1.00000 | 0/4 |
| geometry+fingerprint | 0.50000 | 1.00000 | 0/4 |
| drift+fingerprint | 0.50000 | 1.00000 | 0/4 |
| geometry+drift+fingerprint | 0.50000 | 1.00000 | 0/4 |

## Scope and audit

Changing only the identity labels changes what counts as correct. Synthetic continuity and repeat agreement cannot establish physical identity. The simulated cues and artifact frequencies are design choices. A transient coherent artifact can resemble a real site. Results do not estimate competition performance.

Intervals resample whole groups 10,000 times, preserving motion and substitution twins. They describe this suite. False joins use all old sites as the denominator, so heavy abstention can reduce the rate. Check coverage and retention alongside it.

Each movie ran in a fresh sandbox with one math thread. An independent exact subset search checked global hit totals from saved predictions along with partials and event counts. Hillclimb verified each scored set. Repeating the baseline score three times tests the saved-output verifier only.

Only the private validation directory on the mini contains replay.sh and report.sha256. From that directory use `bash replay.sh --saved` for an independent rescore or `bash replay.sh --rerun` for fresh inference from the frozen copies. Replays write to a new private directory. Run `shasum -a 256 -c report.sha256` here to check the published files. The private fixture set is required for replay and stays on the mini.

In this repository, run `python3 verify_tables.py` here with NumPy and SciPy. It reconstructs the totals and group intervals using only anonymized movie counts. Checking individual coordinate matches requires the private replay.

See aggregate.csv for pooled counts, breakdown.csv for stress families, intervals.csv for uncertainty, opposite.csv for common sites, identical.csv for controls, movies.csv for anonymized counts, audit.csv for timings and checks, and sources.csv for verified input hashes.
