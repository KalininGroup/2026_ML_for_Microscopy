# TwoDepth transfer | Offline replay

**The frozen two-height work certificate transferred to a transverse field geometry.** In five synthetic fields both schedules made four correct calls and one justified abstention, with zero incorrect calls, missed positives or gate failures in the measured sessions. The new transverse cases U and V had independently verified near and far maxima. W had a strong maximum between the bands. Both decoders withheld on W.

The original procedure failed before any simulator reset because the HDF5 description lacked a required word. The table description was corrected under a separately recorded amendment. Every numerical input, parameter, schedule and scoring rule was preserved. The first attempt remains a failed initialization in this packet.

## Replay

From this directory use CPython 3.11+ with assertions enabled. The following commands require only the standard library.

```sh
python3 -BIS verify_opening.py && python3 -BIS replay_transfer.py && python3 -BIS forcecheck.py
```

The first check compares the failed and measured attempts, including their complete input manifests. The second checks all 5,796 frozen inverse penalty rows, 270 ordinary records including ten resets, acquisition rules, truth envelopes and costs. The last independently integrates the force and energy of the full three-dimensional gradient field. Expect `Verified. Joint success True` for the continuation.

| Case | Ideal 4 Å mirror difference, mHz | All true maximizers, Å | Decision by both | Two-height floor, µeV | Five-height floor, µeV |
|---|---:|---:|---|---:|---:|
| X | 0 | 3.7115–3.7140 | Near | 27.386656 | 31.113663 |
| Y | 0 | 4.3980–4.4010 | Far | 13.089186 | 15.509258 |
| U | +9.154 | 3.7175–3.7200 | Near | 20.027859 | 23.701466 |
| V | −16.852 | 4.4150–4.4185 | Far | 15.825427 | 20.100508 |
| W | +1012.952 | 4.0590–4.0605 | Withhold | — | — |

The floor bounds the work at an in-band witness above every outside depth after the complete inverse uncertainty debit. Only X and Y have identical full nominal images by construction. The 4 Å image is analytic. It was never sampled. The other three fields replace one longitudinal harmonic by an independently weighted perpendicular wave. The lateral gradient cross product vanishes while the vertical product survives. U and V are deliberately near balance, with different nonzero plane signals. W is a genuine between-band maximum with an independently proved gap above the two outside regions of at least 126.087 µeV. The decoder can abstain but cannot issue a middle-band certificate.

## Cost, margin and boundary

| Schedule | Retained drives per field | Paid commands per field | Simulated seconds per field including HOME | Five-field worker wall seconds |
|---|---:|---:|---:|---:|
| Two | 4 | 20 | 5.70 | 16.511993833 |
| Five | 10 | 32 | 10.02 | 20.767316955 |

The short route saves 43.11% in paid simulator time. Both together cost 78.60 simulated seconds. Worker wall times include startup, setup, return to HOME, writing and ordinary decoding. Shared preparation and grading bring the measured batch to 43.369629780 wall seconds. Including the failed initialization gives 69.539959543 seconds of batch wall time. The full UTC span including the intervention was 156.522170 seconds. No physical timing claim follows.

**The five-height schedule retains more margin.** The applied inverse radius is ±21 mHz per differential. The largest two-height mismatch with the ideal calculation was 3.598 µHz. No extra noise was injected. An exact post-score check, `python3 -BIS report_radius.py`, tests how far the reported vector could move after admission while preserving a strict call with the same uncertainty charges. For each passing row its slack divided by its coefficient one-norm gives the distance to equality, in Hz after gain conversion. The smallest such distances were 15.957257 mHz for two heights and 48.684600 mHz for five. A common −20 mHz downstream shift on both V inputs makes the short decoder abstain. All four long calls survive arbitrary ±20 mHz shifts. This distinction concerns decision retention. It does not relax the receiver gate or represent a measured instrument noise level.

## Integrity and scope

The original lock at 20:30:21 UTC on 17 December 2026 fixed the draw key and twelve byte-identical R1 components before numerical generation. A private remote copy was recorded at 20:30:45 UTC. The aborted batch automatically computed its truth file after sealing ten empty raw histories. No truth or measurement values were inspected to make the correction. The amended lock was recorded remotely at 20:32:35 UTC before the first measured batch at 20:32:45 UTC. Both histories and locks are deposited. Remote times require separate metadata verification. See `AMENDMENT.md`, `PROTOCOL.md`, `INVERSE.md` and `records/`.

These are five designed synthetic strata from four parameter blocks. They do not estimate prevalence, establish real transfer or prove that two heights are optimal among all acquisition policies. The peak is that of the chord minus energy difference weighted by the finite-amplitude FM tip kernel over 3.50–4.70 Å, under the specified signed curvature class and shared calibration assumptions.

For optional table regeneration use `python3 -B verify_tables.py`. A fresh independent native replay uses `python3 -B acquire_transfer.py /path/to/authorized-release.zip ../new-records` followed by `python3 -BIS replay_transfer.py ../new-records`. It requires the exact TipVoxel 1.1.0 archive pinned in LOCK.json. Recorded versions are CPython 3.12.14, NumPy 2.3.5, h5py 3.15.1, SciPy 1.17.0 and Matplotlib 3.10.8. Exact array hashes can be platform-dependent. The archive includes no vendor code, external data.
