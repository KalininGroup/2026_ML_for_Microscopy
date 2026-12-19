# TwoDepth | Recorded simulation

**Four ordinary frequency readings located the work maximum in the correct depth band in both conservative fields.** On the same new synthetic tables, a matched five-height schedule reached the same decisions with ten retained readings. The two-height schedule took 5.70 simulated seconds per field including HOME, down from 10.02. Both schedules were fixed before the runs.

## Replay the recorded sessions

From this directory with CPython 3.11 or later and assertions enabled, run

```sh
python3 -BIS replay.py
```

This uses only the standard library. It checks the local file hashes, all 104 commands and four resets, pose model, receiver admission, both continuous band tests, numerical bounds from all 5,796 rows of coefficients, and the recorded timing. The last line should read `Verified. Joint test PASS`. It checks consistency of the deposited records. The clock and archive hashes are recorded provenance, without independent time attestation.

| Field in this record | Depths | Retained drives | Paid commands | Simulated s | Recorded worker wall s | Certified band | Gap floor, µeV |
|---|---:|---:|---:|---:|---:|---|---:|
| A, σ = −1 | 2 | 4 | 20 | 5.70 | 3.691648033 | far | 19.403250 |
| A, σ = −1 | 5 | 10 | 32 | 10.02 | 4.685970345 | far | 21.115300 |
| B, σ = +1 | 2 | 4 | 20 | 5.70 | 3.536354258 | near | 32.763644 |
| B, σ = +1 | 5 | 10 | 32 | 10.02 | 4.616043520 | near | 35.470155 |

The gap floor measures how far the work at one fixed in-band witness exceeds **every** outside point, including cutpoints, after the uncertainty charges. The rule required strictly more than 1 µeV. There were zero incorrect decisions and zero abstentions. These are two constructed fields with known outcomes, each measured twice. They supply a controlled demonstration with no population estimate.

## What the measurements establish

The two analytic, conservative induced-dipole fields have exactly the same nominal equilibrium FM image on z = 4 Å. Neither route acquires this plane. On each ray at x = +4 and −4 Å, y = 0, the shorter route visits 4.1000000000 and 3.7473288486 Å in that order. Target minus mirror, sorted by increasing height, gave (−0.6889948515, +0.1549714046) Hz for A and (+0.6889948514, −0.1549714048) Hz for B.

Take the difference between the two energies weighted by the finite-amplitude FM tip kernel. Subtract it from its endpoint chord on [3.50, 4.70] Å. The certificate places **all maximizers** of this work contrast inside (3.50, 3.86) Å for B or (4.25, 4.70) Å for A. It does not identify absolute energy, a molecular component or a chemical species.

The decoder uses the same signed Laplace class for both arms. The registered curvature difference has rate support [0.8, 2.4] Å⁻¹ and total variation at most 115.532 meV/Å². Every retained pair carries a ±21 mHz interval, comprising 1 mHz for acquisition and another 20 mHz for sensitivity. The interval is a conditional allowance. No such noise was injected. The proof covers a common 0.396–0.404 Å amplitude and common ±0.005 Å offset, including conversion to the nominal aperture under the stated mode extension. The native simulations ran at 0.400 Å and zero offset. The post-forecast analytic check could only withhold. The largest measured pair discrepancy was below 4.681 µHz for two depths and 7.460 µHz for five. The terminal height gate follows the stated stage model. No stage diagnostic is used.

## Time and provenance

Each route pays 2.82 simulated seconds for two HOME holds, three parked XY changes, three park confirmations and two retractions. Each science visit adds 0.64 s settling and 0.08 s terminal dwell. This totals 171,000 vs 300,600 measured 30 kHz ticks, a 43.11% reduction. Commands fall by 37.5%. Guard reports are archived and excluded from the work inverse. An API reset has zero simulated duration. The API imposes no extra mechanical XY travel time.

Each worker wall time includes process startup, imports, archive verification, file opening, reset, every hold, return to HOME, closure, writing, ordinary decoding and process exit. The entire four-session batch through grading took 19.951530866 wall seconds, including 3.207197014 shared preparation, 16.530016156 in workers and 0.212114061 in separate grading, plus coordination. Offline design, this replay and packaging are separate. These wall observations are host-specific. No laboratory speed, adaptive advantage or global route optimality follows.

The run used an unmodified TipVoxel 1.1.0 API. The approved first-party receipt supplied the potential, instrument settings and original five-height plan. `LOCK.json` pins the receipt and runtime hashes. The shorter schedule uses 3.7473288486 Å. The original plan uses 3.747328848625 Å. We rebuilt the HDF5 tables and implemented new receiver checks and a common certificate. The historical verifier was available, but its qualified input intervals, raw records and original table generator were unavailable. The five-height numbers here are from the new matched control. The historical experiment remains separate.

The local lock dated 2026-12-17 19:47:37 UTC predates the batch, which started at 19:48:29 UTC. Its private remote copy was made after the run. The four ordinary decisions were hashed before the analytic receiver veto and truth checks. The file `records/decisions.json` gives both band scores and all admission results. See `PROTOCOL.md` and `BOUNDS.md` for the frozen criteria and derivation.

## Additional checks written after scoring

```sh
python3 -BIS audit.py
python3 -BIS sensitivity.py
```

The first script independently constructs the schedules, integrates the vertical force over each orbit at all 36 terminals including HOME, and checks every penalty numerically without importing the main code. The second proves a conditional sensitivity result for the same fixed weights. See `CHECKS.md` for its scope. Neither script changes an original score.

## Optional fresh acquisition

A new simulation requires a separately authorized local TipVoxel 1.1.0 release archive with SHA-256 `8ed003c884a837588a9dfd9669046c7f2769452b54ec5b08aa03853d8e57bd3a`. The recorded environment used CPython 3.12.14, NumPy 2.3.5, SciPy 1.17.0, h5py 3.15.1 and Matplotlib 3.10.8. From this directory, with an unused destination, run

```sh
python3 -B acquire.py /path/to/verified-release.zip ../new-records
python3 -BIS replay.py ../new-records
```

The first command regenerates and verifies the tables before opening any sessions. Exact float array hashes may depend on the numerical platform. A mismatch stops the acquisition. Keep the original lock intact. No vendor code, HDF5 payload, outside data or historical measurements are bundled.
