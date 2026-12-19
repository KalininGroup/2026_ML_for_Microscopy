# Frozen set for the HELD-OUT evaluation (proposed 2026-12-16; NOT executed: the coordinator's OK is missing)
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers and rules are unchanged.
- Methods, in a single pass: constant (training mean, printed by the bench), B bse_low (PRIMARY), B bse_high (secondary, 25x).
- The three results are published, however they come out. Repeat only if there is an execution failure, and noting it down.
- Policy: no gate (none beat chance). accept=True fixed and risk reported; the rate of wrong stops is reported (tolerance 5 pp).
  Stated explicitly: the risk does not rank regions; with ~14 pp of error, a strict rule by tolerance would always abstain.
- DECLARE: the held-out evaluation is NOT virgin. The internal bench rotated the 3 specimens, so their labels already influenced the choice of B
  and the lessons. It is a non-independent confirmation. Effective n = 3, without significance tests.
- Commands:
  EXTRA=0 .venvs/sem319/bin/python benchmark/harness.py benchmark/candidates/claude_code_r2.py --salida benchmark/results/externo_B_baja
  EXTRA=0 VISTA=bse_high .venvs/sem319/bin/python benchmark/harness.py benchmark/candidates/claude_code_r2.py --salida benchmark/results/externo_B_alta
- sha256 fingerprints at the moment of freezing:
  7723b0c20ffb2e1ad17df6774656d364c2187d599983026c0790184c35bb60ee  benchmark/candidates/claude_code_r2.py
  c6e3cc6db1e13737c5baae6647ccbd5be7ae8a75ee668768b5001ca59c962053  benchmark/harness.py

## Added 2026-12-16 (before running the held-out evaluation): MiMo's secondary
- `candidates/mimo_nosup_v2.py` (GMM per image; B's random forest only chooses the cluster), seed 12345, cost 1x.
- It gets in by the criterion of PROTOCOL-MIMO.md, BARELY: internal 12.01 (seeds 1-4: 12.02 to 12.22). It beats B in Q980_9h (6.2 vs 15.4)
  and in Q980_0h only by 0.11 with seed 12345 (with the other 4 seeds it loses). In AsCast it is worse (19.4 vs 16.0).
- Warnings: correlation within AsCast and 9h negative (-0.4): it looks like a change of level, not a better reading of the region; and it was chosen among several variants.
- B bse_low remains the PRIMARY.
- Command: .venvs/sem319/bin/python benchmark/harness.py benchmark/candidates/mimo_nosup_v2.py --salida benchmark/results/externo_mimo_nosup
- sha256: 10562c6db23762d2fcc9e4bbe4b95ea0a5084d7ed241ae69f201d4a6dd191bb1

## Written protocol (preregistration) of the per-specimen average (written BEFORE running the held-out evaluation; the coordinator gave the OK)
- Rule: for each held-out specimen, the fraction of its 4 regions is replaced by the mean of the 4 predictions (without labels).
  It assumes knowing that the 4 images are from the same specimen. It is computed from filas.csv of the held-out evaluation, without running anything else.
- It is applied to the MiMo candidate and, as a control, to B bse_low.
- Origin: POST-HOC observation on the internal bench (MiMo 12.01 -> 7.18; B 13.96 -> 14.02).
- It holds only if MiMo-average is < 14.26 (held-out constant), < MiMo per region and improves on B-average by >= 2 pp.
- Failure criterion for MiMo per region: MAE > 14.26 = does not transfer. Effective n = 3.

## Executed on 2026-12-16 ~00:55, each run once. Results: HELD-OUT-RESULTS.md
