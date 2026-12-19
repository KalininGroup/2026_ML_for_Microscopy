# Reading the research archive

Use [the reproduction guide](REPRODUCE.md) to check the calculations. Start with the [working example](cooling/DEMO.md) or open `index.html` in an extracted copy. These tools use saved data. None can operate a microscope.

The [root inventory](SHA256SUMS) covers the files distributed here. The two-page [paper](article/Thermal-Drift-paper.pdf) and the [optional supplement](supplement/supplement.pdf) each have a separate inventory. Run `python3 -IB verify.py --files-only` in an unedited copy.

The historical study digests refer to the original experiment directories. They are preserved so that the scientific records can be checked against the original commitments. Those directories also contained local run permissions, supervisors, resource limits and execution logs. This copy excludes local launchers and receipts and omits some computer-specific instructions from the protocol text. The [path ledger](archived-paths.json) gives the original SHA-256 and either the public SHA-256 or a null value for an omitted file. Public audit readers recognize these exceptions by exact path and digest. The experimental outcomes, decision thresholds, source tables and method comparisons are unchanged.

Earlier code and records in `evidence/` are historical excerpts. References to private runs, one-use guards and local clocks describe the original conditions. Use the portable replay commands instead of trying to launch those historical workers.

The [data notices](THIRD-PARTY-NOTICES.md) explain the two external measurement sources. Neither establishes the simulated cooling result on a physical microscope. See [contributions](CREDITS.md) for the acknowledgment and pending author review.
