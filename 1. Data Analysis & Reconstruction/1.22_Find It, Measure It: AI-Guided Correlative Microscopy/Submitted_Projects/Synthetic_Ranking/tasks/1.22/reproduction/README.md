# 1.22 · Synthetic ranking controls

Run the following command at the repository root with Python 3.10 or later.

    python3 -IB tasks/1.22/reproduction/replay.py

This checks two synthetic comparisons from the [public results](../RESULTS.md). No measured fields, private inputs or real sample results enter this pack.

The mean regret difference is −0.000276 on the 12-field panel, with six candidate wins. The separate top-40 switch difference is −0.000878. Its reported interval includes zero.

A pass checks the published rounded differences and file digest. It cannot verify the underlying rankings or establish performance on instruments.
