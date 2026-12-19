# 3.20 · Check holography decisions

Across 96 simulated scenes the frozen rule returned 16 correct and zero wrong results using 1,024 pairs. The organizer starter returned 19 correct and zero wrong using 1,064. Always accepting the frozen frames gave 39 correct and 57 wrong.

## Check the saved result

From the repository root with Python 3.10 or later, run

```sh
python3 -B tools/reproduce.py 3.20 --details
```

## Run with inputs

Follow the [isolated setup](../../../REPRODUCIBILITY.md#isolated-setup) for this task first. Run the following in the copied reproduction folder.

Use Python 3.13, NumPy 2.5.5, pandas 3.1.2 and SciPy 1.18.1. Install the dependencies of the [organizer simulator](https://github.com/DL4EM/michack3-trustworthy-holography/tree/6fdbd786ccd36db7eb5dbd4d4bf4ab925c674e17) at that revision.

```sh
PYTHONPATH=/absolute/path/to/organizer/src python3 analysis/panel.py test results
```

Use the clean confirmation rows in `results/cases.csv` for this comparison. Match the fixed frame budgets by seed. The organizer starter uses its own stopping rule.

## Verification scope

The simulator regenerated the case table byte for byte. This check does not establish true phase in an experimental acquisition.
