# 1.19 · Check the two reported lengths

The saved weak-contrast arc measures 102.1 nm. The crop-edge closure measures 971.4 nm.

## Check the saved result

From the repository root with Python 3.10 or later, run

```sh
python3 -B tools/reproduce.py 1.19 --details
```

## Calculation

The two rows in [evidence.csv](evidence.csv) are in that order. Multiply each recorded arc length in pixels by 2.128151512145996 nm per pixel. Round once to one decimal place. The command above performs this conversion using only the supplied numbers.

## Verification scope

Only the reporting arithmetic is covered. The measurements do not identify two physical ends or establish a break count.
