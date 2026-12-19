# 1.9 (TEM-view challenge 3), part A: Thon-ring fit against known truth

Team: Vadim Pascua - UW Chemistry, Raftery Lab; Batool Mutawe - UW Applied Mathematics. Method: `align/thon.py`, the same Thon-ring fit our 3.8 TEM half uses (normalized log spectrum, sin² CTF model with fitted amplitude-contrast phase, defocus grid plus per-sector astigmatism start, Nelder-Mead). Script: `align/exp32_ctf19.py`, output `align/results/exp32_ctf19.txt`.

`predictions.csv`: part A, all 60 cases. Part B (diffraction) is not attempted.

## Checked against truth first

The cases come without truth, so we made 40 of our own on the twin with the same settings (200 kV, Cs 1.2 mm, 224 px at 0.893 Å, gold on carbon, defocus -150 to -20 nm, A1 0-40 nm, random axis and specimen area), at the four doses, and scored both fitters with the organizers' `case_score`:

| Dose (e/px) | 50 | 200 | 1000 | noise-free | all |
|---|---|---|---|---|---|
| Ours | 94.6 | 96.3 | 86.8 | 88.1 | **91.5** |
| Reference (`fit_ctf_image`) | 84.1 | 65.2 | 84.8 | 66.7 | 75.2 |
| Cases scoring 0, ours / reference | 0 / 1 | 0 / 3 | 1 / 1 | 1 / 2 | 2 / 7 |

- **The reference's bias:** it reads 0.9-1.5 nm too far underfocus on 31 of the 33 cases where it finds the right basin (median -1.1 nm). Ours: -1.1 to +0.7 nm, centered near 0.
- **Where the reference fails:** wrong defocus basin, off by 9 to 146 nm, on 7 cases at every dose, two of them noise-free.
- **Where ours fails:** near focus with large astigmatism (true -23 nm with A1 27 nm, -31 nm with A1 23 nm): too few rings for the defocus grid to find the basin.
- **Small astigmatism:** with A1 near 1 nm the axis is undefined and both fitters lose a few points on the magnitude.

On the 60 real cases the two fitters differ by a median of +0.46 nm (ours less underfocused), the same direction and size as the bias above, and by more than 5 nm on 6 cases: the basin failures.
