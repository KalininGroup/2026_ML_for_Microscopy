# Titan column reverse engineering, level 1 (MIC Hackathon 3, challenge 2.4)

A model-based solver for challenge 2.4 (Titan column, L1, the projection system). It drives the hidden column
through the free-lens-control calls, measures three image quantities per setting, and fits the 18 hidden
parameters with a ray model built from the public design.

Team: Sakibul Islam Sazzad (solo student team), University of Central Florida, Electrical and Computer Engineering.

## What is hidden at L1

The diffraction, intermediate, projector 1 and projector 2 lenses (position `z_mm`, field half-width
`half_width_mm`, gain) and the upper and lower image deflectors (position, gain `gain_mT_per_unit`, coil rotation):
18 parameters.

## Method

1. **Design (117 settings, about 170 images, 83 full acquisitions of the 3000 allowed).**
   - Every hidden lens stepped by -10, -5, -2, +2, +5 and +10 %.
   - Every pair of hidden lenses stepped together by ±5 %.
   - Each image deflector at 0.5 units in x and in y, alone and with every hidden lens stepped by ±2 % and ±5 %.
2. **Three measurements per setting.** The same code runs on the column and on the model.
   - Specimen out: the centroid of the beam spot on the camera, and the spot radius (half-maximum area).
   - Specimen in, lens settings only: the orientation of the cross grating, taken as the image rotation modulo 90°.
     The orientation comes from the 4θ-weighted gradient structure tensor.
3. **Model.** The public design traced with emtwin (`identifiability.NominalModel`, the oracle's own physics with
   parameters we set). For each setting, the paraxial map from specimen to camera gives three quantities:
   - the camera position of the axial ray;
   - the magnification, which times the known illuminated radius gives the spot radius;
   - the image rotation.

   One model evaluation takes about 3 ms.
4. **Fit.** Trust-region least squares in prior-sigma units, with the prior as a penalty term. It runs in stages:
   - lenses from the spot radii (multi-start, because the problem is strongly non-convex);
   - lenses with rotation;
   - deflectors;
   - all parameters together.

   A correction pass follows. Simulated images of the fitted model are measured with the same code, and the
   difference between those image measurements and the analytic observables is removed from the data. This
   removes biases such as aberrated spot centroids. The fit then repeats with tighter noise.
5. **Uncertainties.** The Gauss-Newton covariance, scaled by the reduced chi-square and capped at the prior. Each
   parameter is labelled well, coarse or not identifiable from σ / prior σ: below 0.10, 0.10–0.50, 0.50 or more.

## Checks on practice seeds

- At the true parameters, the model and the column agree for the lens settings. The camera positions match to
  about 1 µm, the spot radius to 1–3 %, and the grating rotation to 0.2–0.5°. With the deflectors on, the
  camera positions match to 5–13 µm.
- Fisher analysis (`identifiability.fisher`) for this design, with only the quantities we measure (camera
  position, spot radius, rotation): every parameter is well identifiable when magnification and rotation are
  known to 1 %.
- Practice seeds (`results/`, scored with `python -m mlm3.column_oracle.score`), against about 0.40 for the
  template:

  | seed | outcome | score | accuracy | interval |
  |---|---|---|---|---|
  | 3 | fit converged (chi²/dof 2.8 after the correction pass) | **0.604** | 0.603 | 0.606 |
  | 5 | fit stuck in a wrong minimum (chi²/dof 73); safeguard submits the public design | 0.395 | 0.325 | 0.500 |

  On seed 3 the fit gets 12 of 18 parameters closer to the truth than the public design. The rotations of both
  deflectors come out to within 0.04°, and the lower deflector position to within 0.07 mm. The weak parameters
  are the upper deflector position and the projector 2 gain and half-width (`figures/fig1_errors.png`).
- Safeguard: a fit with chi²/dof above 10 is treated as failed and replaced by the public design with the prior
  uncertainty. A failed seed therefore scores about 0.4 instead of the 0.08 the wrong minimum gave on seed 5.
  The bounds (±3 prior σ) and this safeguard were added after the seed-5 run. The seed-5 entry in `results/` is
  that fallback, scored directly.

## Run

```sh
git clone https://github.com/christophys/MLM3_Challenges
git clone https://github.com/ben-mengz/EDMORE
pip install -r MLM3_Challenges/requirements.txt
export EDMORE=$PWD/EDMORE PYTHONPATH=$PWD/MLM3_Challenges OMP_NUM_THREADS=1
python solve.py --level L1 --seed 3 --local --out L1_3.json --team "Sakibul Islam Sazzad"
python -m mlm3.column_oracle.score L1_3.json
```

`SOLVE_CACHE=file.npz` (practice only) stores the measured numbers, so the fit can be re-run without the
column. Hardware: 2 CPU cores, 8 GB of memory, no GPU. Measurement takes about 8 min and the fit 40–60 min per
seed, inside the 1.5 h limit.

## Limits

- The fit is strongly non-convex. The image rotation of the projection system changes by more than 90° across
  the prior, and the magnification by a factor of 3 across the lens steps. From the nominal start, the
  least-squares fit often stops in a wrong minimum. The multi-start finds the right basin on some seeds but not
  all within the time limit. This is the main thing to improve, with faster global search or a better first
  guess, for example from the lens steps one at a time.
- No defocus measurement. Fisher analysis shows defocus would pin the deflector positions much more tightly.

All work was done during the official hackathon window (December 15–17, 2026).
