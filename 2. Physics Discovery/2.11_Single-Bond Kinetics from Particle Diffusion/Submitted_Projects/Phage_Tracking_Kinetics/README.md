## Data and references:

<https://zenodo.org/records/24957323>

# Binding Kinetics from Single-Particle Tracks

This project estimates particle--LPS binding states and binding kinetics
from single-particle tracking data. It decodes the number of bonds held
by each tracked particle and estimates the kinetic parameters for each
movie.

## Overview

Phage particles (9NA or P22) bind LPS molecules on a supported lipid
bilayer through their tailspikes. A particle can hold between 1 and `N`
bonds while it remains on the surface. Particles gain bonds, lose bonds,
or digest bound LPS; when the bond count reaches zero, the particle
leaves the surface and its track ends.

The scripts use the relationship `D(k) = D_anchor / k^0.89` to infer
bond counts from particle motion. A Viterbi decoder combines the
motion-based evidence with transition probabilities learned from the
labelled bond examples.

## Requirements

-   Python 3.9 or later
-   NumPy
-   pandas
-   A pandas Parquet engine: **pyarrow** (recommended) or
    **fastparquet**

The project uses only Python's standard library in addition to these
packages (`pathlib` for file and directory handling).


## Expected project structure

Run the scripts from the project root: the directory containing
`conditions.csv`.

``` text
project/
├── conditions.csv
├── examples_bonds/
│   ├── movies.csv
│   └── tracks/
│       └── <movie_id>.parquet
├── examples_kinetics/
│   ├── movies.csv
│   ├── kinetics.csv
│   └── tracks/
│       └── <movie_id>.parquet
├── data/
│   ├── movies.csv
│   └── tracks/
│       └── <movie_id>.parquet
├── test/
│   ├── movies.csv
│   └── tracks/
│       └── <movie_id>.parquet
├── submission_template_data.csv
├── submission_template_test.csv
├── pypeline_data.py
└── pypeline_test.py
```

Each Parquet track file is expected to contain at least:

-   `movie_id`
-   `track_id`
-   `frame`
-   `t_s`
-   `x_um`
-   `y_um`

The labelled files in `examples_bonds/tracks/` also contain `bonds`.

`conditions.csv` must contain the experimental condition columns used by
the analysis, including `max_multivalency`, a column whose name contains
`lps` (case-insensitive), and the condition metadata joined to each
movie. Movie metadata must include `movie_id`; the analysis also uses
`label_fraction` and `max_multivalency` where applicable.

## Scripts and workflow

There are two analysis scripts in the supplied project code. Save them
as separate Python files, for example:

-   `pypeline_data.py`: processes the `data/` movies.
-   `pypeline_test.py`: processes the `test/` movies, where maximum
    multivalency is not supplied and must be inferred.

If your filenames differ, use those filenames in the commands below.


## Output files

The scripts create the following output structure:

``` text
submission/
├── params_data.csv
├── params_test.csv
└── bonds/
    ├── <movie_id>.csv
    └── ...
```

-   `params_data.csv`: one row per movie in
    `submission_template_data.csv`, with columns `movie_id`, `kon`,
    `koff`, `kdig`, and `D_anchor`.
-   `params_test.csv`: one row per movie in
    `submission_template_test.csv`, with the same parameter columns.
-   `bonds/<movie_id>.csv`: one row for every tracked position in that
    movie, with columns `track_id`, `frame`, and `bonds`.

The scripts create `submission/bonds/` automatically. Run both scripts
from the project root so their relative input and output paths resolve
correctly.

## Method summary

### Bond-state decoding

For each track, the scripts calculate squared displacements from
consecutive positions and estimate localisation-noise contribution. A
rolling local mean squared displacement is compared with the expected
diffusion scaling across bond counts:

``` text
D(k) = D_anchor / k^A
A = 0.89
```

The emission cost is based on the difference between the observed log
mobility ratio and the expected value for each candidate bond count. A
Viterbi dynamic-programming step then finds the lowest-cost sequence of
bond counts for each track. Transition costs are estimated from changes
in the labelled bond examples, with a maximum allowed change of three
bonds between adjacent frames.

### Kinetic parameter estimation

The scripts estimate:

-   `kon` from observed bond gains relative to the number of available
    binding sites and the estimated LPS concentration over time.
-   `ktot` from bond losses and track exits, where `ktot = koff + kdig`.
-   `kdig` from the inferred decay in landing rate, LPS concentration,
    field-of-view dimensions, and labelled-particle fraction.
-   `D_anchor` from the reference diffusion estimate for a particle with
    one bond.

A per-parameter median calibration factor is calculated from the
kinetics examples. The total loss rate is then split into `kdig` and
`koff`, with `kdig` constrained not to exceed `ktot`:

``` text
kdig = min(kdig, ktot)
koff = ktot - kdig
```
