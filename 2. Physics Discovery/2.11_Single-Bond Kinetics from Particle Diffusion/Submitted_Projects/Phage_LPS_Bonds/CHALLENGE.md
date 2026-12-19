# Challenge statement

Text of the organisers, as distributed with the dataset.

Phage particles (9NA or P22) land on a supported lipid bilayer that carries LPS, bind it with
their tailspikes and diffuse while bound. Each particle holds k bonds, from 0 up to N, its
maximum multivalency (`max_multivalency` in conditions.csv). Two pictures of the particle are
used: N = 6 counts one binding site per tailspike (6 tailspikes per particle), N = 18 counts the
binding pockets, 3 per trimeric tailspike. While bound a particle can gain a bond, lose one, or
cut (digest) the LPS it holds:

- gain:   kon (N - k) c     per second
- loss:   koff k            per second
- digestion: kdig k        per second; the bond is lost and that LPS is used up

c is the LPS concentration relative to the start of the movie; it falls as the particles digest
LPS. A particle that reaches k = 0 leaves the surface and its track ends. New particles land
during the whole movie, at a rate proportional to the particle concentration and the LPS
concentration. The more bonds a particle holds, the slower it diffuses: one bond lets it move
with the mobility of one LPS anchor in the membrane (D_anchor, µm²/s), several bonds slow it
further. Positions carry localisation noise (higher in conditions marked `noise = high`) and the
particle wobbles around its anchors.

Only part of the particles are labelled (label_fraction in movies.csv), so the tracks you see
are a random subset of the particles on the surface.

## Tasks

For every movie in `data/` and `test/`:

1. **Bonds.** Give the number of bonds the particle holds at every position of every track
   (1 to N; a particle with 0 bonds has left and is no longer tracked).
2. **Kinetics.** Estimate the movie's parameters:

| parameter | meaning |
|---|---|
| kon | 1/s, rate of forming a bond per free binding site at the start of the movie (c = 1) |
| koff | 1/s per bond, release without cleavage |
| kdig | 1/s per bond, cleavage of the bound LPS (can be 0) |
| D_anchor | µm²/s, diffusion with one bond |

Each particle draws its own rates around the movie's values (about ±20%); the answer is the
movie's value.

## Files

| folder | content |
|---|---|
| `conditions.csv` | known experimental conditions: particle type, maximum multivalency, particle and LPS concentration relative to the reference condition, frame time, movie length, field size and noise level (standard or high) |
| `examples_bonds/` | tracks with the number of bonds at every position (column `bonds`), no kinetic parameters |
| `examples_kinetics/` | tracks with the kinetic parameters of each movie (`kinetics.csv`), no bonds |
| `data/` | most of the data: tracks grouped by condition (`movies.csv` gives each movie's `condition_id`) |
| `test/` | test movies, shuffled, without condition id; `movies.csv` gives what is known of each movie |

Conditions with the same known settings can still differ in what is unknown.

Each `tracks/<movie_id>.parquet` holds `movie_id, track_id, frame, t_s, x_um, y_um`
(and `bonds` in the bond examples). Read it in Python with `pd.read_parquet(path)`.

## Submitting

    submission/
      params_data.csv        from submission_template_data.csv, one row per movie
      params_test.csv        from submission_template_test.csv
      bonds/<movie_id>.csv   one file per data and test movie: track_id, frame, bonds
                             (every row of that movie's tracks file)

15 conditions, see `conditions.csv`.
