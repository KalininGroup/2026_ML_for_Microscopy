# Problem statement — challenge 2.11

**2.11. Single-Bond Kinetics from Particle Diffusion** — Microscopy Hackathon 3, track
**2. Physics Discovery**. Challenge contact: Horacio Andrés Vargas Guzman (ICMAB),
hguzman@icmab.es. Dataset authors: Dario Valter Conca and Marta Bally (Zenodo record
[10.5281/zenodo.24957323](https://doi.org/10.5281/zenodo.24957323), CC BY 4.0).

There are two official texts and they play different roles:

1. **The Miro card** (identical to the organisers' GitHub README) states the *scientific* goal.
2. **The dataset README** (`public/README.md` inside the Zenodo archive) states the *concrete
   tasks*, the generative model, the file layout and the submission format. Together with the
   organisers' `public/score.py` it defines what is actually evaluated.

Both are reproduced verbatim below, followed by our reading of them. Exact copies of every
official source (organisers' README, Miro card transcription, dataset README, `score.py`, Zenodo
record) with checksums and the full list of links are in [`challenge/`](challenge/README.md).

## 1. Miro card (verbatim)

Source: [Miro board](https://miro.com/app/board/uXjVH5mMH78=/?share_link_id=878404743989),
section *2. Physics Discovery*, second row, first card. Checked on 15 December 2026 in a browser
(the board is canvas-rendered and view-only): the card text is word for word the same as
[`2.11_README.md`](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/main/2.%20Physics%20Discovery/2.11_Single-Bond%20Kinetics%20from%20Particle%20Diffusion/2.11_README.md)
in the organisers' repository `KalininGroup/2026_ML_for_Microscopy`, which is the only file in
that folder.

> **2.11. Single-Bond Kinetics from Particle Diffusion (Horacio Andrés Vargas Guzman, ICMAB)**
>
> **Challenge**
>
> Bacteriophages such as P22 and 9NA infect bacteria by delivering their DNA across the cell
> outer membranes into the cytoplasm. Before genome delivery, they must traverse the glycan-rich
> layer formed by the O-antigen chains of lipopolysaccharide (LPS). These phages carry six
> trimeric tailspikes that bind and cleave O-antigen chains, helping position the particle near
> the outer membrane. Attachment need not involve all six tailspikes simultaneously.
>
> This process can be characterised by incorporating LPS into a supported lipid bilayer and
> tracking phage attachment, motion and detachment. While attached, phage particles diffuse
> laterally with the LPS molecules to which they are bound. Their mobility is expected to depend
> on the number of LPS molecules engaged by each particle. Experimentally, particles exhibit
> relatively high mobility immediately after attachment, slow down considerably, and then become
> more mobile again before detaching.
>
> **Input**
>
> Trajectories of P22 and 9NA bacteriophages tracked during attachment, motion and detachment on
> a supported lipid bilayer containing LPS.
>
> **Expected output**
>
> An analysis pipeline that can reliably infer the number of simultaneous phage–LPS bonds from
> viral trajectories and resolve individual binding and bond-loss events at each tail fibre,
> including bond loss through dissociation or enzymatic cleavage. The goal is to enable the
> estimation of single-molecule binding kinetics from particle motion alone.
>
> **Data and references:** <https://zenodo.org/records/24957323>
>
> **Contact:** Horacio Andrés Vargas Guzman (ICMAB), hguzman@icmab.es

The Zenodo record calls this "Project 1 – Single bond kinetics from particle diffusion" and uses
the same text, plus the figure markers "(A)" and "(B)" for figures that the record does not
include.

## 2. Dataset README (verbatim)

Source: `Phage_tracking_kinetics_hackaton.zip` → `Phage_tracking_kinetics_hackaton/public/README.md`
(Zenodo v0, MD5 of the archive `16cca1c05ed7f1a813003d18117a3ddb`). A teammate's repository
(`github.com/willymenacho/Single_bond_kinetics`) carries the same text with CRLF line endings.

> # Binding kinetics from single-particle tracks
>
> Phage particles (9NA or P22) land on a supported lipid bilayer that carries LPS, bind it with
> their tailspikes and diffuse while bound. Each particle holds k bonds, from 0 up to N, its
> maximum multivalency (`max_multivalency` in conditions.csv). Two pictures of the particle are
> used: N = 6 counts one binding site per tailspike (6 tailspikes per particle), N = 18 counts the
> binding pockets, 3 per trimeric tailspike. While bound a particle can gain a bond, lose one, or
> cut (digest) the LPS it holds:
>
> - gain:   kon (N - k) c     per second
> - loss:   koff k            per second
> - digestion: kdig k        per second; the bond is lost and that LPS is used up
>
> c is the LPS concentration relative to the start of the movie; it falls as the particles digest
> LPS. A particle that reaches k = 0 leaves the surface and its track ends. New particles land
> during the whole movie, at a rate proportional to the particle concentration and the LPS
> concentration. The more bonds a particle holds, the slower it diffuses: one bond lets it move
> with the mobility of one LPS anchor in the membrane (D_anchor, µm²/s), several bonds slow it
> further. Positions carry localisation noise (higher in conditions marked `noise = high`) and the
> particle wobbles around its anchors.
>
> Only part of the particles are labelled (label_fraction in movies.csv), so the tracks you see
> are a random subset of the particles on the surface.
>
> ## Tasks
>
> For every movie in `data/` and `test/`:
>
> 1. **Bonds.** Give the number of bonds the particle holds at every position of every track
>    (1 to N; a particle with 0 bonds has left and is no longer tracked).
> 2. **Kinetics.** Estimate the movie's parameters:
>
> | parameter | meaning |
> |---|---|
> | kon | 1/s, rate of forming a bond per free binding site at the start of the movie (c = 1) |
> | koff | 1/s per bond, release without cleavage |
> | kdig | 1/s per bond, cleavage of the bound LPS (can be 0) |
> | D_anchor | µm²/s, diffusion with one bond |
>
> Each particle draws its own rates around the movie's values (about ±20%); the answer is the
> movie's value.
>
> ## Files
>
> | folder | content |
> |---|---|
> | `conditions.csv` | known experimental conditions: particle type, maximum multivalency, particle and LPS concentration relative to the reference condition, frame time, movie length, field size and noise level (standard or high) |
> | `examples_bonds/` | tracks with the number of bonds at every position (column `bonds`), no kinetic parameters |
> | `examples_kinetics/` | tracks with the kinetic parameters of each movie (`kinetics.csv`), no bonds |
> | `data/` | most of the data: tracks grouped by condition (`movies.csv` gives each movie's `condition_id`) |
> | `test/` | test movies, shuffled, without condition id; `movies.csv` gives what is known of each movie |
>
> Conditions with the same known settings can still differ in what is unknown.
>
> Each `tracks/<movie_id>.parquet` holds `movie_id, track_id, frame, t_s, x_um, y_um`
> (and `bonds` in the bond examples). Read it in Python with `pd.read_parquet(path)`.
>
> ## Submitting
>
>     submission/
>       params_data.csv        from submission_template_data.csv, one row per movie
>       params_test.csv        from submission_template_test.csv
>       bonds/<movie_id>.csv   one file per data and test movie: track_id, frame, bonds
>                              (every row of that movie's tracks file)
>
> 15 conditions, see `conditions.csv`.

## 3. Our reading

### What is asked

Two outputs for **each of the 150 movies** (75 in `data/`, 75 in `test/`):

| Output | Granularity | File | Scored by `score.py` as |
|---|---|---|---|
| **Bond count** k ∈ {1, …, N} | every position (track_id, frame) of every track | `submission/bonds/<movie_id>.csv` | share of positions exactly right (prediction is rounded) and mean absolute error; positions not answered count as wrong |
| **Kinetic parameters** kon, koff, kdig (s⁻¹), D_anchor (µm²/s) | one row per movie | `submission/params_data.csv`, `submission/params_test.csv` | mean absolute log10 error, with a floor of 1e-4 s⁻¹ for the rates and 1e-3 µm²/s for D_anchor |

The scientific framing on the card ("resolve individual binding and bond-loss events at each tail
fibre, including bond loss through dissociation or enzymatic cleavage") maps onto the data as:

- a **binding event** is a +1 step of k; a **bond-loss event** is a −1 step;
- dissociation (koff) and cleavage (kdig) both produce a −1 step and are **not distinguishable
  from one track**. They are separable only at the movie level, because cleavage uses LPS up:
  the LPS concentration c(t) falls only when kdig > 0, so the binding rate kon·(N−k)·c(t) decays
  over the movie only when kdig > 0. See [`03-background.md`](03-background.md#3-separating-koff-from-kdig).

### Scoring details that change strategy

Read from `public/score.py` (full analysis in [`06-submission.md`](06-submission.md)):

- **Log-scale error on the rates.** Being off by a factor 2 costs 0.30 whatever the size of the
  rate. With the 1e-4 floor, answering kdig = 0 when the truth is 0.01 s⁻¹ costs ≈ 2.0, and
  answering 0.001 when the truth is 0 costs ≈ 1.04. **The kdig = 0 vs kdig > 0 decision is the
  single most expensive call per movie.** The examples show both cases (C12 has kdig = 0).
- **Bonds are rounded and scored exactly.** A posterior *mode* per position is what maximises
  "share exact"; a posterior *median* minimises the absolute error. Choose deliberately.
- **Every row of every tracks file needs an answer.** Missing positions count as wrong.
- The scorer also knows an optional target **`n_binders`** (scored as exact share) that the README
  and the templates do not mention. Open question for the contact (below).
- The organisers' answers can carry `set` and `leaderboard` columns, so data/test and two
  leaderboard halves are scored separately. Nothing tells us which movies are in which half.

### What is NOT asked

- No image data and no localisation/tracking: tracks are given, in µm and s.
- No condition-level answer: the answer is per **movie**, even inside a condition.
- No per-particle rates: particles draw their own rates (±20 %), but only the movie value is scored.
- No separate labelling of "which −1 steps were cleavage": only k(t) and the movie's kdig.
- No biological claim is scored. The pipeline must work "from particle motion alone".

### Facts and hints the statement gives

- k changes by ±1 per event (single-bond gain/loss); k = 0 ends the track (detachment).
- Mobility decreases with k; the README says one bond gives D_anchor. The functional form of
  D(k) for k > 1 is **not given** ("several bonds slow it further"): it has to be learnt from
  `examples_bonds/`. Measured on 15 December: D(k) ≈ D_anchor/(k + 0.25), so the observed D(1)
  is about 0.8·D_anchor ([`02-dataset.md`](02-dataset.md), item 11). Later fits give δ = 0.226
  pooled over the bond examples and a δ of its own for each movie (median 0.24;
  [`07-model-and-methods.md`](07-model-and-methods.md) § 1 item 3).
- Localisation noise (two levels) plus "wobble" of the particle around its anchors: the observed
  displacement is not pure Brownian motion of the anchor.
- c(t) is the LPS concentration relative to the start of each movie (c(0) = 1); it is shared by
  all particles of the movie, including the unlabelled ones.
- label_fraction < 1 means the visible tracks are a random subset of the particles: the depletion
  of LPS is driven by more particles than we see.
- "Conditions with the same known settings can still differ in what is unknown": C04, C09 and C12
  have identical known settings (and C05 differs from them only in noise), but their hidden rates
  differ (in the examples, C12 has kdig = 0 and C09 does not).

### Open questions for the challenge contact

Each point below is settled by the working assumption listed after the questions, checked on the
data or the twin where possible; the statement gives us latitude, and we use it openly.

1. `score.py` scores an optional `n_binders` per movie, as an exact match. What is it? Our
   working guess is the maximum multivalency N (6 or 18), which is unknown for test movies;
   the alternative is the number of particles that bound. Should it be submitted?
2. Exact functional form of D(k) for k > 1, and the wobble model (amplitude, dependence on k).
   We measure D(k) ≈ D_anchor/(k + 0.25) in the examples (so D(1) ≈ 0.8·D_anchor): is that the
   intended model, and is it the same for N = 18?
3. Does a track start at landing with k = 1, or can tracks start mid-life at the first frame
   (particles already bound at t = 0)? Are tracks cut at the field edge or by blinking/gaps?
4. Is kon defined per free site at c = 1 for the *movie* (so kon·c(t) is the effective rate later
   in the movie), as the README implies?
5. How are the leaderboard halves and the final ranking defined, and where should the
   `submission/` folder go (with the hackathon deliverables, or separately)?
6. How is c(t) computed: digested LPS only, initial amount proportional to `rel_lps_conc`?
   Is the landing rate proportional to c(t) too? (The koff/kdig split depends on it.)
7. Are the data real (experimental) or simulated from the README's model? The precise generative
   description and per-particle ±20 % spread suggest simulation; this matters for how far the
   model can be trusted.

Working assumptions (15 December 2026):

1. `n_binders` is N (6 or 18); we submit it in both parameter files, inferred for test movies
   (WP6). Unscored if the organisers' answers lack it.
2. D(k) = D_anchor/(k + δ) as measured (07 § 1 item 3); the same law for N = 18 and both phages,
   checked by a free δ per movie (WP2 item 7). Outcome: δ is fitted per movie (gate G1, WP4).
3. Tracks start at landing with k = 1 and are not cut at the field edge: verified in the data
   (no track at frame 0; 95–99.5 % start at k = 1; `02-dataset.md`).
4. kon is per free site at c = 1; the effective binding rate is kon·c(t) (07 § 1 item 1).
5. Unknown; `submission/` is kept valid at all times from v0 on.
6. c(t) = 1 − digested LPS / L0 with L0 ∝ `rel_lps_conc`; landing ∝ c(t) is tested by the
   two-clock check (07 § 6); a failed check drops the landing clock (gate G4).
7. We treat the data as generated by the README model (M1 in 07 § 1); the twin's posterior
   predictive checks test this (WP4).
