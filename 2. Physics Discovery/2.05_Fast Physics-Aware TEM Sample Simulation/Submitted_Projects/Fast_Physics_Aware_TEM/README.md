# Challenge 2.5: fast atomic-resolution TEM images, both tracks

**Main submission for track 1: `src/unet/solution_res.py`, physics first, network second.** A fast physical model computes the electron
wave behind the specimen, a U-Net (12.1 M parameters) corrects it, and the fixed equations of the objective lens turn it into the image.
With a correction of zero the result is exactly the physics image.

With `mlm3` and the TEM twin importable (see *Run*), one command scores it: `python -m mlm3.hrtem_desc solution.py --seed 2026`. The `solution.py` in
the root of this repository is the main version; the files in the table are in `src/`. Nothing is downloaded at run time.

| File | Track | What it does |
|---|---|---|
| **`unet/solution_res.py`** | 1 | **main version**: physics wave + U-Net correction for particles and films (11 specimens); physics alone for crystals and grains (6 specimens) |
| `solution.py` | 1 | physics only; amorphous texture rebuilt from the specimen seed in the description |
| `solution_film.py` | 1 | physics only; film texture from the mesoscale wave (`hd.patch_input`), its sampling undone exactly |
| `solution_meso.py` | 1 | the older version of it, with an average correction of the sampling |
| `solution_track2.py` | 2 | finds the field, rebuilds its description, uses the physics generator; both evaluation modes |
| `unet/solution_unet.py`, `unet/solution_unet_track2.py` | 1, 2 | earlier networks without the physics wave: U-Net and BeamNet (single crystals) |

## Results, track 1

Official draw: all 17 specimens of a seed, scored with the official function. Seeds 202 to 205 were not used during development of the
main version. Per-seed and per-specimen values: `results/track1_official_draw.txt`.

| Version | Learned? | Mean over seeds 202-205 | Mean over seeds 101, 102, 103, 105, 777, 2026, 4242 | NOMAD test frames |
|---|---|---|---|---|
| **physics + network**: `unet/solution_res.py` | yes | **0.884** (*) | **0.842** | **0.837** |
| physics, texture from the seed: `solution.py` | no | 0.880 | 0.848 | 0.850 |
| physics, film texture from the mesoscale wave: `solution_film.py` | no | 0.867 | 0.841 | 0.841 |
| the older version of it: `solution_meso.py` | no | 0.831 | 0.789 | 0.757 |
| ceiling: the reference image scored against itself | - | 0.890 | 0.871 | 0.856 |

NOMAD test frames: 110 frames of one realisation of the 11 particle and film specimens, never used for training (no crystals or grains).

* **The ceiling is below 1** because the object term measures the gain over the mesoscale image. Where that image already reaches the limit,
  even the reference scores 0.
* **What the network adds**: much over the physics it corrects (0.831 to 0.875, NOMAD 0.757 to 0.837). `solution_film.py`, written later, needs no
  training and comes close: the network is ahead by 0.004 over the 11 official seeds and behind by 0.004 on the NOMAD frames. Single frames decide
  such differences, because the object term can jump between 0 and 1.
* **The score depends on the seed**: single seeds of the main version lie between 0.73 and 0.92.
* (*) Single crystals corrected on 17 December, after the rest of this table: before, the main version scored 0.875. Only the Si wedge, SrTiO3 and
  Si bicrystal frames were scored again (seeds 101, 105, 202-209, 777: no frame lower, all 33 at the ceiling); the other specimens use the same code as before.
  The other rows, the specimen table, the timings and track 2 are from before the correction.
* The gap that is left for the main version comes mostly from the metallic glass.
* With seeds 104 and 201 the reference renderer itself stops with a `MemoryError`.

### Where the specimen seed is used

The description contains the seed of the specimen, and the twin's texture functions turn it into the same random texture as in the reference.

* `solution.py` does this for **all** amorphous material, which is why it gets full marks on the films.
* The main version takes the film texture from the mesoscale wave instead, **but still uses the seed for the glass at the grain boundaries of
  Si3N4 and the surface layer of the Si wedge**. With unrelated random numbers these two specimens drop from about 1.00 to 0.21 and 0.02
  (seeds 202-205, measured with `solution_film.py`, which treats them in the same way). Without any seed the main version would score about 0.77.

### Time

Official command, seed 203, all 17 specimens, one RTX 3090 and 8 CPU threads, on a shared machine (`results/official_seed203_gpu.txt`):

| Specimens | Main version, per frame | Multislice, per frame | Speed-up (total time) |
|---|---|---|---|
| grains: HEA, Si3N4, steel | 18-20 s | 193-217 s | 10.8 x |
| crystals: Si wedge, SrTiO3, Si bicrystal | 11-70 s | 46-85 s | 1.7 x |
| particles, nanotubes, needles (8) | 11-22 s | 9-55 s | 1.5 x |
| films (3) | 8-9 s | 5-6 s | 0.7 x |
| **all 17, total** | **326 s** | **1017 s** | **3.1 x** |

* The time of the Si wedge (70 s) includes making `hk_tables.npz`, which happens only once.
* **On the films the main version is slower than the multislice.** There the mesoscale wave, which the generator starts from, already takes a large part
  of the time.
* The official scorer traces every memory allocation, which slows the Python part. Without it, a frame of seven particle and film specimens took 5-9 s
  with the GPU.
* Without a GPU the network takes most of the time: 45-50 s per frame for particles and films with 8 threads. With too little free GPU memory (about 3 GB)
  the program says so and goes on with the CPU.

### What the network sees (UMAP)

![UMAP of the network's features](results/umap/umap_network.png)

Features of the main network for 2620 patches of the 11 particle and film specimens. Our simulations and the NOMAD patches largely overlap; the error is
concentrated in the metallic glass and some Ag and MgO patches. For the films the main direction of the features follows the film thickness,
which led to the formula in `solution_film.py`. Scripts: `umap_analysis/`; a second figure, on the images, is in `results/umap/`.

## Results, earlier networks and track 2

The comparison with the networks used seeds 777 and 4242 with **each specimen scored in its own run**. This draws other fields than the
official draw, so these track-1 numbers are not comparable with the table above:

| Version | Track 1 (34 frames) | Track 2, option B (68 positions) | Track 2, option A | Time per track-1 frame, 8 CPU cores |
|---|---|---|---|---|
| **physics**: `solution.py`, `solution_track2.py` | **0.885** | **0.763** | 0.166 | about 9 s |
| physics, film texture from the mesoscale wave: `solution_meso.py` | 0.799 | - | - | - |
| networks: `unet/solution_unet.py`, `unet/solution_unet_track2.py` | 0.824 | 0.501 | not run | about 75 s |

The reference multislice took about 22-31 s per frame on that machine.

A bug in the physics version was found on these two seeds and fixed, so they are not fully unseen for it.

### By specimen (single-specimen runs, mean over both seeds)

| Specimen | Track 1, physics | Track 1, networks | Track 2 B, physics | Track 2 B, networks |
|---|---|---|---|---|
| aC_nanocrystalline | 1.00 | 0.99 | 1.00 | 0.00 |
| Ag_nanoprisms | 0.74 | 0.98 | 1.00 | 0.84 |
| aSiN_membrane | 1.00 | 0.99 | 1.00 | 0.00 |
| Au_on_holey_carbon | 0.74 | 0.73 | 1.00 | 1.00 |
| FeOx_core_shell | 0.99 | 0.99 | 1.00 | 1.00 |
| HEA_film | 0.99 | 0.99 | 1.00 | 1.00 |
| metallic_glass | 1.00 | 0.94 | 1.00 | 1.00 |
| MgO_Au_ZnO_powder | 0.85 | 0.84 | 1.00 | 0.47 |
| MgO_cubes_on_lacey | 0.75 | 0.86 | 1.00 | 0.96 |
| MgO_small_cubes | 1.00 | 0.99 | 1.00 | 1.00 |
| nanotubes_on_lacey | 0.75 | 0.73 | 0.00 | 0.00 |
| needles_on_holey | 0.50 | 0.50 | 1.00 | -0.02 |
| Si_bicrystal_glued | 0.75 | 0.65 | 1.00 | 0.52 |
| Si_wedge_dislocations | 1.00 | 0.50 | 1.00 | 0.75 |
| Si3N4_ceramic_IGF | 1.00 | 1.00 | 0.00 | 0.00 |
| SrTiO3_ion_milled | 1.00 | 0.31 | 0.00 | 0.00 |
| steel_P_segregation | 1.00 | 1.00 | 0.00 | 0.00 |

* Track 2, option B: the physics version gets full marks on every specimen except SrTiO3, steel, Si3N4 and the nanotubes.
  Those four score 0 with both versions, because their test fields are all or mostly vacuum.
* Track 2, option A: limited by the camera noise of the target (about 2 %). The twin's own noise-free image scored the same on the 24 frames checked.
* Networks, track 1: close to the physics version on most particles and films; weaker on single crystals (SrTiO3, one Si wedge frame, one bicrystal frame).
* Networks, track 2: no score on the carbon and SiN films and the needles. The correlation already fails in the lowest-frequency ring;
  the cause has not been examined.

## Data

* **Main network**: 1272 frames of particles and films that we generated with the same twin (specimen seeds from 20000), then training went on with
  patches of the organisers' **NOMAD set** added: 11 particle and film specimens, 4 realisations each, 440 frames (CC BY 4.0). A fifth realisation
  (06027, 110 frames) was kept for testing. The NOMAD patches changed the official score by only 0.0002.
* Crystals and grains of the NOMAD set were not used.
* Earlier networks: 2424 frames generated with the twin for the U-Net, zone-axis tables for BeamNet. The physics versions need no training.
* All of this, the NOMAD set included, is simulated. Nothing has been tested on experimental micrographs.

Weights: `unet/unet_res.pt` (main version; 2.5 h + 1.5 h on four RTX 3090, started from `unet/unet.pt`), `unet/unet.pt` and
`unet/beamnet/*.pt` (earlier networks). Scorer summaries: `results/`.

## Run

1. Make a folder `/path/to/hakthon` with `EDMORE/` (the TEM twin, https://github.com/ben-mengz/EDMORE, commit 82263a1), `MLM3_Challenges/`
   (commit 7043f1d) and this repository's `src` as `work/`.
2. `python3 -m venv /path/to/hakthon/venv`, then `/path/to/hakthon/venv/bin/pip install -r requirements.txt` (Python 3.12; enough for track 1.
   Track 2, option A, also needs the packages of the challenge repository).
3. Copy `env.sh` to `/path/to/hakthon` and replace `/path/to/hakthon` in it; in the `.slurm` and `.sh` scripts also `YOUR_ACCOUNT`.

The network weights are included. `hk_tables.npz` (214 MB, too large for GitHub) is made automatically at the first single crystal; this takes about
15 s once. To make it beforehand: `python $HK/work/make_tables.py $HK/work/hk_tables.npz`. Without it the single crystals would score much lower
(SrTiO3 0.40 instead of 1.00), so a failure is reported on stderr.

    source /path/to/hakthon/env.sh
    python -m mlm3.hrtem_desc $HK/work/unet/solution_res.py --seed 777      # main version; uses a GPU if there is one
    python -m mlm3.hrtem_desc $HK/work/solution.py --seed 777
    python -m mlm3.hrtem $HK/work/solution_track2.py --backend harness --seed 777
    sbatch $HK/work/official.slurm                # track 1, seeds 777 and 4242
    sbatch $HK/work/official2.slurm               # track 2, option B
    sbatch $HK/work/dev/official2a.slurm          # track 2, option A: starts the TEM twin on the node
    sbatch $HK/work/unet/official_nn.slurm        # the networks, both tracks

`dev/full_eval.py` scores all 17 cases with several specimens in parallel. Training without SLURM: `gpu/` (data, training on several cards,
scoring), `nomad/` (download, conversion and scoring of the NOMAD patches).

The official scorer imports `resource` and runs on Linux only.

## Physics generator (`hkgen.py`, `hkphys.py`, `hkframe.py`)

| Specimens | Model |
|---|---|
| amorphous films | thickness from the spec, texture, absorption for the atomic level's collection angle |
| particles | many-beam scattering matrix over the chord thickness; core-shell: shell, core, shell; more than 4 million atoms: two-beam model, as in the reference |
| polycrystals | two-beam model per grain; amorphous grain-boundary film with texture |
| single crystals | one-period scattering matrices computed offline (`make_tables.py` -> `hk_tables.npz`), lattice displacement of defects |

## Track 2, running twin (`hkregister.py`)

The stage misses its target by up to about 500 nm. The field is found in the input image: texture fingerprint and
mass-thickness map (films, particles), bend contours (Si wedge), grain boundaries (HEA); then cross-correlation.
The column's aberrations are constants of the twin's default start state (`COLUMN` in `solution_track2.py`).
The Si bicrystal is not found: its input image holds almost no signal.

## What it takes from the twin

* `hd.patch_input`; specimen geometry from the spec; `RenderContext.field`; `ReflectionSet`;
* texture functions `gaussian_potential`, `amorphous_tile`, `projected_potential` (with the specimen seed; in every variant for
  the Si3N4 grain boundaries and the Si wedge's surface layer);
* offline only: spectra of the amorphous materials (`film/spectra.py` -> `hk_film.npz`), atomic planes of one crystal period (`make_tables.py`), multislice images and zone-axis tables as training data.

No `lod="atomic"`, `Multislice` or `ZoneLUT` at run time. White noise of 3e-6 (single crystals: 3e-4 of the contrast of the frame, between 3e-6 and 3e-5) is added: otherwise float
rounding and lattice fringes parallel to the pixel rows count as seams.

`dev/` holds diagnostic scripts; they do use the reference renderer.
