# Challenge 1.7 — Cross-modal registration of cryoSXT and cryoET

Finding where a small, high-resolution cryo-electron tomography field sits inside a
large, low-resolution cryo soft X-ray tomography field, when the two modalities do
not share a contrast mechanism, and saying for each registration whether the answer should
be trusted.

## What is here

| path | what it is |
| --- | --- |
| `src/micro_reg.py` | the method: MIND descriptor, masked normalised cross-correlation over translation by FFT, coarse-to-fine search over mirror x rotation x scale, reliability score |
| `src/plant.py` | planted-truth generator (ground truth constructed first, independently of the engine) |
| `src/test_affine.py` | control N0: the closed-form transform matrix must agree with the resampler |
| `src/run_nulls.py` | controls N1–N3: identity, exact translation, and a deliberate break that must fire |
| `src/run_translation.py` | **the headline experiment**: localisation with the pose given |
| `src/run_baseline_mi_plants.py` | mutual-information baseline on that same planted task |
| `src/analyse_reliability.py` | do the confidence statistics predict a correct registration? |
| `src/run_plants.py` | the frozen battery, with the pose searched; this one fails |
| `src/run_real.py` | the three real slabs (one process per slab) |
| `src/run_crossslab.py` | the cross-slab check (n = 9 cells) |
| `src/run_baseline_mi.py` | mutual-information baseline (SimpleITK Mattes MI, multi-start) |
| `src/make_figures.py` | the figures |
| `results/CONTROL_BATTERY.md` | the controls and their pass thresholds, **written before any real pair was registered**, plus a dated amendment |
| `results/` | every number quoted anywhere in this entry |
| `SUMMARY.md` | two-page write-up |

## How to run

```bash
# unpack the three Zenodo archives into data/ first (see "Data" below)
./run_all.sh
```

Python 3.12 with `numpy`, `scipy`, `scikit-image`, `tifffile`, `matplotlib`,
`SimpleITK` (baseline only). No GPU, no cluster: everything in this entry ran on
3 CPU cores of one workstation. Total runtime is about 35 minutes; the headline experiment alone takes about a
minute.
`OMP_NUM_THREADS=3` is set by `run_all.sh`.

MRC files are read by a small reader in `src/micro_reg.py` rather than by
`mrcfile`, so the entry has no dependency outside the list above.

## Data

Michele Darrow, Mark Basham, Angus Kirkland et al., *Microscopy Hackathon 3 —
multi-modal co-registration*, Zenodo record **25072419**, licence **CC BY 4.0**.
Three archives were used, unpacked into `data/` (git-ignored):

| archive | contents |
| --- | --- |
| `3D-cryoSXT-Data.zip` | 3 cryoSXT tomograms, MRC mode 2, 238 x 238 x 75 to 125 voxels, **40.00 nm** isotropic voxel from the MRC header |
| `2D-cryoSXT-Data.zip` | 3 cryoSXT mosaics, 6622 x 6622 px, 8-bit, ImageJ export with **no pixel-size tag** |
| `2D-cryoET-Data.zip` | 3 cryoET SearchMaps (slabs 10, 11, 15), ~4000 x 2900 px, 16-bit, ImageJ export with **no pixel-size tag** |

One slab (10, 11, 15) per row: each has one mosaic, one tomogram and one
SearchMap, all of the same *C. elegans* specimen.

**What is not here.** The challenge also lists Zenodo records 25104872 and
25104929, which hold the 15–34 GB cryoET slab volumes. They were **not
downloaded**, so this entry contains **no 3D cryoET data at all**. The
cross-modal registrations reported here are therefore 2D cryoET SearchMap
against 2D cryoSXT mosaic and against the cryoSXT tomogram's z-projection, not
3D volume against 3D volume. Every statement about 3D cryoET performance in this
entry comes from planted synthetic data and is labelled as such.

Only two of the three pixel sizes needed are recorded anywhere in the data: the
tomogram's 40.00 nm voxel is in the MRC header, and neither TIFF carries a
resolution tag. The mosaic and SearchMap pixel sizes in `results/real_pairs.json` come from
registrations that this entry reports as failed, so they are not usable
estimates and no figure or claim here depends on them.

## Method, in one paragraph

Intensity is not comparable between X-ray absorption and electron scattering, so
nothing is matched on intensity. Both images are band-passed to remove the slow
thickness ramp, then converted to the modality-independent neighbourhood
descriptor MIND (Heinrich et al. 2012), which depends on the local pattern of
self-similarity rather than on grey level and is therefore unchanged by contrast
inversion. The descriptor fields are matched with Padfield's masked normalised
cross-correlation, which evaluates every translation at once by FFT while
counting only pixels valid in both images. The masks matter, because both
modalities arrive padded with black where the montage has no tile, and without
them every similarity measure aligns the black borders and reports high
confidence. Rotation, mirror and scale can be searched on an explicit grid, coarse then
fine, but that search does not work on these data: the result this entry stands
on is localisation with the rotation and scale *given*, which is what stage
metadata supplies in a real correlative session. Each registration returns three
numbers meant to decide whether it is believed: the peak-to-sidelobe ratio of its
correlation surface, the margin over the best distant competitor, and the scatter
between transforms fitted independently to the four quadrants. The third of these
was measured to be defective and the combined rule passes nothing; see
`SUMMARY.md`.

## Prior work this borrows from

- P. Viola and W. M. Wells III, *Alignment by maximization of mutual information*,
  Int. J. Comput. Vis. **24** (1997) 137; F. Maes et al., IEEE Trans. Med. Imaging
  **16** (1997) 187. The standard answer to multimodal registration, and the
  baseline here (`src/run_baseline_mi.py`).
- M. P. Heinrich et al., *MIND: modality independent neighbourhood descriptor for
  multi-modal deformable registration*, Med. Image Anal. **16** (2012) 1423.
  The descriptor used.
- D. Padfield, *Masked object registration in the Fourier domain*, IEEE Trans.
  Image Process. **21** (2012) 2706. The masked correlation.

The organisers' repository
(`github.com/rosalindfranklininstitute/ML4MicroscopyHackathon3`, Apache-2.0) was
read for its data conventions (it expects one affine matrix per
higher-magnification volume), but **none of its code was executed or copied**;
the readers and the correlation here are written from scratch.

## AI use

The code, the controls and the text in this entry were written with Claude (an
Anthropic model) acting as the developer, under the direction of the entrant.
Every number quoted in `SUMMARY.md`, `SLIDES_OUTLINE.md` and the slides is read
from a file in `results/` produced by a script in `src/`. The failures reported
are real measured failures, not rhetorical ones.
