# Multiscale registration of cryo-electron tomograms: problem definition and literature review

*Draft, 2026-12-15. Literature notes are based on abstracts and search snippets unless marked otherwise. Check the full paper before citing a specific number.*

---

## 1. Problem definition

### 1.1 Setting
The same region of a vitrified murine-cell sample (lamella G04_L15) was imaged at three magnifications. Each tilt series was reconstructed into a 3D tomogram, twice: once with standard back-projection (WARP) and once with deep-learning missing-wedge filling (IsoNet).

| Level | Tomograms | Voxel size | Role |
|---|---|---|---|
| Low mag | 1 | (to confirm) | Large field of view, little detail |
| Medium mag | 1 (ts_014) | 40 Å | Context |
| High mag | 14 (ts_001…ts_015) | 11 Å | Detail for subtomogram averaging |

### 1.2 Core problem (priority: high to medium)
Given a lower-mag volume **L** (voxel size v_L) and N higher-mag volumes **H₁…H_N** (voxel size v_H), find for each i a transform

  **T_i : H_i voxel coordinates → L voxel coordinates**,

with an error bar for each one, such that resampling L through T_i reproduces the content of H_i.

- **Transform model.** A similarity transform: rotation R_i, isotropic scale s_i ≈ v_H / v_L (≈ 0.275), translation t_i. A possible reflection, if the reconstructions have opposite handedness. Optionally a small affine or anisotropic term, because lower magnifications carry more anisotropic magnification distortion (see §2.1).
- **Shared structure.** The 14 high-mag tomograms were taken at the same magnification. Their rotation and scale relative to the medium tomogram should be nearly identical (lens rotation, pixel calibration); only their positions should differ.

### 1.3 What makes it hard
1. **Large search space.** The high-mag field of view is a small part of the medium one, and the in-plane rotation between magnifications is unknown. TEM image rotation depends on lens excitation, so the angle can be large unless the microscope compensates for it.
2. **3.6× resolution gap.** The high-mag volume has detail the medium one cannot show, so they agree only in the low-frequency band.
3. **Missing wedge and reconstruction artefacts.** Both volumes are smeared along z. IsoNet output adds network-generated content. Correlation can lock onto artefacts.
4. **No ground truth.** Accuracy has to be estimated, not measured.

### 1.4 Required outputs (from the brief)
1. An automated registration (no manual clicking).
2. Aligned 3D volumes (and/or 2D images).
3. A quantitative assessment of accuracy and reliability.

**Secondary:** register the medium tomogram to the low one; align at the raw-micrograph (2D tilt-series) stage.

---

## 2. Literature, grouped by how it helps us

### 2.1 Why the data looks like this: multi-magnification cryo-ET
- **Interleaved multi-magnification cryo-ET** (Watson, Garcia-Giner, Eisenstein, Grange, 2026 preprint). Interleaves low- and high-magnification images of the same region within one tilt series. It reports context across tens of microns while keeping sub-4 Å subtomogram averaging. This is the closest published relative of our dataset; check how they register the two magnifications. [Sciety](https://sciety.org/articles/activity/10.64898/2026.04.21.719848) · [ScienceCast](https://cdn.sciencecast.org/casts/wgu2y8l4hstr)
- **Montage cryo-ET** (Wisconsin group, Nature Methods 2023; Caltech-led montage tomography, 2022). An alternative way to get a large field of view: stitch overlapping high-mag tiles. It notes that tilt series can be collected over the same region at both magnifications, and discusses uneven dose in overlaps. [Nature Methods](https://www.nature.com/articles/s41592-023-01999-5) · [bioRxiv 2021.12.31.474669](https://www.biorxiv.org/content/10.1101/2021.12.31.474669v1.full) · [Montage ET of vitrified specimens](https://www.biorxiv.org/content/10.1101/2021.11.02.466666.full.pdf)
- **Lower magnification costs data quality** and brings anisotropic magnification distortion. Left uncorrected, this distortion gives imprecise registration. This supports adding an optional small affine term to our transform. [PMC8855521](https://pmc.ncbi.nlm.nih.gov/articles/PMC8855521/)
- **TEM calibration.** Magnetic lenses rotate the image by an amount that depends on magnification, and nominal magnification can be off by up to about 10%. So both rotation and scale must be fitted, not assumed. [Microscopy Today: Calibrating the TEM](https://cambridge.org/core/journals/microscopy-today/article/calibrating-the-tem/BB8F3C36FD418D78E3A807C8007601DE)
- **SerialEM Navigator** (the acquisition software). Uses saved stage positions and image shifts per magnification, plus "Realign to Item" correlation, to return to positions. Stage error sets how good a metadata-only initial guess can be. [Navigator help](https://bio3d.colorado.edu/SerialEM/hlp/html/hidd_navigator.htm) · [More about X,Y positioning](https://sphinx-emdocs.readthedocs.io/en/latest/serialem-note-more-about-XY-position.html) · [Shift to Marker](https://bio3d.colorado.edu/SerialEM/stableHlp/html/hidd_shift_to_marker.htm)

**Takeaway:** use the `.mdoc` stage position, image shift and pixel spacing as a prior for the initial guess. Fit rotation and scale. Expect metadata errors larger than the target accuracy.

### 2.2 How the volumes were made
- **IsoNet** (Liu et al., Nature Communications 2022). A U-Net trained on the raw tomogram itself to fill the missing wedge. It works at about 10 Å pixels, and the restored information inside the wedge reaches about 30 Å by FSC. Implication: the 40 Å medium volume and 11 Å high volume were each "filled" by separately trained networks, so content inside the wedge may disagree between them. Their raw (deconv) versions are a useful control. [PMC9617606](https://pmc.ncbi.nlm.nih.gov/articles/PMC9617606) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/36309499/)
- **Warp** (Tegunov & Cramer, Nature Methods 2019) does pre-processing and tomogram reconstruction. **M** (Tegunov et al., Nature Methods 2021) refines tilt series using particles. [Warp, PMC6858868](https://pmc.ncbi.nlm.nih.gov/articles/PMC6858868) · [M, PMC7611018](https://pmc.ncbi.nlm.nih.gov/articles/PMC7611018)

**Takeaway:** compare WARP and IsoNet inputs. If they register to the same place, that's a robustness result in its own right.

### 2.3 Similarity measures that handle the missing wedge
- **Constrained / masked cross-correlation.** Compare only Fourier coefficients that both volumes actually measured, and normalise by how many there are: Frangakis 2002; Schmid 2006 (both volumes have wedges); Bartesaghi 2008. Without this, the missing wedge biases alignment. [Förster et al. 2008, PubMed 18299206](https://pubmed.ncbi.nlm.nih.gov/18299206/) · [PMC2556382](https://pmc.ncbi.nlm.nih.gov/articles/PMC2556382) · [PMC2680136](https://pmc.ncbi.nlm.nih.gov/articles/PMC2680136) · [Bartesaghi, PMC4189811](https://pmc.ncbi.nlm.nih.gov/articles/PMC4189811)
- **Real-space masked local correlation** (STOPGAP's fast local correlation). [PMC11066880](https://pmc.ncbi.nlm.nih.gov/articles/PMC11066880)
- **Weighting by the local 3D CTF** instead of a binary wedge mask raised correlation peaks about 2.7× above background (Warp). [PMC6858868](https://pmc.ncbi.nlm.nih.gov/articles/PMC6858868)

**Takeaway:** our current normalised cross-correlation is real-space, with a bandpass filter. The clear upgrade is a wedge-aware, band-limited Fourier correlation, compared only over frequencies both volumes contain. That covers the resolution gap and the wedge in one step.

### 2.4 Classical registration toolkits (baselines and refinement)
- **elastix / SimpleITK.** Multi-resolution pyramids; Mattes mutual information; rigid, similarity, affine and B-spline transforms. A good independent baseline to compare our optimiser against. [SimpleITK registration overview](https://simpleitk.readthedocs.io/en/main/registrationOverview.html) · [SimpleElastix](https://simpleelastix.readthedocs.io/Introduction.html)
- **3D SIFT keypoints** (Rister, Horowitz & Rubin, IEEE TIP 2017; Chauvin, Wells & Toews 2022, which adds invariance to axis and contrast inversion). Feature-based matching that copes with scale and rotation, and with handedness flips. [PMC5581541](https://pmc.ncbi.nlm.nih.gov/articles/PMC5581541) · [arXiv 2205.15456](https://arxiv.org/abs/2205.15456v1)

### 2.5 Learned and foundation-model features (the ML angle)
- **Roadmap on deep learning for microscopy.** Deep-learning multimodal registration in microscopy is still rare. Approaches either learn the similarity measure, predict the transform directly, or translate one modality into the other so a same-modality method can be used. [arXiv 2303.03793](https://arxiv.org/pdf/2303.03793)
- **DINO-Reg.** Training-free registration using DINOv2 features plus a discrete optimiser; won the OncoReg challenge (CT). A follow-up found domain-specific DINO pretraining better than generic DINOv2. Another study notes DINOv2 features are coarse. [arXiv 2402.15687](https://arxiv.org/html/2402.15687v1) · [arXiv 2603.14086](https://arxiv.org/html/2603.14086)
- **ssEMnet.** Spatial transformer plus an autoencoder that learns features for serial-section EM. [arXiv 1707.07833](https://arxiv.org/pdf/1707.07833)
- **DD_RoTIR.** Translates between modalities, then matches hierarchical features, on microscopy data. [arXiv 2407.11223](https://arxiv.org/html/2407.11223v2)
- **CNN-predicted affine transforms** for correlative X-ray and EM. [Microsc. Microanal. 2021](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/5A698FC9CA7B423EC3A519F05428F57C/S1431927621001653a.pdf/realtime_image_registration_via_a_deep_leaning_approach_for_correlative_xray_and_electron_microscopy.pdf)

**Takeaway:** a gap we could fill. No paper found registers cryo-ET across resolutions with learned features. A low-risk ML component: use DINOv2 (or a domain-specific) feature maps of z-projections or slices as an extra coarse-search channel, and compare against plain correlation. Translating high-mag "down" to look like medium-mag is the existing downsampling plus bandpass; a learned version is a stretch goal.

### 2.6 Accuracy and reliability without ground truth (our main differentiator)
- **Bootstrap resampling** (Kybic, IEEE TIP 2010). Estimates registration uncertainty from the two images alone; it beat the Cramér–Rao bound and a fast analytic estimator. Directly applicable: resample voxels or sub-blocks, re-register, report the spread in nm. [PDF](https://dspace.cvut.cz/bitstream/handle/10467/9189/2010-bootstrap-resampling.pdf?sequence=1)
- **Consistency over cycles of registrations (CLERC; Gass et al.).** Least-squares estimation of local registration error from inconsistencies around triplets of images. No reference image needed. Pairwise registrations are generally not transitive. [PMC4478936](https://pmc.ncbi.nlm.nih.gov/articles/PMC4478936) · [Gass et al.](https://caim.research.it.uu.se/pre/Gass_detection_14pre.pdf) · [Iowa: inverse consistency and transitivity](https://user.engineering.uiowa.edu/~n-morph/research/invert_and_trans/node4.html)
- **Inverse consistency is necessary but not sufficient.** A consistent registration can still be wrong. [Wikipedia: inverse consistency](https://en.wikipedia.org/wiki/Inverse_consistency)
- **Confidence without ground truth**, independent of the algorithm (Saygili & Staring). [TU Delft](https://repository.tudelft.nl/record/uuid:07df1a66-88ab-4b5b-aec2-3b3d3a60bbfb)
- **Learned error prediction** classifies registrations as correct, poor or wrong (chest CT, about 91%). [arXiv 1905.07624](https://arxiv.org/pdf/1905.07624)
- **Survey.** The lack of ground truth is the main limitation. Validate on synthetic or simulated data where the truth is known. [arXiv 2307.15615](https://arxiv.org/pdf/2307.15615)
- **Fourier shell correlation (FSC)** between two aligned volumes gives the spatial frequency up to which they agree. Volumes must be registered first, or FSC is poor despite good content (Ice-Tide). [Wikipedia: FSC](https://en.wikipedia.org/wiki/Fourier_shell_correlation) · [Ice-Tide, arXiv 2403.02182](https://arxiv.org/pdf/2403.02182)

**Takeaway:** a quality-assessment package beyond the organisers' SSIM:
1. **FSC between high (bandpassed down) and warped medium.** "These agree down to X nm", in units microscopists know.
2. **Bootstrap / sub-block uncertainty in nm** for each tomogram.
3. **Synthetic ground truth**, already built in `synthetic.py`, to calibrate those uncertainty estimates.
4. **Cycle consistency:** where high-mag tomograms overlap each other, high_i → high_j must equal (medium → high_j) ∘ (high_i → medium). Also high → medium → low against high → low directly.
5. **Agreement with metadata:** fitted positions against `.mdoc` stage and image-shift predictions.

### 2.7 Joint alignment of many volumes
- **BigStitcher** (Hörl et al., Nature Methods 2019). Pairwise links, then global optimisation, iteratively dropping the link that disagrees most with the global solution. Interest points plus ICP on affine transforms. [Paper PDF](https://www.repository.cam.ac.uk/bitstream/1810/296055/1/BigStitcher_v3.pdf) · [ImageJ docs](https://imagej.net/plugins/bigstitcher/registration)
- **Groupwise registration** enforces consistency by registering everything to a common reference. Our medium tomogram plays that role. [PMC4478936](https://pmc.ncbi.nlm.nih.gov/articles/PMC4478936)

**Takeaway:** fit one shared rotation and scale for all 14 high-mag volumes plus one translation each. Flag outliers BigStitcher-style. This should be more robust than 14 independent fits, and gives a reliability check for free.

### 2.8 Correlative and context workflows (for the "so what")
Cryo-CLEM and FIB lamella workflows (overview map → tomogram, landmark or fiducial-based correlation, reported accuracy tens of nm to about 1 µm). Useful as the baseline our method improves on. [PMC7846596](https://pmc.ncbi.nlm.nih.gov/articles/PMC7846596/figure/Fig2) · [PMC9714966](https://pmc.ncbi.nlm.nih.gov/articles/PMC9714966)

---

## 3. What we build, mapped to the literature

| Component | Status | Based on |
|---|---|---|
| Coarse search: masked normalised cross-correlation over all in-plane angles on z-projections | done | §2.3 masked correlation |
| Depth sweep and 3D similarity refinement (Powell), coarse-to-fine | done | §2.4 multi-resolution |
| Metadata prior from `.mdoc` | todo | §2.1 SerialEM |
| Wedge-aware, band-limited Fourier correlation as the refinement score | todo | §2.3 |
| Joint fit: shared rotation and scale, one translation per tomogram, outlier rejection | todo | §2.7 |
| Uncertainty: bootstrap / sub-block re-registration, in nm | partly (restart stability) | §2.6 Kybic |
| FSC agreement resolution | todo | §2.6 |
| Cycle consistency (overlapping high-mag pairs; high → medium → low) | todo | §2.6 CLERC |
| Synthetic ground-truth benchmark | done | §2.6 survey |
| Optional ML: DINOv2 feature channel for the coarse search | stretch | §2.5 |
| WARP vs IsoNet robustness comparison | todo | §2.2 |

## 4. Open questions to check in the data or with the organisers
1. Do the archives include `.mdoc` files with stage positions for all three magnifications?
2. Is image rotation between magnifications compensated on this microscope?
3. Are the high-mag fields adjacent or overlapping each other? Cycle consistency needs overlaps.
4. Do WARP and IsoNet tomograms share the same handedness and orientation conventions?
5. What is the low-mag voxel size, and is the medium → low scale similar (about 0.25–0.3)?
