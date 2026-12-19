# Literature review: AI-based displacement and strain measurement as an alternative to DIC

*Microscopy Hackathon 3, challenge 1.23. Compiled 2026-12-17. Each reference below was checked with a web search; links point to a DOI, arXiv, an official repository or a publisher/institutional page.*

## 0. Scope and problem framing

The inputs are SEM image pairs (reference and loaded) of a Ni-base superalloy. The γ/γ′ cuboidal microstructure is the "speckle" pattern, so we do not have an applied speckle. The motions are often sub-pixel, cracks introduce displacement discontinuities, and the SEM raster adds drift and spatial distortion. The job is to estimate a dense displacement field **u(x)** and its gradient (strain) faster than classical DIC, at comparable accuracy, and to say where the estimate can be trusted. This review covers five areas: classical DIC as the metrological reference, optical flow (classical and deep), deep-learning DIC, uncertainty quantification, and how cracks/discontinuities are handled. It ends with concrete design implications.

---

## 1. Classical digital image correlation (DIC)

### 1.1 Foundations and reviews

- **Sutton, Orteu & Schreier (2009), *Image Correlation for Shape, Motion and Deformation Measurements*, Springer.** [doi:10.1007/978-0-387-78747-3](https://doi.org/10.1007/978-0-387-78747-3)
  This is the standard monograph on DIC. It covers camera models, subset matching, shape functions, interpolation, error analysis, stereo-DIC and volumetric DIC.
  *Relevance:* it is our reference for terminology, the subset/shape-function formalism and error sources (interpolation bias, noise).

- **Pan, Qian, Xie & Asundi (2009), "Two-dimensional digital image correlation for in-plane displacement and strain measurement: a review", *Meas. Sci. Technol.* 20, 062001.** [doi:10.1088/0957-0233/20/6/062001](https://doi.org/10.1088/0957-0233/20/6/062001)
  A widely cited review of 2D-DIC. It covers correlation criteria (SSD, ZNSSD, ZNCC), integer-pixel search, sub-pixel registration (Newton-Raphson, gradient-based, curve fitting), shape functions, interpolation, and strain estimation by pointwise least-squares fitting.
  *Relevance:* it is the template for our baseline: ZNCC for the integer search, iterative sub-pixel refinement, and local polynomial fitting for strain.

- **Pan, Xie, Wang, Qian & Wang (2008), "Study on subset size selection in digital image correlation for speckle patterns", *Opt. Express* 16, 7037.** [doi:10.1364/OE.16.007037](https://doi.org/10.1364/OE.16.007037)
  Derives the displacement standard deviation as a function of image-noise variance and the **sum of square of subset intensity gradients (SSSIG)**, and turns it into a subset-size selection criterion.
  *Relevance:* SSSIG is a cheap, analytic, per-subset *a priori* confidence measure. We can compute it on the γ/γ′ texture and compare it with learned uncertainty.

- **Pan (2009), "Reliability-guided digital image correlation for image deformation measurement", *Appl. Opt.* 48, 1535.** [doi:10.1364/AO.48.001535](https://doi.org/10.1364/AO.48.001535)
  Processes points in order of decreasing ZNCC, using the converged neighbour as the initial guess. This makes the method robust to discontinuities and low-texture regions.
  *Relevance:* it is the standard way to use ZNCC as a confidence/ordering signal, and the source of the "ZNCC as confidence" baseline.

### 1.2 Sub-pixel registration: IC-GN

- **Lucas & Kanade (1981), "An iterative image registration technique with an application to stereo vision", IJCAI'81, pp. 674-679.** [IJCAI proceedings](https://ijcai.org/proceedings/1981/127)
  Gauss-Newton image alignment using image gradients. It is the root of both gradient-based sub-pixel DIC and local optical flow.
  *Relevance:* the common ancestor of our IC-GN baseline and of DIS/Farnebäck-type flow.

- **Baker & Matthews (2004), "Lucas-Kanade 20 years on: a unifying framework", *IJCV* 56, 221-255.** [doi:10.1023/B:VISI.0000011205.11775.fd](https://doi.org/10.1023/B:VISI.0000011205.11775.fd)
  Unifies the forward-additive, forward-compositional and inverse-compositional formulations. In the **inverse-compositional** form, the Hessian is precomputed once on the reference template.
  *Relevance:* the theoretical basis of IC-GN. It is also the basis of DIS optical flow (Sec. 2).

- **Pan, Li & Tong (2013), "Fast, robust and accurate digital image correlation calculation without redundant computations", *Exp. Mech.* 53, 1277-1289.** [doi:10.1007/s11340-013-9717-6](https://doi.org/10.1007/s11340-013-9717-6)
  Brings IC-GN to DIC with a first-order (affine) shape function and precomputed interpolation coefficients. It matches FA-NR accuracy at a fraction of the cost.
  *Relevance:* this is exactly our baseline algorithm (ZNCC integer search, then IC-GN with affine warp and bicubic interpolation).

- **Schreier, Braasch & Sutton (2000), "Systematic errors in digital image correlation caused by intensity interpolation", *Opt. Eng.* 39(11), 2915-2921.** [doi:10.1117/1.1314593](https://doi.org/10.1117/1.1314593)
  Shows that sub-pixel interpolation creates a periodic "S-shaped" bias that depends on the fractional displacement. Higher-order interpolants (bicubic/B-spline) reduce it.
  *Relevance:* our synthetic tests must sweep fractional shifts in [0, 1) px to expose this bias, for DIC and for the networks alike.

### 1.3 Software and benchmarks

- **Blaber, Adair & Antoniou (2015), "Ncorr: open-source 2D digital image correlation Matlab software", *Exp. Mech.* 55, 1105-1122.** [doi:10.1007/s11340-015-0009-1](https://doi.org/10.1007/s11340-015-0009-1), [code](https://github.com/justinblaber/ncorr_2D_matlab)
  An open-source subset DIC built on IC-GN, reliability-guided propagation, multithreading and a large-strain update.
  *Relevance:* a de-facto reference implementation. Our Python baseline follows its algorithmic choices.

- **Turner, D. Z., *Digital Image Correlation Engine (DICe)*, Sandia National Laboratories.** [repo](https://github.com/dicengine/dice), [docs](https://dicengine.github.io/dice)
  An open-source C++ local/global DIC code. It includes a gradient-free simplex optimiser for low-contrast or small subsets.
  *Relevance:* an alternative reference. The low-contrast option is relevant to weak γ/γ′ contrast.

- **Olufsen, Andersen & Fagerholt (2020), "µDIC: An open-source toolkit for digital image correlation", *SoftwareX* 11, 100391.** [doi:10.1016/j.softx.2019.100391](https://doi.org/10.1016/j.softx.2019.100391), [PyPI](https://pypi.org/project/muDIC/)
  A Python, B-spline-based (global/FE-type) DIC that includes a virtual-experiment and speckle generator.
  *Relevance:* a Python reference, and its synthetic-image generation is a model for our ground-truth generator.

- **Belloni et al. (2019), "py2DIC: a new free and open source software for displacement and strain measurements in the field of experimental mechanics", *Sensors* 19(18), 3832.** [doi:10.3390/s19183832](https://doi.org/10.3390/s19183832)
  A simple Python local 2D-DIC (OpenCV template matching plus sub-pixel refinement).
  *Relevance:* a lightweight Python comparison point.

- **Reu et al. (2018), "DIC Challenge: developing images and guidelines for evaluating accuracy and resolution of 2D analyses", *Exp. Mech.* 58, 1067-1099.** [doi:10.1007/s11340-017-0349-0](https://doi.org/10.1007/s11340-017-0349-0)
  Community benchmark with synthetic image sets (e.g. the "Star" sinusoidal displacement series). It quantifies the bias, noise floor and spatial resolution of many codes.
  *Relevance:* our evaluation should report the same quantities (bias, std, spatial resolution), not RMSE alone.

- **Reu et al. (2022), "DIC Challenge 2.0: developing images and guidelines for evaluating accuracy and resolution of 2D analyses", *Exp. Mech.* 62, 639-654.** [doi:10.1007/s11340-021-00806-6](https://doi.org/10.1007/s11340-021-00806-6)
  Refines the Star-pattern benchmark and introduces a metrological-efficiency indicator that trades noise against spatial resolution.
  *Relevance:* DL-DIC papers (e.g. DIC-Net) report results on these images. A Star-like sinusoidal field is a good synthetic test of spatial resolution.

- **International DIC Society (2018), *A Good Practices Guide for Digital Image Correlation*.** [doi:10.32720/idics/gpg.ed1](https://doi.org/10.32720/idics/gpg.ed1) (resolves to [idics.org/guide](http://idics.org/guide/))
  Terminology (VSG, step, subset), reporting requirements and recommended noise-floor and bias checks.
  *Relevance:* we follow its reporting conventions (subset, step, strain window or VSG, noise floor from static pairs).

### 1.4 Local versus global (FE) DIC

- **Hild & Roux (2012), "Comparison of local and global approaches to digital image correlation", *Exp. Mech.* 52, 1503-1519.** [doi:10.1007/s11340-012-9603-7](https://doi.org/10.1007/s11340-012-9603-7) ([HAL preprint](https://hal.archives-ouvertes.fr/hal-00750756))
  Compares subset DIC with finite-element (Q4) global DIC. Global DIC generally gives lower uncertainty at equal spatial resolution, because it enforces displacement continuity.
  *Relevance:* explains why continuity priors (global DIC, CNN smoothness) reduce noise, and also why they smear cracks.

### 1.5 SEM-DIC and HR-DIC on superalloys

- **Sutton et al. (2007), "Scanning electron microscopy for quantitative small and large deformation measurements. Part I: SEM imaging at magnifications from 200 to 10,000", *Exp. Mech.* 47, 775-787.** [doi:10.1007/s11340-007-9042-z](https://doi.org/10.1007/s11340-007-9042-z)
- **Sutton et al. (2007), "… Part II: Experimental validation for magnifications from 200 to 10,000", *Exp. Mech.* 47, 789-804.** [doi:10.1007/s11340-007-9041-0](https://doi.org/10.1007/s11340-007-9041-0)
- **Sutton et al. (2006), "Metrology in an SEM: theoretical developments and experimental validation", *Meas. Sci. Technol.*** ([HAL](https://hal.archives-ouvertes.fr/hal-01644898))
  Together these papers characterise two SEM artefacts: **time-dependent drift** (it accumulates along the raster, so it differs between lines and between images) and **static spatial distortion**. They correct both, drift from image sequences and distortion from rigid-motion calibration. After correction the residual errors are about ±0.01 px without noise.
  *Relevance:* real pairs will contain apparent strains caused by drift (line-wise shifts/shear). Our synthetic generator should add raster-drift artefacts, and our results must separate "true" strain from drift.

- **Kammers & Daly (2013), "Digital image correlation under scanning electron microscopy: methodology and validation", *Exp. Mech.* 53, 1743-1761.** [doi:10.1007/s11340-013-9782-x](https://doi.org/10.1007/s11340-013-9782-x)
  A practical SEM-DIC workflow: distortion correction, scan-time and dwell settings, and noise. SEM-DIC has high noise, and stress relaxation during long scans adds error.
  *Relevance:* SEM noise levels and line-scan artefacts must be part of our synthetic noise model.

- **Stinville et al. (2016), "Sub-grain scale digital image correlation by electron microscopy for polycrystalline materials during elastic and plastic deformation", *Exp. Mech.* 56, 197-216.** [doi:10.1007/s11340-015-0083-4](https://doi.org/10.1007/s11340-015-0083-4)
  Optimises SEM and DIC parameters for high-resolution strain measurement in a René-type **Ni-base superalloy**, where slip bands localise plasticity.
  *Relevance:* the closest material and imaging analogue. It gives realistic strain magnitudes and slip-band morphologies for our synthetic fields.

- **Vermeij et al. (2026), "Understanding strain localization in metallic materials: a review of high-resolution digital image correlation and related techniques", *Sci. Technol. Adv. Mater.*** [doi:10.1080/14686996.2026.2630488](https://doi.org/10.1080/14686996.2026.2630488)
  A recent review of SEM-based HR-DIC: experimental foundations, data processing, and correlation with microstructure, crystal plasticity and machine learning.
  *Relevance:* up-to-date context for HR-DIC on metals and the current role of ML.

---

## 2. Optical flow

### 2.1 Classical

- **Horn & Schunck (1981), "Determining optical flow", *Artificial Intelligence* 17, 185-203.** [MIT DSpace (AI Memo 572)](https://dspace.mit.edu/handle/1721.1/6337)
  A global variational flow: brightness constancy plus a smoothness regulariser. The result is dense but sensitive to noise and over-smooths discontinuities.
  *Relevance:* the conceptual analogue of global DIC, and why regularised methods blur cracks.

- **Farnebäck (2003), "Two-frame motion estimation based on polynomial expansion", SCIA 2003, LNCS 2749, 363-370.** [doi:10.1007/3-540-45103-X_50](https://doi.org/10.1007/3-540-45103-X_50)
  Models each neighbourhood with a local quadratic polynomial and solves for the displacement analytically, coarse-to-fine. It is available in OpenCV.
  *Relevance:* a very fast, training-free dense baseline (`cv2.calcOpticalFlowFarneback`).

- **Kroeger, Timofte, Dai & Van Gool (2016), "Fast optical flow using dense inverse search", ECCV 2016.** [arXiv:1603.03590](https://arxiv.org/abs/1603.03590), [doi:10.1007/978-3-319-46493-0_29](https://doi.org/10.1007/978-3-319-46493-0_29)
  Inverse-compositional patch search (Baker & Matthews) on a pyramid, dense aggregation and a variational refinement. It runs at 300-600 Hz on one CPU core.
  *Relevance:* DIS is essentially "fast IC-GN DIC plus densification". It is available as `cv2.DISOpticalFlow` and is a strong, fast, non-learned baseline.

### 2.2 Deep optical flow

- **Dosovitskiy, Fischer et al. (2015), "FlowNet: learning optical flow with convolutional networks", ICCV 2015.** [arXiv:1504.06852](https://arxiv.org/abs/1504.06852)
  The first end-to-end CNN flow (FlowNetS/FlowNetC), trained on the synthetic *Flying Chairs* dataset.
  *Relevance:* FlowNetS is the backbone of StrainNet. It shows that synthetic training transfers to real images.

- **Ilg et al. (2017), "FlowNet 2.0: evolution of optical flow estimation with deep networks", CVPR 2017.** [arXiv:1612.01925](https://arxiv.org/abs/1612.01925)
  Stacked FlowNets with warping and a dedicated small-displacement sub-network. Error is more than 50% lower than FlowNet.
  *Relevance:* the specific handling of small (sub-pixel) motion is relevant to us.

- **Sun, Yang, Liu & Kautz (2018), "PWC-Net: CNNs for optical flow using pyramid, warping, and cost volume", CVPR 2018.** [arXiv:1709.02371](https://arxiv.org/abs/1709.02371)
  Builds the pyramid, warping and cost volume into the network. It is 17 times smaller than FlowNet2.
  *Relevance:* a design pattern (warp, then local cost volume, then residual) for our small refinement CNN.

- **Teed & Deng (2020), "RAFT: recurrent all-pairs field transforms for optical flow", ECCV 2020.** [arXiv:2003.12039](https://arxiv.org/abs/2003.12039), [code](https://github.com/princeton-vl/RAFT)
  All-pairs 4D correlation volume and an iterative GRU update at a single high resolution (1/8 with convex upsampling).
  *Relevance:* our pretrained AI baseline (`torchvision.models.optical_flow.raft_large/raft_small`). Its iterative refinement is conceptually close to IC-GN. It was trained on natural/synthetic scenes, not on SEM textures, so a domain gap is expected for sub-pixel accuracy.

- **Xu et al. (2022), "GMFlow: learning optical flow via global matching", CVPR 2022.** [arXiv:2111.13680](https://arxiv.org/abs/2111.13680)
  Transformer features plus softmax global matching. One refinement step beats a 31-iteration RAFT.
  *Relevance:* the backbone idea later reused by DICTr (Sec. 3).

- **Huang et al. (2022), "FlowFormer: a transformer architecture for optical flow", ECCV 2022.** [arXiv:2203.16194](https://arxiv.org/abs/2203.16194)
  Tokenises the 4D cost volume and uses a transformer encoder and a recurrent decoder.
  *Relevance:* background only. It is too heavy for our time budget.

- **Wang, Lipson & Deng (2024), "SEA-RAFT: simple, efficient, accurate RAFT for optical flow", ECCV 2024.** [arXiv:2405.14793](https://arxiv.org/abs/2405.14793)
  Directly regresses the initial flow, uses fewer iterations and a ConvNeXt-RNN, and is trained with a **mixture-of-Laplace loss**, which gives a per-pixel uncertainty. It is at least 2.3 times faster than comparable methods.
  *Relevance:* its probabilistic (Laplace) output head is a direct template for our heteroscedastic refinement network.

- **Meister, Hur & Roth (2018), "UnFlow: unsupervised learning of optical flow with a bidirectional census loss", AAAI 2018.** [arXiv:1711.07837](https://arxiv.org/abs/1711.07837), [doi:10.1609/aaai.v32i1.12276](https://doi.org/10.1609/aaai.v32i1.12276)
  Photometric (census) loss plus forward-backward consistency that masks occlusions, with no ground truth needed.
  *Relevance:* the forward-backward consistency check as an uncertainty and crack mask, and an option for self-supervised fine-tuning on real SEM pairs.

---

## 3. Deep learning for DIC

- **Boukhtache et al. (2021), "When deep learning meets digital image correlation", *Opt. Lasers Eng.* 136, 106308.** [doi:10.1016/j.optlaseng.2020.106308](https://doi.org/10.1016/j.optlaseng.2020.106308), [arXiv:2009.03993](https://arxiv.org/abs/2009.03993), [code](https://github.com/DreamIP/StrainNet)
  **StrainNet**: a FlowNetS-derived CNN trained on synthetic speckle pairs with random, smooth sub-pixel displacement fields. It reaches DIC-like accuracy on Star images at a much lower run time. Strain comes from differentiating the predicted displacement.
  *Relevance:* the main precedent. Its key lesson is that the training-set displacement statistics (amplitude, spatial frequency) determine generalisation, so our generator must cover sub-pixel amplitudes and sharp features.

- **Boukhtache et al. (2023), "A lightweight convolutional neural network as an alternative to DIC to measure in-plane displacement fields", *Opt. Lasers Eng.* 161, 107367.** [doi:10.1016/j.optlaseng.2022.107367](https://doi.org/10.1016/j.optlaseng.2022.107367)
  A lighter StrainNet variant ("StrainNet-l"). A later review reports MAE of about 0.03 px for it; we did not check this figure against the paper.
  *Relevance:* evidence that a small network is enough for small-displacement speckle regression. This supports our "small refinement CNN" plan.

- **Wang et al. (2023), "StrainNet-3D: real-time and robust 3-dimensional speckle image correlation using deep learning", *Opt. Lasers Eng.* 158, 107184.** [doi:10.1016/j.optlaseng.2022.107184](https://doi.org/10.1016/j.optlaseng.2022.107184)
  Extends CNN-based correlation to stereo (3D-DIC) with a synthetic stereo dataset and a light CNN for sub-pixel disparity.
  *Relevance:* background only (we are 2D).

- **Yang, Li, Zeng & Guo (2022), "Deep DIC: deep learning-based digital image correlation for end-to-end displacement and strain measurement", *J. Mater. Process. Technol.* 302, 117474.** [doi:10.1016/j.jmatprotec.2021.117474](https://doi.org/10.1016/j.jmatprotec.2021.117474), [arXiv:2110.13720](https://arxiv.org/abs/2110.13720)
  Two CNNs, DisplacementNet and StrainNet. The strain is predicted **directly from images**, not by differentiating displacement, which improves strain under large, localised deformation. Trained only on synthetic data, with millisecond inference.
  *Relevance:* direct strain heads avoid noise amplification from differentiation. We weigh this against the risk of hallucinated strain, especially at cracks.

- **Wang & Zhao (2023), "DIC-Net: upgrade the performance of traditional DIC with Hermite dataset and convolution neural network", *Opt. Lasers Eng.* 160, 107278.** [doi:10.1016/j.optlaseng.2022.107278](https://doi.org/10.1016/j.optlaseng.2022.107278), [code](https://github.com/mfkiwl/DIC-Net)
  Argues that the **training-set design** (Hermite-interpolated random displacement fields) matters as much as the architecture. On DIC Challenge Star5 it reports a spatial resolution of 17.25 px and a noise level of 0.0136.
  *Relevance:* supports investing effort in our synthetic deformation generator (random smooth fields, multi-scale).

- **Duan et al. (2023), "Digital image correlation based on convolutional neural networks", *Opt. Lasers Eng.* 160, 107234.** [doi:10.1016/j.optlaseng.2022.107234](https://doi.org/10.1016/j.optlaseng.2022.107234)
  A separate CNN framework for DIC (also called "DIC-Net"), trained on synthetic speckle deformation.
  *Relevance:* a further data point that synthetic-trained CNNs reach sub-pixel accuracy on speckle. Note the name clash with Wang & Zhao.

- **Chi, Liu & Pan (2024), "Improving deep learning-based digital image correlation with domain decomposition method", *Exp. Mech.* 64, 575-586.** [doi:10.1007/s11340-024-01040-6](https://doi.org/10.1007/s11340-024-01040-6)
  A global stage removes large displacement and rotation, then a DL network estimates only the **small residual** in local sub-images. This overcomes the small-deformation restriction of DL-DIC.
  *Relevance:* strongly supports our hybrid design. A classical or pretrained-flow initial estimate is followed by a small CNN that predicts the residual after warping.

- **Zhou et al. (2025), "Transformer based deep learning for digital image correlation" (DICTr), *Opt. Lasers Eng.* 184, 108568.** [doi:10.1016/j.optlaseng.2024.108568](https://doi.org/10.1016/j.optlaseng.2024.108568), [code](https://github.com/mfkiwl/dictr)
  Recasts DL-DIC as GMFlow-style feature matching: transformer-enhanced features, global matching at 1/4 scale and refinement at 1/2.
  *Relevance:* evidence that optical-flow architectures transfer to DIC once retrained on speckle data.

- **Wang & Zhou (2024), "Unsupervised CNN-based DIC method for 2D displacement measurement", *Opt. Lasers Eng.* 174, 107981.** [doi:10.1016/j.optlaseng.2023.107981](https://doi.org/10.1016/j.optlaseng.2023.107981), [arXiv:2306.02234](https://arxiv.org/abs/2306.02234)
  Trains without labels by warping the deformed image back with the predicted field and minimising MSE plus a Pearson-correlation loss. Accuracy is comparable to supervised CNN-DIC.
  *Relevance:* a ZNCC-like photometric loss could be used to fine-tune on the real SEM pairs, where no ground truth exists.

- **Li, Zhou, Ma & Ma (2024), "Physics-informed neural network based digital image correlation method" (PINN-DIC).** [arXiv:2409.00956](https://arxiv.org/abs/2409.00956)
  A coordinate MLP maps (x, y) to u, trained per image pair with the DIC brightness-constancy residual as the loss. It handles irregular boundaries and non-uniform fields.
  *Relevance:* a per-pair optimisation alternative. It is too slow for "fast", but useful as a mesh-free regularised reference.

- **Chen, Lei, Zhang & Niu (2025), "Bayes-DIC Net: estimating digital image correlation uncertainty with Bayesian neural networks".** [arXiv:2512.04323](https://arxiv.org/abs/2512.04323)
  Builds training sets from random non-uniform B-spline displacement surfaces and keeps dropout active at inference (MC dropout) to output a per-pixel confidence on real unlabeled data.
  *Relevance:* the closest prior work to our uncertainty map. MC dropout is an alternative or complement to deep ensembles and heteroscedastic heads.

- **Gap noted:** we found **no** published DL-DIC work trained on, or validated against, SEM images in which the natural microstructure (such as γ/γ′) acts as the pattern. SEM HR-DIC with ML is reviewed by Vermeij et al. (2026), but there ML is used for analysis/correlation of results, not as the displacement estimator. This is the novelty space for our project.

---

## 4. Uncertainty in DIC and optical flow

### 4.1 DIC error theory and classical confidence

- **Wang, Sutton, Bruck & Schreier (2009), "Quantitative error assessment in pattern matching: effects of intensity pattern noise, interpolation, strain and image contrast on motion measurements", *Strain* 45(2), 160-178.** [doi:10.1111/j.1475-1305.2008.00592.x](https://doi.org/10.1111/j.1475-1305.2008.00592.x)
  Closed-form bias and variance of subset-matching displacements as functions of noise, interpolation, strain and contrast, validated against simulation and experiment.
  *Relevance:* gives the expected scaling σ_u ∝ σ_noise / sqrt(SSSIG). We can use it as a physics-based uncertainty to compare with learned uncertainty.

- **Pan et al. (2008)** (SSSIG, see Sec. 1.1) and **Pan (2009)** (ZNCC-ranked reliability, Sec. 1.1) provide the two classical per-subset confidence signals: an *a priori* texture-based one (SSSIG) and an *a posteriori* match-quality one (ZNCC or residual).

### 4.2 Deep predictive uncertainty

- **Lakshminarayanan, Pritzel & Blundell (2017), "Simple and scalable predictive uncertainty estimation using deep ensembles", NeurIPS 2017.** [arXiv:1612.01474](https://arxiv.org/abs/1612.01474)
  Ensembles of independently initialised networks, each trained with a proper scoring rule (Gaussian NLL). Their uncertainty is as good as or better than approximate Bayesian NNs.
  *Relevance:* our ensemble of small refinement CNNs (M = 3-5), with predictive variance = mean of aleatoric variances + variance of means.

- **Kendall & Gal (2017), "What uncertainties do we need in Bayesian deep learning for computer vision?", NeurIPS 2017.** [arXiv:1703.04977](https://arxiv.org/abs/1703.04977)
  Separates **aleatoric** uncertainty (input-dependent, learned through a heteroscedastic NLL/Laplace loss) from **epistemic** uncertainty (MC dropout/ensembles), for per-pixel regression.
  *Relevance:* our CNN outputs (u, v, log σ_u, log σ_v). Aleatoric σ should rise in textureless or noisy regions, epistemic σ in out-of-distribution regions such as cracks and real-data artefacts.

### 4.3 Optical-flow uncertainty

- **Wannenwetsch, Keuper & Roth (2017), "ProbFlow: joint optical flow and uncertainty estimation", ICCV 2017.** [arXiv:1708.06509](https://arxiv.org/abs/1708.06509), [doi:10.1109/ICCV.2017.133](https://doi.org/10.1109/ICCV.2017.133)
  Mean-field variational inference over energy-based flow. Uncertainty is the per-pixel marginal entropy, and it beats post-hoc confidence measures.
  *Relevance:* a principled probabilistic flow reference. Its evaluation methodology (sparsification) is what we adopt.

- **Ilg et al. (2018), "Uncertainty estimates and multi-hypotheses networks for optical flow", ECCV 2018.** [arXiv:1802.07095](https://arxiv.org/abs/1802.07095)
  Compares MC dropout, bootstrapped ensembles and multi-hypothesis networks for flow. **Bootstrapped ensembles** gave the best uncertainty, and a multi-hypothesis network matched them in a single pass. It evaluates with **sparsification plots** and the **oracle** curve. The area between them is what later work calls **AUSE** (area under the sparsification error).
  *Relevance:* our primary evaluation protocol for the uncertainty map. We remove the most uncertain pixels progressively, plot the EPE of the remaining ones, compare with the oracle (sorted by true error) and report AUSE.

- **Sundaram, Brox & Keutzer (2010), "Dense point trajectories by GPU-accelerated large displacement optical flow", ECCV 2010.** [doi:10.1007/978-3-642-15549-9_32](https://doi.org/10.1007/978-3-642-15549-9_32)
  Introduces the widely used **forward-backward consistency check**: a pixel is unreliable if |w_f(x) + w_b(x + w_f(x))|² exceeds α(|w_f|² + |w_b|²) + β.
  *Relevance:* a model-agnostic, training-free uncertainty proxy that applies to RAFT, Farnebäck, DIS and our CNN alike. It is expected to fire at cracks (where the deformation is not invertible) and at occlusions.

- **Meister, Hur & Roth (2018), UnFlow** (Sec. 2.2) uses the same forward-backward test as an occlusion mask inside the training loss.

---

## 5. Cracks and displacement discontinuities

- **Poissant & Barthelat (2010), subset-splitting DIC for discontinuous displacement fields, *Exp. Mech.* 50, 353-364.** [doi:10.1007/s11340-009-9220-2](https://doi.org/10.1007/s11340-009-9220-2), [lab page](https://barthelat-lab.mcgill.ca/SSDIC.html)
  When a subset straddles a discontinuity (detected through poor correlation), it is split into two parts that are correlated independently. This recovers displacement jumps and near-crack strains.
  *Relevance:* the classical fix our DIC baseline lacks. It explains why standard subsets give large errors and low ZNCC near cracks, which our uncertainty map should flag.

- **Réthoré, Roux & Hild (2007), "From pictures to extended finite elements: extended digital image correlation (X-DIC)", *C. R. Mécanique* 335, 131-137.** [doi:10.1016/j.crme.2007.02.003](https://doi.org/10.1016/j.crme.2007.02.003)
  Enriches a global FE-DIC basis with XFEM discontinuous (Heaviside) and crack-tip functions.
- **Réthoré, Hild & Roux (2008), "Extended digital image correlation with crack shape optimization", *Int. J. Numer. Meth. Eng.*** [doi:10.1002/nme.2070](https://doi.org/10.1002/nme.2070)
  Optimises the crack path to minimise the correlation residual.
  *Relevance:* X-DIC/XFEM-DIC is the reference for crack-aware global DIC. It is too heavy for us, but it motivates crack-aware synthetic fields (Heaviside jumps).

- **Bourdin et al. (2018), "Measurements of plastic localization by heaviside-digital image correlation", *Acta Mater.* 157, 307-325.** [doi:10.1016/j.actamat.2018.07.013](https://doi.org/10.1016/j.actamat.2018.07.013)
  **H-DIC**: subset DIC with a Heaviside-enriched shape function that captures sharp slip-band discontinuities in a polycrystalline **Ni-base superalloy** (René 88DT) imaged in the SEM. It quantifies slip amplitude where standard DIC smears it.
  *Relevance:* the most material-relevant discontinuity method. The same community and alloy class as our data. Heaviside-type synthetic jumps (slip steps, cracks) are realistic for our generator.

- **Cinar et al. (2017), "An autonomous surface discontinuity detection and quantification method by digital image correlation and phase congruency", *Opt. Lasers Eng.* 96, 94-106.** [doi:10.1016/j.optlaseng.2017.04.010](https://doi.org/10.1016/j.optlaseng.2017.04.010)
  Detects and measures crack openings from DIC displacement fields with phase congruency. It needs no strain threshold and is less noise-sensitive than strain-threshold methods.
  *Relevance:* a post-processing option to turn our displacement fields into crack maps, which we can compare against the uncertainty map.

- **"Element-deletion-enhanced digital image correlation for automated crack detection and tracking in lattice materials" (2026).** [arXiv:2604.20974](https://arxiv.org/abs/2604.20974)
  Uses the local DIC **correlation residual** as a damage indicator. Elements above a threshold are removed and the crack is tracked from them.
  *Relevance:* supports using the photometric residual |I_ref(x) − I_def(x + u)| (computable for any method, AI included) as a crack and unreliability indicator.

---

## 6. Comparison table

Accuracy figures are those reported by the cited sources on their own benchmarks. They are **not** directly comparable across rows. "n/r" means not reported in the material we checked.

| Method | Type | Sub-pixel accuracy reported | Speed | Handles discontinuities | Link |
|---|---|---|---|---|---|
| Subset DIC, ZNCC + IC-GN (Pan 2013; Ncorr) | Classical local, iterative | Typically ~0.01 px level on good speckle (Pan 2009 review; DIC Challenge) | Slow-moderate (CPU, per-subset iterations) | No; large errors near cracks unless subset splitting | [doi](https://doi.org/10.1007/s11340-013-9717-6) |
| Subset splitting DIC | Classical local | As subset DIC away from crack | Slower than DIC | **Yes** (jumps measured) | [doi](https://doi.org/10.1007/s11340-009-9220-2) |
| H-DIC (Heaviside) | Classical local, enriched | Quantifies slip amplitude at sharp discontinuities | Slower than DIC | **Yes** (designed for slip bands/cracks) | [doi](https://doi.org/10.1016/j.actamat.2018.07.013) |
| Global FE-DIC (Hild & Roux) | Classical global | Lower uncertainty than local DIC at equal resolution | Moderate | No (continuous basis); X-DIC adds enrichment | [doi](https://doi.org/10.1007/s11340-012-9603-7) |
| X-DIC | Global + XFEM | n/r | Slow | **Yes** | [doi](https://doi.org/10.1016/j.crme.2007.02.003) |
| Farnebäck | Classical dense flow | n/r for sub-pixel metrology | Very fast (OpenCV CPU) | No (smooths) | [doi](https://doi.org/10.1007/3-540-45103-X_50) |
| DIS | Classical dense flow (inverse search) | Competitive on flow benchmarks | 300-600 Hz on 1 CPU core | Partially (patch-based, variational refinement smooths) | [arXiv](https://arxiv.org/abs/1603.03590) |
| RAFT | Deep flow (iterative, all-pairs) | State of the art on Sintel/KITTI at release (not sub-pixel metrology) | Fast on GPU | Partially (sharp motion boundaries on natural scenes) | [arXiv](https://arxiv.org/abs/2003.12039) |
| SEA-RAFT | Deep flow + Laplace uncertainty | Competitive, ≥2.3× faster than mainstream methods | Fast on GPU | Partially; outputs uncertainty | [arXiv](https://arxiv.org/abs/2405.14793) |
| StrainNet | Deep DIC (FlowNetS) | DIC-comparable on Star images | Much faster than DIC (GPU) | No (trained on smooth fields) | [doi](https://doi.org/10.1016/j.optlaseng.2020.106308) |
| StrainNet-l (lightweight) | Deep DIC, small CNN | MAE ~0.03 px (as reported by a later review) | Fast | No | [doi](https://doi.org/10.1016/j.optlaseng.2022.107367) |
| Deep DIC | Deep DIC (displacement + direct strain) | Consistent with commercial DIC | Milliseconds | Better than DIC for large localised strain | [doi](https://doi.org/10.1016/j.jmatprotec.2021.117474) |
| DIC-Net (Wang & Zhao) | Deep DIC, Hermite training set | Star5: spatial resolution 17.25 px, noise level 0.0136 | Fast | n/r | [doi](https://doi.org/10.1016/j.optlaseng.2022.107278) |
| DL-DIC + domain decomposition | Hybrid (global + DL residual) | n/r here | Fast | n/r | [doi](https://doi.org/10.1007/s11340-024-01040-6) |
| DICTr | Transformer DIC | n/r here | Fast (GPU) | n/r | [doi](https://doi.org/10.1016/j.optlaseng.2024.108568) |
| Unsupervised CNN-DIC | Self-supervised CNN | Comparable to supervised CNN-DIC (conference version MAE ≈0.07 px) | Fast | n/r | [doi](https://doi.org/10.1016/j.optlaseng.2023.107981) |
| PINN-DIC | Per-pair physics-informed MLP | Comparable to DL-DIC on non-uniform fields | Slow (per-pair training) | n/r | [arXiv](https://arxiv.org/abs/2409.00956) |
| Bayes-DIC Net | Deep DIC + MC dropout | n/r here; outputs confidence | Fast | Flags low confidence | [arXiv](https://arxiv.org/abs/2512.04323) |

---

## 7. Implications for our design

1. **The baseline must be a correct IC-GN.** Use a ZNCC integer search (or an FFT cross-correlation initial guess), then IC-GN with an affine (first-order) warp and bicubic interpolation, following Pan et al. 2013 and Ncorr. Report the subset size, step and strain window as the iDICs guide asks. Sweep fractional shifts to expose interpolation bias (Schreier 2000) for **every** method, not only DIC.

2. **Use a hybrid "initialise, warp, refine" AI design, not a from-scratch network.** Chi, Liu & Pan (2024) show that DL-DIC works best on the small residual left after a coarse alignment. Our small CNN should take (I_ref, I_def warped by an initial flow from RAFT, DIS or Farnebäck) and predict δu plus log σ. This keeps it in the sub-pixel regime it can be trained for, and lets it correct the domain gap of pretrained flow on SEM textures.

3. **The synthetic generator is the main lever** (StrainNet; DIC-Net; Bayes-DIC Net). Warp real γ/γ′ SEM crops (not artificial speckles) with a mix of: rigid translation (including pure sub-pixel), uniform shear and tension, random smooth fields (B-spline or Hermite, several spatial frequencies, Star-like sinusoids for resolution), and **Heaviside discontinuities** (cracks and slip steps, as in H-DIC and X-DIC). Add SEM-specific artefacts: Poisson/Gaussian noise, line-wise raster drift and slight scan distortion (Sutton 2007; Kammers & Daly 2013). Keep a held-out set with crack geometries not seen in training.

4. **Report metrology metrics, not only EPE.** Per method, report displacement bias and std on rigid sub-pixel shifts (a noise floor), RMSE/EPE on smooth fields, strain RMSE after identical differentiation, spatial resolution on a Star-like field (DIC Challenge), behaviour in a band around cracks, and run time. This makes the AI-versus-DIC comparison credible.

5. **Strain: differentiate the displacement consistently across methods.** Use the same local least-squares plane fit or Savitzky-Golay window for DIC and AI outputs, so that strain differences reflect the displacement quality and not the post-processing. Deep DIC's direct strain head is a possible extension but risks hallucinated strain, so we will document it rather than rely on it.

6. **Uncertainty map: combine three cheap, complementary signals and validate them with sparsification/AUSE.** The signals are (a) heteroscedastic aleatoric σ from the CNN's Gaussian/Laplace NLL (Kendall & Gal; SEA-RAFT), (b) an ensemble spread over M = 3-5 small CNNs (Lakshminarayanan; Ilg 2018, where ensembles were best), and (c) forward-backward consistency error (Sundaram 2010), which also works for the pretrained RAFT, DIS and Farnebäck. Validate on synthetic data with sparsification curves against the oracle (AUSE) and with calibration (fraction of |error| < kσ), and report specifically whether the high-uncertainty pixels coincide with cracks.

7. **Also give classical confidence baselines** (SSSIG, Pan 2008; the ZNCC and photometric residual of the converged DIC, Pan 2009). If a learned σ does not beat these on AUSE, we report that honestly as a negative result.

8. **Treat cracks as regions to flag, not regions to measure.** Standard subset DIC and smooth-prior networks both smear discontinuities (Poissant & Barthelat; Hild & Roux). Our deliverable is to detect where the field is unreliable (FB inconsistency, residual, ensemble disagreement), with the residual-based crack indicators (Cinar 2017; residual-based element deletion) as the reference. Implementing subset splitting or H-DIC is optional extra work.

9. **Real SEM pairs: no ground truth, so use consistency checks.** Compare AI against DIC agreement maps, forward-backward closure, photometric residual after warping, and rigid-drift sanity (subtract a fitted affine or line-wise drift before interpreting strain). Self-supervised fine-tuning with a ZNCC/Pearson photometric loss (Wang & Zhou 2024; UnFlow) is a stretch option if the synthetic-to-real gap is large.

10. **Claim novelty carefully.** We found no published DL-DIC validated on SEM images in which the natural γ/γ′ microstructure acts as the pattern, with a validated per-pixel uncertainty. This is our contribution, framed as a fast screening tool alongside HR-DIC (Stinville 2016; Vermeij 2026), not as a replacement for its metrology.
