# Step 22 — PCA + LDA (Aspirin a/c indexing ambiguity)
Exploratory run of 664 original TIFFs, using the reciprocal basis/calibration derived from the supplied aspirin CIF in Step 02. Hypothesis B corresponds to the earlier pseudosymmetry operator (h,k,l) → (l,-k,h) applied to hypothesis A, not an independent phase.
    
## Reproduce (CPU only)
Extract the ZIP into a new directory. Copy the original raw.zip (not included, ~122 MB) into raw_input/raw.zip, retaining its original TIFF names and hierarchy. In a Python environment with numpy, scipy, pandas, Pillow, scikit-learn and matplotlib:
    
    python -m pip install numpy scipy pandas pillow scikit-learn matplotlib
    python batch22/step22.py

Run from the extracted directory, not from batch22. Included data are snapshots of prior pipeline outputs, not ground truth. NO GPU or network server required. Tested with numpy 2.3.5 and scikit-learn 1.8.0. The script does not overwrite original TIFFs and writes only batch22 outputs.
    
## Experimental structure
1. Raw unsupervised PCA on radial annulus intensity statistics, log pixel quantiles and spot summaries from all 664 TIFFs. This measures variation; it is not a classifier of a/c.
2. Paired geometry: use only observed prior accepted centroids with common, provisional A/B HKL. Local projected templates use prior detector calibration and rotation fits. Held-out reciprocal orbits are evaluated using a linearized rigid-orientation and translation refit of the other orbits. Not a completely independent indexing trial: initial templates and correspondences depend on earlier experimental fits.
3. Ten symmetric signed residual features (position, radial, tangential, pair-distance, robust, and radial-shell differences). Derived distances are correlated measurements, not independent new data. Three competitors: logistic classifier on a single standardized geometry SSE difference, LDA on all ten features, and PCA (95% retained training variance) + LDA. Standardization/PCA fit only on training groups. Exchange A/B names in the training data for symmetry.
4. Simulate controls around each local CIF-derived template (A/B truth known by construction), 24 paired draws per template per scenario. Ideal Gaussian centroid noise 0.15 px per coordinate; stress = orbit-sign-flipped affine residual + 0.35 px Gaussian noise + random common affine calibration distortion (diagonal ±0.3%, shear ±0.2%). Models fitted to stress controls from other frame groups; five-fold GroupKFold by frame. Repeated synthetic draws from one template are not independent physical observations. Ideal results are extrapolation to lower noise. No dynamical diffraction intensities used for supervised classification; experimental intensities are only included as descriptive raw PCA features.
5. Actual predictions are out-of-group synthetic-model scores. Report stable95 only if all nominal, crossfit and six affine calibration variants favor the same branch with a model score >=0.95. This is an exploratory rule, not a calibrated confidence interval. Pilot frames 53/99 excluded from learning/conditional evaluation (included in raw PCA). Exact null uses identical templates to test implementation symmetry; this is an algebraic control, not an independent experimental test.
    
## Outputs
- tiff_pca.csv + tiff_pca_loadings.csv: descriptive PCA for all 664 TIFFs.
- frame_results.csv: all frames, including non-evaluable ones, conditional per-method probabilities and robustness screen.
- synthetic_predictions.csv: known-label control predictions (no experimental truth).
- summary.json: results and limitations.
- Step22_PCA.png: visualization.
    
Do not export a new HKL, intensity, or orientation on this basis. No external experimental labels or independent ASTAR results are available to certify a/c accuracy. A future independent test can use paired kinematical structure-factor features with proper electron scattering, thickness/PED dynamical simulations, and experimental validation.
