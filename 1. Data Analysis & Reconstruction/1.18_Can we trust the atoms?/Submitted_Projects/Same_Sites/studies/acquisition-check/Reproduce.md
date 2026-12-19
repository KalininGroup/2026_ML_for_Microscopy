# Reproduce the additional measurement checks

Use a fresh folder and copy the Python files from this study into it. Keep the saved outputs for comparison. Set ASROOT to the absolute path of the Same Sites repository. Use one numerical thread for OpenMP and BLAS. For the earlier stack and controlled shifts we used Python 3.12.12, NumPy 2.2.6, SciPy 1.18.1 and Pillow 13.0.0. The S2 prediction and scoring environment used Python 3.12.14, NumPy 2.5.1, SciPy 1.18.0, scikit-learn 1.9.0, Pillow 12.3.0 and PyTorch 2.13.0 with CUDA. See [the earlier input setup](../uncertainty/Reproduce.md) for the detector versions, stack and weights. The standard-library audit works in the supplied directory without those packages.

## Earlier stack

Place the earlier converted stack in a sibling folder named `Pm-118/external/stack.npy` relative to the new working folder. The source [Vasudevan and Duscher series](https://zenodo.org/records/8190744) and the conversion are described in the earlier setup. Use the existing repository's detector and fitting tables.

```sh
python -I -B fit.py
python -I -B calibration.py
```

The position and radius code uses the original study's matched identifiers for scoring. The detector-based input features use all eligible cells first. The fitted trajectories in the noise diagnostic use earlier fitted peak positions as initialization, so they cannot estimate independent detection rates. The within-frame neighbor comparison excludes every shared detected site. The permutation of fitted radii preserves the per-frame marginal radius distribution.

## New S2 acquisition

Use [Zhang et al.](https://doi.org/10.18126/1H93-N56I), [file description](https://data.materialsdatafacility.org/mdf_open/zhang_nrr_stem_v1.1/Readme.txt) and the public ParameterTest folder in RawData. The included acquisition script downloads the two streams and their metadata. Only S2_2 is used. Place the original ParticleLocSeg localization weights in `inputs/weights_localization_model.pth` and model definition in `inputs/ParticleLocSeg/models.py`. Activate the PyTorch environment and run the commands below from the new folder.

```sh
python -I -B get_mdf.py
python -I -B external_sto.py predict
python -I -B external_sto.py score
```

The SER parser is specific to the verified little-endian v528 2D unsigned 16-bit layout. Source and companion hashes are in [the input record](External.lock.json). File structure reference is [RosettaSciIO’s TIA reader](https://github.com/hyperspy/rosettasciio/tree/main/rsciio/tia). The image decoder checks every header. Predictions precede reference fitting. The `zhang/sealed` folder in the archive contains derived coordinates, bounds and data hashes. The raw series stays outside the repository. The conditional loss includes linked proposals irrespective of five-site identity. A failed Jacobian fit uses a within-frame median scale. The rows record that substitution.

## Controlled shifts

Save the public [PARADIM record](https://data.paradim.org/doi/mjbn-ym63/) HTML as `catalog/paradim.html` inside the working folder. The retrieval script reads the published TIFF links. Alternatively, download the three source TIFFs directly to the destinations in [the manifest](independent/manifest.json) and copy that manifest alongside them. The file names are f2.tif, f3.tif and f5.tif. No source pixels are bundled.

```sh
python -I -B get_frames.py
python -I -B motion.py
python -I -B check_stem.py
```

Skip the download step for a local copy. Preserve the hash-locked source files. A hash recorded at download supports later reproduction. It does not replace a provider-issued checksum. The acquisition time, protocol records and script hashes document local order, not third-party preregistration. The numerical summaries are reproducible checks of these data, not a certificate of physical accuracy.
