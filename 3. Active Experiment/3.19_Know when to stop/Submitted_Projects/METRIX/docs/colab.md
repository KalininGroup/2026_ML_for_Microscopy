# Run in Google Colab — METRIX

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dFRYXlab/METRIX/blob/main/notebooks/01_getting_started.ipynb)

- **Starter walkthrough:** `notebooks/01_getting_started.ipynb` (the mechanics below; synthetic demo by default, set `USE_PUBLIC_DATA = True` for the 48-image starter data).
- **Frozen METRIX v1 results:** `notebooks/02_METRIX_v1_results.ipynb` displays the committed frozen outputs in `results/v1_outer/` without refitting or reading labels.

1. Open the notebook and choose **File → Save a copy in Drive**.
2. Select **Runtime → Run all** for the default synthetic demo. Setup downloads the project and installs its dependencies automatically.
3. Set `USE_PUBLIC_DATA = True` and rerun from that cell for the experimental data.

Rerunning setup reuses the existing checkout and preserves your edits.

## Data

The public subset contains **48 images: 12 registered regions from three specimens, with four views each**. Its download transfers about **290 MiB** and prepares common 1024-pixel crops. Allow at least 1 GB of disk space and several minutes. The default synthetic demo is much smaller.

If Zenodo refuses partial retrieval, the downloader stops. Retry later or use an existing archive as described in [the data guide](../data/README.md). A completed dataset is reused in the same runtime. The public data are CC BY 4.0; retain attribution when sharing derived data.

## Optional GPU

The supplied NumPy/SciPy baseline uses CPU. For your own neural-network model, select **Runtime → Change runtime type → GPU**, reconnect and rerun setup. The notebook reports the available PyTorch device; move your model and tensors to that device explicitly.

GPU availability and session limits vary. A CPU runtime is sufficient for the starter. See [Google's Colab FAQ](https://research.google.com/colaboratory/faq.html).

## Save your work

The final cell creates a results ZIP containing metrics, plots and environment/commit metadata. Set `DOWNLOAD_RESULTS = True` to download it through the browser. Synthetic and experimental results use separate folders.

Save the edited notebook in Drive and download results before disconnecting: runtime files are temporary. Save any Python source files you changed as well.

See [baseline results](baseline-results.md) for the public-data comparison and [evaluation](evaluation.md) for the scoring protocol.
