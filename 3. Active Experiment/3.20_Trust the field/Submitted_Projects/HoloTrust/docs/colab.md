# Google Colab

The badge opens the HoloTrust demo (`notebooks/02_trust_the_field.ipynb`). The starter's own walkthrough is `notebooks/01_getting_started.ipynb`; the steps below were written for it and apply to both.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Alif1831/HoloTrust/blob/main/notebooks/02_trust_the_field.ipynb)

## Run the notebook

1. Click **Open in Colab**, then **File → Save a copy in Drive**.
2. Select **Runtime → Run all**. Setup installs the public starter and reuses your checkout on reruns, preserving edits.
3. Inspect the CPU example: phase reconstruction, uncertainty, acquisition decisions and the plot.
4. Set `RUN_PUBLIC = True` to run the experimental vacuum pair. Allow roughly 300 MB of disk space for the 82 MB archive, extracted TIFFs and results.
5. Save your notebook and download `results-export.zip` with the final cell.

## Optional GPU

For the PyTorch Fourier example or your own neural model, choose **Runtime → Change runtime type → GPU**, then rerun setup. Set `RUN_GPU_EXAMPLE = True` to compare the PyTorch operation with NumPy. It uses CUDA when available and CPU otherwise.

NumPy/SciPy stay on CPU. Your neural model and tensors must explicitly use the GPU. The notebook leaves the existing PyTorch/CUDA installation in place. GPU availability and usage limits vary; see the [Colab FAQ](https://research.google.com/colaboratory/faq.html).

## Save and restart

Colab runtime files are temporary. Saving the notebook to Drive saves its cells and outputs; download the result ZIP and any edited Python files separately before disconnecting.

Rerun setup after a runtime restart. It preserves existing checkouts and completed downloads. If you deliberately switch local checkouts after importing the package, restart the kernel first so imports use the selected code.

## Troubleshooting

- **Code download fails:** check the runtime's internet connection and retry, or use the [local installation](../README.md#run-locally).
- **The checkout location contains unrelated files:** save them, then choose a fresh runtime. Setup preserves existing files.
- **Zenodo is unavailable:** wait and retry; the [public-data commands](../README.md#public-experimental-data) also work locally.
- **No GPU:** leave the optional GPU cell disabled. The complete baseline runs on CPU.

Follow the [evaluation protocol](evaluation.md) when comparing methods.
