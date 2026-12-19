# External validation · PTO to PZT transfer

This supplementary evaluation tests the simulator-selected policy on one independent public PZT field. All model fitting uses the three PTO simulator maps. The external protocol records the policy, thresholds and hashes of the fitted models before the PZT field is scored. [PZT notebook](../external_pzt_validation.ipynb) · [Data provenance](../data/README.md) · [Agar et al.](https://doi.org/10.1038/s41467-019-12750-0)

## Reproduce

Activate a Python 3.12 environment and run these commands from the checkout or the extracted ZIP. On Windows, a short virtual environment path helps accommodate the filenames installed by JupyterLab.

```text
python -m pip install -r requirements-lock.txt
python -m pip check
python -m ipykernel install --sys-prefix --name mexpsimu --display-name "Python (mexpsimu)"
python -m micnovelty external --download --output results/reproduced/external
python -m notebook external_pzt_validation.ipynb
```

The command validates the published MD5 of `Data.mat` (91.3 MB). To reuse an existing file, pass `--input PATH` in place of `--download`. The notebook reads the published tables in `results/external/`. To show the new run in the notebook, change `output` in the first code cell to `Path("results/reproduced/external")`. The archive supplies the frozen simulator selection and the published transfer results. Model hashes fingerprint the serialized objects within a run. Use the dataset hash and the per-episode tables to compare runs. [Zenodo data record](https://doi.org/10.5281/zenodo.1482091) · [Transfer report](../results/external/results.md)

## Interpretation

In the mixed-fault scenario, the selected policy accepted fewer injected artifacts than GP without quality control (10.00 vs 20.40 per episode). Maximin achieved higher opening discovery AUC (0.196 vs 0.159). The comparison uses coordinates and requested curves, one recorded cycle per pixel, and simulated faults. The published reference maps describe switching observables. This is evidence from a single external field with no real remeasurements. [Results and protocol](../results/external/results.md)
