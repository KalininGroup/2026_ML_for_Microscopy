# Training code of AtomDuo

These are the exact scripts that trained the two networks shipped in `weights/`. They ran as jobs on our cloud account (AWS SageMaker, one NVIDIA A10G GPU, PyTorch 2.6, Python 3.12), reading the challenge data from a private bucket (`RESULTS_BUCKET`) where we had stored the official files prepared with the challenge starter. They are kept as a faithful record; they are not packaged to run elsewhere without that setup.

| File | Role |
|---|---|
| `train_atoms.py` | One training run: data, simulated noise, loss, optimiser, evaluation on `ladder` validation |
| `cadena_job.py` | Chains several runs on one machine. The `directo` and `huecos` plans produce AtomDuo |
| `classic_job.py`, `boot.py` | Data download and preparation with the official starter (commit `cd3a286`), shared helpers |
| `filters.py` | Simple filters used by the noise model and the checks |
| `ext_archs.py`, `archs.py` | Network definitions (Restormer, ResUNet, NAFNet, U-Net and others for the same-recipe comparison) |

## The recipe
Shared by every network in the same-recipe comparison (`B` in `cadena_job.py`):

```
--arch restormer --loss atoms --lam 0.03 --defects 0.8 --scan 0.7 --white 0.5 --plus lacunaridad --mu 0.1
```

- **Data:** the 6000 least noisy of the 10 000 `training` images, used as clean targets. New noise is drawn at every step.
- **Noise (`--scan 0.7 --white 0.5`):** Poisson counting with a random dose of 1.5 to 150 counts per unit intensity per pixel (log-uniform), read noise, and either the horizontal scan trace measured on the real series or even background grain (half of the images).
- **Columns removed and moved on purpose (`--defects 0.8`)**, so that the network does not complete the lattice by habit.
- **Loss (`--loss atoms --lam 0.03`):** similarity to the clean image plus penalties for lost, invented and moved columns; a small lacunarity term (`--plus lacunaridad --mu 0.1`).

## The chain that produced AtomDuo
| Step | Run | Arguments beyond the recipe | Output |
|---|---|---|---|
| 1 | `m_restormer` | `--iters 8000` | Cleaning network, synthetic only |
| 2 | `d_mapa` | `--target mapa --iters 8000` | Heatmap network (one identical spot per column), synthetic only |
| 3 | `d_mapa_fis` | `--target mapa --init d_mapa --lr 2e-4 --iters 2500 --real 1 --fis 1` | Adds unlabelled real frames: some rows are hidden and must be explained by a physical model (Gaussian columns on a background, with counting noise) |
| 4 | `h_limpia` (shipped) | `--init m_restormer --lr 2e-4 --iters 2500 --rh 1` | Fine-tuned against repainting: columns erased (or shifted) by hand in unlabelled real frames; the network before fine-tuning is the teacher elsewhere |
| 5 | `h_mapa` (shipped) | `--target mapa --init d_mapa_fis --lr 2e-4 --iters 2500 --real 1 --fis 1 --rh 1` | Same, for the heatmap network |

Steps 2–3 are the `directo` plan and steps 4–5 the `huecos` plan of `cadena_job.py`. Real frames used, always without labels: `in_situ` frames 0–109 and `grain_boundary` frames 0–15. Never `particle_1`, the ten `experimental` images, `wei` or `ladder` test.

The two outputs are combined at inference, without further training, in `method/network.py`: each output is normalised and the two are averaged.

## Training cost
About 51 minutes for each 8000-step Restormer run on one A10G; the fine-tuning steps are shorter (2500 steps).
