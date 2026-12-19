# SEM Autofocus Playground

**Challenge 3.25: fast and robust autofocus and autostigmation for scanning electron microscopy**

An interactive dashboard that runs in your browser. Pick a real recorded specimen and a blurry
starting setting, then watch each autofocus method decide, image by image, how to reach sharp
focus and correct astigmatism. Every image it sees is a real micrograph from
[SEM-FASTGym V1.0](https://doi.org/10.5281/zenodo.25042491): 40 focus-stigmation volumes and 25,346
images from a Hitachi SU7000 SEM, each scored against an expert's optimum.

## Quick start (about 10 minutes, most of it the download)

You need **git**, **Python 3.12 or newer**, an internet connection and about **6 GB of free disk**
(2.7 GB zip, 2.6 GB unpacked). Tested on Linux; macOS should work the same way.

**1. Clone the repository** (a normal clone: the playground reads code pinned on the team's branches)

```bash
git clone https://github.com/koandgo/sem-afas-workbench.git
```

```bash
cd sem-afas-workbench
```

**2. Make a Python environment** (either one)

```bash
python3 -m venv .venv && source .venv/bin/activate
```

or, with conda:

```bash
conda create -n afas python=3.12 -y && conda activate afas
```

**3. Install the packages** (CPU only, no GPU needed)

```bash
pip install -r playground/requirements.txt
```

**4. Download the images** (2.7 GB from Zenodo, checksum verified, unpacked into `data/sem_fastgym_v1`)

```bash
python playground/get_data.py
```

Already have SEM-FASTGym somewhere? Skip this step and add `--data /path/to/sem_fastgym_v1` to the next command.

**5. Start the dashboard**

```bash
python playground/serve.py
```

Your browser opens at `http://127.0.0.1:8765/`. The first start takes a few seconds longer while it
copies the team's code into `playground/vendor/` and fetches the benchmark's RL agent (about 1 MB).
Stop it with Ctrl+C.

**Optional:** `pip install torch` enables one extra method, Kohen's "trained search, then climb"
(it uses a GPU when one is present). Everything else runs without it.

## A tour of the dashboard

| Page | What to try |
|---|---|
| **Home** `/` | Links to every page. |
| **Watch a search** `/ui/cube/` | Choose a specimen, click a blurry start, pick a method and press play. The cube shows every focus (Z) and stigmator (X, Y) setting; the black panel shows only what the method has seen, the green panel reveals the expert's answer. Arrow keys step, space plays or pauses. |
| **How Fourier Focus works** `/ui/dfd-explained/` | Our focus-from-defocus method explained step by step on real images. |
| **Results** `/ui/results/` | Success rate, images used and compute time for every method, on training and held-out specimens, with charts you can set. |
| **Presentation** `/ui/present/` | The slides from our video, live. Arrow keys move, F goes full screen. |
| **First version** `/ui/baseline/` | The page as it was on 17 December 2026, kept for comparison. |

**How to read it:** the maps show microscope settings, not places on the sample. Every cell is the
same field of view at a different focus and stigmator setting. A run is **exact** when the method
stops on the expert's setting. **Images used** counts every image the method asked for, including
the start.

## The methods

| Method | Who | Idea |
|---|---|---|
| Hocus Focus (formerly BO-Focus) | Kohen | Bayesian search with no training; stops when no neighbour is likely to be sharper |
| Probe-jump v4 | Jess | Learned direction model jumps toward focus, then a local finish |
| Fourier Focus | Kyle | Estimates defocus from the image's frequency content and jumps there |
| RL agent | SEM-FASTGym benchmark | The benchmark's pretrained PPO agent, as a baseline |
| BEACON | SEM-FASTGym benchmark | Gaussian-process Bayesian optimisation baseline |

More versions are in the dropdown on the "Watch a search" page. Exact sources, pinned commits, limits
and fairness rules are in [playground/README.md](playground/README.md).

**Before quoting a number,** read [playground/reports/splits.md](playground/reports/splits.md): it says
which specimens each method was trained or tuned on. The RL agent's published model saw all 40
specimens, so its live scores are optimistic.

## Sharing it on a network

```bash
python playground/serve.py --host 0.0.0.0 --port 5000 --no-browser
```

Anyone who can reach this computer opens `http://<its address>:5000/`. With Tailscale, `--tailscale`
listens on the tailnet address only.

## Troubleshooting

- **"SEM-FASTGym images not found"**: run `python playground/get_data.py`, or pass `--data FOLDER`
  pointing at the folder that holds `volumes.csv` and `vol_01` ... `vol_40`.
- **"Commit ... is not in this clone"**: run the `git fetch origin <branch>` line it prints. This
  happens after a shallow or single-branch clone.
- **"This search needs PyTorch"**: only Kohen's trained search needs it; `pip install torch`, or pick
  another method.
- **Port in use**: the server tries the next 19 ports and prints the one it used, or pass `--port N`.
- **Check an install**: with the server running, `python playground/check.py` runs every method once
  and prints a table.

## Repository layout

| Path | Contents |
|---|---|
| `playground/` | The dashboard: `serve.py` (server), `methods.py` (adapters around each method), `ui/` (pages), `reports/` (scores and write-ups), benchmark and training scripts |
| `playground/kyle_dfd/` | Fourier Focus |
| `src/sem_afas/`, `tests/`, `docs/`, `notebooks/` | The original workbench scaffold and baseline results |
| `data/` (not committed) | The SEM-FASTGym images, from `get_data.py` |

The team's experiments live on their own branches (`koandgo/*`, `jmgerac/*`); the playground copies
the exact commits it uses.

## Team

Kohen (koandgo), Jess (jclmb7), Kyle (12buntu).

Data: SEM-FASTGym V1.0, CC-BY 4.0, [doi:10.5281/zenodo.25042491](https://doi.org/10.5281/zenodo.25042491).
Benchmark code: [zzy-kevin/SEM-FASTGym](https://github.com/zzy-kevin/SEM-FASTGym).
