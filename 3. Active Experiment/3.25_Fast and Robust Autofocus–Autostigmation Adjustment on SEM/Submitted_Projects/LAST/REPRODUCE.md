# Reproduce the LAST results

[Return to the project overview](README.md)

## Reference results

| Public label | Arm ID | Cap 25 exact % / count / mean scans | Cap 50 exact % / count / mean scans |
|---|---|---|---|
| Classical | `history` | 17.42 / 772 / 18.13 | 26.78 / 1,265 / 20.15 |
| Classical + Reserve | `verified` | 28.61 / 1,375 / 18.61 | 33.75 / 1,671 / 20.83 |
| Learned | `L` | 23.21 / 969 / 18.96 | 30.62 / 1,293 / 27.98 |
| Learned + Reserve | `L+E` | 41.19 / 1,718 / 18.80 | 48.80 / 2,058 / 27.87 |
| LAST | `L+E+F` | 55.61 / 2,417 / 24.30 | 70.49 / 3,125 / 48.67 |

Percentages weight the eight volumes equally. Counts and mean scans pool all starts; the pooled LAST rate at cap 25 is 56.37%. The arm IDs are the identifiers used in the evidence files and on the command line.

## Controllers and stopping rules

- **Classical** (`history`) runs the upstream quadratic line search on Tenengrad sharpness. It reuses saved scores instead of rescanning a setting, pays for a return to its final candidate when needed, then stops.
- **Classical + Reserve** (`verified`, historical C+E2) runs the same search. If it stops with a scan still available, or requests a scan when only one remains, the controller ranks all acquired frames by the first feature channel (`steer_lmin_s2`) and pays one scan to return to the best before stopping. It therefore also intervenes at ordinary stops, not only at the cap.
- **Learned** (`L`) is a gradient-boosted DAgger policy imitating the upstream shortest-path oracle over acquired-frame features. Its STOP is final, and an episode that reaches the cap without stopping is truncated.
- **Learned + Reserve** (`L+E`) honours the policy's STOP. If the policy still wants to move at cap minus one, it returns to the best acquired frame and stops.
- **LAST** (`L+E+F`) masks STOP until cap minus one and then always applies the reserve, using the full budget.

In every reserve, staying at the best frame needs no move, and moving back costs one scan. Ties keep the setting acquired first. Learned moves change one axis by one or two steps; a reserve return may jump several axes.

## Offline checks and installation

From a checkout, with Python 3.14 (the frozen replay environment) and [uv](https://docs.astral.sh/uv/):

```powershell
uv sync --locked --extra dev
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest
uv run --no-sync python -m last verify
uv run --no-sync python -m last stats --check
```

These checks need no simulator, dataset or model deserialization. They check the packaged reference files against pinned SHA-256 fingerprints, verify all 77,184 arm records (nine arms, both caps, 4,288 paired fold-0 starts each), validate 13,122 complete `vol_20` traces against the saved per-row digests and regenerate the statistics. `stats --output path.json` writes the regenerated statistics to a new file. The tests include missing and intentionally corrupted evidence, and the command exits nonzero on any verification error or missing input. The observation-layout tests need NumPy from the `replay` extra and are skipped without it.

With pip instead, create an isolated environment and call its interpreter directly:

```powershell
py -3.14 -m venv .venv
.venv/Scripts/python.exe -m pip install ".[replay,dev]"
.venv/Scripts/python.exe -m last --help
```

The installed command is also available as `last`. The offline checks import only the standard library. The `replay` extra supplies the pinned CPU dependencies; `uv sync --locked --extra replay --extra dev` installs exactly the versions in `uv.lock`. PyTorch is needed only for the optional transfer experiment.

## Reproduce on the recorded simulator

Provide two local inputs: the official `SEM-FASTGym_v1.0.zip` from the [versioned Zenodo record](https://doi.org/10.5281/zenodo.25042491) (SHA-256 `2d639973944f99e5e3b1583fceb8c7b4bda495ad13b53484b8b1b4d4bcc23886`), and the upstream source at revision `95d5048c8623050ba747a8a16940952c23c87350`. The source archive used for the recorded results, `SEM-FASTGym-main.zip`, has SHA-256 `472b4baf50719e1aa5a462c5175bde7c57c62be33f3d6a8270a495b6f4ed778c`. A freshly downloaded [pinned GitHub source ZIP](https://github.com/zzy-kevin/SEM-FASTGym/archive/95d5048c8623050ba747a8a16940952c23c87350.zip) can have different archive bytes; pass it to `prepare-source` with `--allow-repacked`. Either way, the file list and every member's SHA-256 are checked against `src/last/assets/source-files.json` before extraction.

With both inputs in the current directory and the pip environment above:

```powershell
$py = ".venv/Scripts/python.exe"
& $py -m last prepare-source SEM-FASTGym-main.zip benchmark-source
& $py -m pip install --no-deps ./benchmark-source
& $py -m last prepare-data SEM-FASTGym_v1.0.zip benchmark-data --volumes vol_20
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
& $py -m last replay benchmark-data vol20-smoke.jsonl.gz --stride 83 --workers 4
& $py -m last replay benchmark-data vol20.jsonl.gz --workers 4
& $py -m last compare vol20.jsonl.gz
```

By default, replay runs the five arms in the table at both caps. The complete `vol_20` run covers 7,290 episodes. Use `--arms fresh center history hill hill_history verified L L+E L+E+F` for all nine recorded arms. To cover the whole of official fold 0, run `prepare-data ... --volumes all` into a new destination, then `replay ... --volumes all`. The five default arms then cover 42,880 episodes. After a failed run, the part files stay beside the output for diagnosis; retry under a new output name.

Before running, replay checks the installed simulator source and the frozen model bytes. It then compares each episode's ordered events, frame identifiers, requested and acquired settings, termination and charges with the frozen evidence by stable key; only wall time is excluded. For a mismatch on `vol_20`, it reports the first differing event. Other volumes are compared by per-episode fingerprint. The compact records came from the original frozen ledgers. The `verified` traces were reconstructed from the paid history prefix and checked against the saved C+E2 outcomes. Original ledger and source fingerprints are in `evidence/`.

## Accounting and limits

The simulator charges the reset, every new acquisition request and every return that moves. Cached scores provide observations but do not move the microscope. A request beyond the recorded grid and its two-step rendered margin charges a scan, returns no frame and ends the episode. In that case the simulator's final distance refers to the rejected request, while the ledger's last acquired setting stays at the last returned frame. The model, margin 2 and seed 17 are frozen.

At cap 25, the Classical arm visits the target in 1,441 starts and Classical + Reserve in 1,375: intercepting the final scan removes 66 first visits. At cap 50 both reach 1,671. The zero-loss comparison holds only between LAST and Learned + Reserve; against Classical, LAST loses 287 starts at cap 25.

Official fold 0 is held out by volume, but it shares acquisition dates with the training volumes and was viewed across variants. Development date groups informed method selection. Performance on unseen specimens and on a live instrument is unmeasured.

## Development experiments

These optional drivers live in `experiments/` and run from the checkout root with the replay environment. The commands below use frozen features, models or predictions and perform no training.

```powershell
& $py -m experiments.stopping stopping-recomputed.json
& $py -m experiments.anisotropy rich anisotropy-recomputed.json
& $py -m experiments.scrambling experiments/tables scrambled-tables
& $py -m experiments.anisotropy placebo scrambling-recomputed.json --tables scrambled-tables
& $py -m experiments.transfer.evaluate G1 transfer-G1-recomputed.json
```

- `stopping` replays early (`L+E`) and full-budget (`L+E+F`) stopping on the three development date groups at cap 25 and checks each group against `evidence/development/historical-stopping.json`. Boundary exits go from 255 to 256, 194 to 194 and 14 to 14. Mean scans rise from 20.06 to 24.20 averaged over the three groups, or from 20.91685 to 24.32111 pooled over starts. With early stopping in G1, 2,124 of 4,763 starts stop wrongly before the reserve, with a median of 11 scans.
- `dagger`, `anisotropy`, `scrambling`, `recognition` and `reserve` retain the development paths. The frozen DAgger fit used 32 training volumes, seed 0, 3 rounds, 6,000 starts per round and 60 model iterations. The directional and orientation-scrambled variants were controls. Recognition fitting requires classical development ledgers. Feature tables can be regenerated with `python -m experiments.tables --help`. The default checks refit no model.
- `transfer` retains the scratch and DeepFocus-pretrained CNN jump comparison: code, saved predictions, paired results and wheel provenance, with 6,000 fine-tuning steps per arm per group. Recorded group-mean exact stops are 35.38% for the reference, 34.20% from scratch and 34.24% pretrained. Neither was promoted. The comparison used one seed, limited pretraining and one injected jump, so it does not generalize to transfer learning at large. Development frames and DeepFocus pairs can be regenerated with `python -m experiments.transfer.frames --help` and `python -m experiments.transfer.prepare --help` from separately supplied public inputs. The CNN driver, `python -m experiments.transfer.jump --help`, needs a separate PyTorch environment. Raw DeepFocus data, caches and CNN checkpoints are not included.
- `noise` retains the recorded-grid sharpness check and a synthetic Gaussian noise sweep. The expert setting is the unique `steer_lmin_s2` maximum in 39 of 40 recorded grids; `vol_35` is the exception. That label agreement motivates the reserve on this benchmark but is not a measure of live performance. Regenerate it with `python -m experiments.noise output.json development-data benchmark-data` after preparing both splits.

## Presentation materials

- `presentation/figures/` holds the shared figures as SVG, PDF and 300 dpi PNG, together with the plotted data and a manifest of source hashes. To regenerate them into a new folder with the replay environment, run `python -m last.figures OUTPUT_DIR`. The matched-case micrograph figure comes from `python presentation/case_figure.py presentation/assets OUTPUT_DIR`.
- `presentation/assets/` holds three verified vol_20 episodes at cap 25 with their WebP micrographs. `presentation/export_cases.py` re-renders each frame through the pinned simulator and keeps it only when its SHA-256 matches the frozen trace.
- `presentation/twin/` is the earlier replay-only page: it replays two controllers side by side, synchronized by paid scans. `python presentation/twin/build.py OUTPUT_DIR` assembles a folder that can be served from any subpath.
- `presentation/workstation/` is the Digital Twin: you can focus the vol_20 grid by hand, run any of the five controllers in the browser, or compare two runs. `parity.mjs` checks the browser controllers against all 7,290 frozen vol_20 episodes; see its README for the export and build steps.
- `notebooks/LAST.ipynb` checks the evidence, recomputes the statistics and figures, and inspects one episode. It needs only Python 3.11 or newer, matplotlib and Pillow, with no dataset, GPU or model loading.
- `presentation/video/` holds the ManimGL source, narration captions and Digital Twin captures for the explainer video.
- `presentation/summary/` holds a PDF copy of the two-page summary.
- `paper/` holds the research paper: LaTeX source, compiled PDF, the figures it uses and the plotting script.

## License and attribution

The original LAST code is released under the [MIT License](LICENSE). SEM-FASTGym code is MIT-licensed by its authors ([UPSTREAM-LICENSE](UPSTREAM-LICENSE)), and the SEM-FASTGym v1.0 data is CC BY 4.0. See [ATTRIBUTION.md](ATTRIBUTION.md) for data, code and DeepFocus credits, and [evidence/lineage.json](evidence/lineage.json) for the historical file hashes and arm mapping.

