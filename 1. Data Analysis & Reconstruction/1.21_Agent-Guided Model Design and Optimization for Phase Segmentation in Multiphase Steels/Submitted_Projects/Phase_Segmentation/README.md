# Microscopy Hackathon 3 — Team Workspace

Shared reference for our team of 4 (Group 6). Source: https://kaliningroup.github.io/mic_hackathon_3/ and its subpages (read 2026-12-15).

## Most important

- **Deadline: Thu Dec 17, 11:59 PM EST**
- **Submit:** a ~2-min video, a 1–2 page summary, and a GitHub link. Everything must be fully open.
- **Judged on:** domain understanding, physical significance, solution robustness
- **Challenges:** Miro board, https://miro.com/app/board/uXjVH5mMH78=/
- **Team size:** no limit stated, so 4 is fine.

## Folder map

| Path | What's in it |
|---|---|
| [topic/](topic/README.md) | **Our challenge (1.21)**: everything we know, sorted by source (Miro, GitHub, Zenodo, paper, contact) |
| [docs/challenges.md](docs/challenges.md) | All 64 challenges from the Miro board (full text in `Microscopy Hackathon 3.csv`) |
| [docs/how-it-works.md](docs/how-it-works.md) | How to pick a challenge, the Slack channels, the Miro team card |
| [docs/schedule.md](docs/schedule.md) | Dates, daily agenda, timeline |
| [docs/team-and-rules.md](docs/team-and-rules.md) | Team size, eligibility, code of conduct, registration |
| [docs/submission-and-judging.md](docs/submission-and-judging.md) | What to submit, judging, a submission checklist |
| [docs/prizes.md](docs/prizes.md) | All sponsor prizes |
| [docs/after-hackathon.md](docs/after-hackathon.md) | Papers, running code on real microscopes |
| [docs/links.md](docs/links.md) | Every useful URL in one place |
| [docs/project-report.md](docs/project-report.md) | **The whole project in one page:** what we built, what the agent runs showed, what we changed in the harness and why, what is still open |
| [docs/harness-v3.md](docs/harness-v3.md) | Agent harness v3.0.0: how to run B2 and B3, what a run writes, how to change it |
| [tools/digital-twins.md](tools/digital-twins.md) | The 4 microscope simulators |
| [tools/claude-api.md](tools/claude-api.md) | Claude API credits, setup, models, code examples |
| [tools/valency-mcp.md](tools/valency-mcp.md) | Valency MCP: lets AI assistants search scientific papers |
| [tools/compute-and-data.md](tools/compute-and-data.md) | Compute (Colab/Kaggle), datasets, starter material |

## Setup and running experiments (challenge 1.21)

**On the TU Wien hub, one command** sets up everything (PyTorch for the V100, the packages, the data, a 1-epoch GPU smoke test). It's safe to rerun:

```bash
git clone https://github.com/andreisticlaru/microscopy-hackathon-3 && cd microscopy-hackathon-3
bash scripts/setup_hub.sh
```

It ends with the `export` line to paste into every new terminal.

**By hand, or on a laptop:** install PyTorch **first and separately**. The V100 on the hub needs the cu126 build:

```bash
pip install --user torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install --user --no-deps --force-reinstall torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install --user -r requirements.txt
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
# expect: 2.14.1+cu126 0.29.1+cu126 True
```

The hub already has its own torchvision, built for CUDA 13.2. A plain `pip install torch torchvision` keeps it, and every run then fails with "PyTorch and torchvision were compiled with different CUDA major versions". Install the matching torchvision explicitly, as above.

On a laptop without a GPU, use `--index-url https://download.pytorch.org/whl/cpu` for torch instead. For the data, see [`scripts/standin_data/README.md`](scripts/standin_data/README.md).

Point the code at the data (layout: `src/mh3/data.py`), then run one try per command, from the repo root:

```bash
export MH3_DATA=~/mh3data MH3_SPLIT=$PWD/data/splits/split_v2.json
python scripts/run_experiment.py --track smoke --max-epochs 1 --no-log   # 1-minute check
python scripts/run_experiment.py --track B0 --seed 0                     # one B0 run, ~10 min
python scripts/summarize_track.py --track B0                             # mean and std over seeds
pytest -q                                                                # tests, CPU only
```

## Trained weights and demo (T13)

**Try it:** open [`notebooks/demo.ipynb`](notebooks/demo.ipynb) on Colab, Kaggle, the hub or a laptop, and run all cells. It downloads the trained weights from this repo's GitHub Releases, segments three sample validation fields (`data/sample/`) and shows the prediction, the ground truth, an error map and the martensite fraction.

**From the command line,** with any model folder (`weights.pt` + `config.json`):

```bash
python scripts/predict.py --model <model_dir> --out predictions/ image1.png image2.png
```

This writes a label map, a coloured phase map and `fractions.csv` (martensite and ferrite area fraction per image).

**Publishing weights** (R16). On the hub, pack a run folder into a bundle with a model card and checksums:

```bash
python scripts/package_weights.py --run ~/results-split-v2/runs/<run_id> --name <bundle-name>
```

Download `<bundle-name>.zip`, then attach it to a release:

```bash
gh release create <bundle-name> <bundle-name>.zip --target dev --title "<title>" --notes-file <bundle-name>/MODEL.md
```

The notebook loads the release named in its `RELEASE` variable.

## Still unknown (check Slack)

- How and where to submit. The page says only that the procedure "will be updated soon".
- The challenge details, which are only on the Miro board.
- Whether extra cloud compute will be offered. The organizers are "exploring sponsorships".
