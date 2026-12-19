# Can a literature-guided research agent improve a steel phase-segmentation model as well as a researcher?

**Team Ferrite & Furious**: Hendrik Balbach, Paolo Maldini Nangue Kenfack, Arthur Mbougeka, Blasius Fornge

MIC Hackathon 3 (Kalinin Group), Challenge 1.21 · [Summary](https://docs.google.com/document/d/1Bw0iC5tiQmK_Rw5gbFki9tmcLqFf9dS_MRDY3xtz-aQ/edit?usp=sharing) · [Video](https://drive.google.com/file/d/1DbSZ61LXVEXBundh0WHeDSgR0UTNZUGG/view?usp=sharing)

**Answer: yes. Researcher-led development (B1), a single-LLM agent (B2) and task-dependent LLM selection (B3) all reach the same test mIoU, 0.889, which is +0.005 over the common baseline B0. B1 needed 915 person-minutes of researcher effort; the agents needed $2–4 of LLM cost and no logged researcher time.** B3 matched B2 for 46 % less LLM cost.

![Final results](report/figures/b_final.png)

## Background

[Challenge 1.21](docs/challenge-1-21-brief.md) asks whether a literature-guided research agent can design and improve deep-learning methods for phase segmentation in SEM images of multiphase steels. Our steel is DP800: hard martensite islands in a soft ferrite matrix. The martensite area fraction largely sets its strength, so the phase maps must be accurate and reproducible. Tuning a segmentation model by hand is slow and depends on the person.

Starting from a common baseline (B0), we compare researcher-led development (B1), a single-LLM agent (B2) and task-dependent LLM selection (B3), and report segmentation accuracy, phase-area-fraction error, researcher effort, execution time and LLM resource use.

## Method

![Architecture](report/figures/architecture.png)

1. **① Frozen harness and common baseline.** Data loading, training loop, metrics and logs are identical for all variants (git tag `v-freeze`). A variant may only edit its own `config.yaml` and `model.py`. The internal-test set is sealed with a SHA-256 manifest.
2. **② Literature-guided loop per try.** Summarise past tries → search papers (Semantic Scholar) → plan one change to architecture, training or hyperparameters, with a cited paper → write code → train in a sandbox → keep or discard. A try is kept only if it beats the best validation mIoU so far.
3. **③ Who does each step.** This is the only difference between the variants:

| | Who changes the model | How |
|---|---|---|
| **B0** baseline | nobody | U-Net, ResNet34 encoder (ImageNet), cross-entropy + Dice, never tuned |
| **B1** researcher-led | three team members | every change must come from a published paper ([notes](variants/b1_human/NOTES.md)) |
| **B2** single-LLM agent | Claude Fable 5.2 | one model summarises, searches, plans and writes code |
| **B3** task-dependent LLM selection | Fable 5.2 plans, Opus 5.5 codes, Haiku 5.5 summarises and searches | same loop and prompts as B2 |

Same budget for all: 8 tries, 50 epochs, at most 15 min per try (Colab T4), LLM cost cap $50 per variant. Data: the DP800 benchmark of [1], 171 SEM image–mask pairs (the brief says 170; Zenodo has 171 and we keep all), split 144 training / 20 validation / 7 internal-test, with ferrite, martensite and ignore labels; damage pixels are set to ignore ([data details](docs/data.md)).

## Results

Best configuration of each variant, retrained with seeds 0, 1, 2 (mean ± std); each of these models is scored once on the 7 sealed internal-test images. The table covers every quantity the challenge asks for.

| Variant | Segmentation accuracy: test mIoU | IoU martensite | Dice martensite | Phase-area-fraction error (pp) | Researcher effort (min) | Execution time (GPU min) | LLM resource use (calls, cost) |
|---|---|---|---|---|---|---|---|
| B0 baseline | 0.884 ± 0.003 | 0.840 ± 0.003 | 0.913 ± 0.002 | 1.65 ± 0.20 | 0 | 30.9 | 0, $0 |
| B1 researcher-led | 0.889 ± 0.001 | 0.846 ± 0.001 | 0.917 ± 0.001 | 1.38 ± 0.14 | 915 | 96.0 | 0, $0 |
| B2 single-LLM agent | 0.889 ± 0.002 | 0.846 ± 0.003 | 0.916 ± 0.002 | 1.09 ± 0.03 | 0 | 125.9 | 32, $3.74 |
| B3 task-dependent LLMs | 0.889 ± 0.000 | 0.847 ± 0.000 | 0.917 ± 0.000 | 1.50 ± 0.07 | 0 | 103.9 | 32, $2.01 |

Phase-area-fraction error = mean absolute error of the martensite area fraction per image. Researcher effort = logged time. B0 is untuned, so it has no researcher effort; in B2 and B3 the agents ran autonomously, and the time for setup and monitoring was not recorded. Tries kept: B1 2/8, B2 3/8, B3 3/8. Full table: [report/comparison.md](report/comparison.md). Figures: [report/figures/](report/figures/).

- **Segmentation accuracy:** B1, B2 and B3 gain the same +0.005 test mIoU over B0. The gain is small but stable over seeds.
- **Phase-area-fraction error:** all three improve on B0 (1.65 pp); B2 is best with 1.09 pp.
- **Cost–quality tradeoff:** same quality, very different cost. B1 took 915 person-minutes (3 people, about 5 hours each); the agents cost $3.74 and $2.01 in LLM use. All three used 3 to 4 times the execution time of B0.
- **Task-dependent LLM selection:** B3 matches B2 for 46 % less LLM cost; the strongest model was only needed for planning.
- **Reproducibility:** library versions are pinned in `uv.lock`, and `scripts/seal_test_set.py` reports OK: the 14 test files match `test_set.sha256`, no test image is among the 164 training/validation images, and each variant was evaluated on test exactly 3 times (once per final seed).

What was kept:
- **B1:** MicroNet-pretrained encoder [2], mirror test-time augmentation [3].
- **B2:** test-time augmentation, scSE decoder attention [4], affine augmentation.
- **B3:** Lovász-Softmax loss, scSE attention [4], boundary-weighted cross-entropy [5].

Both agents found scSE attention on their own. Every hypothesis, cited paper, LLM call and cost is logged in `logs/<variant>/`, including the discarded tries.

### Phase maps: a good and a bad internal-test image

![Good example: test image 26](report/figures/e_test_26.png)

**Good (test image 26):** compact martensite islands with clear contrast. All variants reach 95.3–96.1 % pixel accuracy, and the martensite fraction is within 0.6 pp of the truth for every seed.

![Bad example: test image 25](report/figures/e_test_25.png)

**Bad (test image 25):** pixel accuracy drops to 90.8–92.3 %, and here the agents are worse than B0. Every variant overestimates the martensite fraction, by 1.0 to 3.9 pp. The models fill the thin ferrite channels between neighbouring martensite islands, so the islands merge into larger blocks; B3 also marks a ferrite region in the lower right corner as martensite. In materials terms, the blurred phase boundaries add hard phase that is not there: a model-based strength estimate would be too high, and merged islands hide the island size and spacing that matter for damage.

## How to run

Training needs a GPU; we used a Colab T4 (notebooks in `notebooks/`). Everything else runs on a laptop.

```bash
uv sync                                    # exact versions from uv.lock (pip: pip install -r requirements.txt && pip install -e .)
uv run python scripts/prepare_data.py      # data/raw (in git) -> data/processed, labels 0/1/255
uv run python scripts/check_data.py        # class shares and leakage check between the splits
uv run python tests/test_metrics.py        # 6 hand-computed tests of the frozen scoring code
uv run python -m steelseg.train --variant b0 --dir variants/b0_baseline   # train one variant (GPU)
uv run python -m agent.loop --variant b2   # run an agent, b2 or b3 (GPU + ANTHROPIC_API_KEY)
uv run python report/final_eval.py --variants b0 b1 b2 b3                 # 3 seeds + test evaluation (GPU)
uv run python report/make_report.py        # comparison table + figures from logs/
uv run python report/make_architecture.py  # architecture figure
uv run python scripts/seal_test_set.py     # test set unchanged, no extra test use
```

`make_report.py` rebuilds the table and figures a–d from the committed logs alone. The per-image test panels (`e_test_*.png`) also need the model predictions in `outputs/`. Weights of the seed-0 models of B0–B3: [release v-final](https://github.com/Afanyi/steel-agent/releases/tag/v-final); with them the test predictions and panels can be regenerated. Do this in a separate copy of the repo: every test evaluation adds a line to `logs/<variant>/test_results.jsonl`, which the seal check counts. The API key is read from the environment (Colab Secrets in the notebooks) and is never stored in code.

## Repository

| Path | What |
|---|---|
| `src/steelseg/` | frozen data loading, training, metrics, logging |
| `variants/` | each variant's final `config.yaml` + `model.py`; for the agents also the files of every try |
| `agent/` | agent loop, LLM calls with cost logging, paper search, sandbox |
| `logs/<variant>/` | every try, decision, LLM call and test result |
| `report/` | final evaluation, comparison table, figures |
| `data/raw/{train,val,test}/` | 171 image–mask pairs, split 144 / 20 / 7 |
| `docs/` | [challenge brief](docs/challenge-1-21-brief.md), [data](docs/data.md), [team decisions](docs/decisions.md) |

## Limitations

- Only 20 validation and 7 test images, and one run of 8 tries per variant. Single tries use one seed, so differences of about 0.002 mIoU are noise.
- One steel, one data source. Scores are not comparable to the source paper [1] (nnU-Net, 3 classes including damage, different split).
- B1 is one team of three, so a sample of one. Setup and monitoring time for B2 and B3 was not recorded.
- The agent code was changed after the freeze to make B2 and B3 runnable; both use the identical version ([docs/decisions.md](docs/decisions.md)).

## Transparency

- **Existing work:** the dataset and paper [1], `segmentation_models_pytorch`, the U-Net + ResNet34 baseline design, the MicroNet weights [2].
- **New:** the frozen harness, the agent loop, the B0–B3 comparison and all logs.
- **AI assistance:** the harness and agent code were written with Claude's help. In B1 the team chose the hypotheses and made every keep/discard decision; paper search, paper checking and implementation were done with AI assistance (Claude).

## References and licence

1. S. Medghalchi et al., *Materials & Design* 243, 113031 (2024), [doi:10.1016/j.matdes.2024.113031](https://doi.org/10.1016/j.matdes.2024.113031). Data: [Zenodo 11224127](https://zenodo.org/records/11224127), CC BY 4.0.
2. J. Stuckner, B. Harder, T. M. Smith, *npj Computational Materials* 8, 200 (2022), [doi:10.1038/s41524-022-00878-5](https://doi.org/10.1038/s41524-022-00878-5).
3. F. Isensee et al., nnU-Net, *Nature Methods* 18, 203–211 (2021), [doi:10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z).
4. A. G. Roy, N. Navab, C. Wachinger, scSE, MICCAI 2018, [doi:10.1007/978-3-030-00928-1_48](https://doi.org/10.1007/978-3-030-00928-1_48).
5. O. Ronneberger, P. Fischer, T. Brox, U-Net, MICCAI 2015, [doi:10.1007/978-3-319-24574-4_28](https://doi.org/10.1007/978-3-319-24574-4_28).

Code: [MIT licence](LICENSE), © Ferrite & Furious team. Data: the images and masks in `data/raw/` come from [1] ([Zenodo 11224127](https://zenodo.org/records/11224127)) and remain under CC BY 4.0. Challenge 1.21 was set by SKKU.
