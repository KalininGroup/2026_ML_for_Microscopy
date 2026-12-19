# Know when to stop: an SEM acquisition agent for carbide fractions in HCCI

Microscopy Hackathon 3, challenge 3.19 ("Know when to stop"). Team MicroSapiens: Jorge Reig Calatayud, Miguel Baeza Sánchez, José Francisco Cánovas Cerezo, Luis Álvarez Mira, Carmen Vidal Amorós, Jesús Ortiz Perona. See also [Use of AI tools](#use-of-ai-tools).

**In one sentence.** We put Claude in charge of the acquisition decision, measured it carefully, and it lost to the trivial control "always buy the good scan". A simple abstention gate (`high_gate@2/3`: buy `bse_high`, abstain if calibrated P(ok) < 2/3) beat that control in both rounds (+0.49 vs +0.44, +0.40 vs +0.32), mostly by rejecting near-noise VEGA3 images. Same 12 regions and 3 specimens in both rounds: **suggestive, not conclusive** (round-2 gap +0.08, 95 % CI [−0.19, +0.38]; see [Robustness](#robustness-of-the-high_gate-result-post-hoc-2026-12-17)).
Everything here is reproducible from the scripts. The full lab notebook is [`BITACORA.md`](BITACORA.md); it records every number, decision and correction with its date (header times there are approximate; git commit times are authoritative, see PREREG §11). It and the pre-registration were written in Spanish and translated to English before publication; the Spanish originals are kept verbatim in [`docs/original_es/`](docs/original_es).

## The problem

We want the **area fraction of eutectic carbides** in SEM images of high-chromium white cast iron (HCCI). For each region the controller:
1. always starts with the cheapest view, `bse_low`;
2. may buy more views, each costing dwell (µs) × pixels;
3. must end by **accepting** a fraction or **abstaining**.

A wrong accepted answer (more than 5 pp from the reference mask) is worse than abstaining. The challenge asks whether an agent can learn *when to stop*.

- **Data.** [Zenodo 21931379](https://zenodo.org/records/21931379): 3 specimens (as-cast and two 980 °C heat treatments) × 4 regions × registered views. The full dataset re-images the same 12 regions under about 60 instrument conditions: 4 SEMs, 3 kV, BSE/SE/InLens detectors and 2 dwell times.
- **Rules followed.**
  - Folds are by specimen. Nothing from the held-out specimen (images or masks) is used to train or tune anything: thresholds, gates, calibrators, prompts.
  - At evaluation time, images come only through the starter's `Replay`.
  - Tolerance, objective, grids, seeds and the LLM test set were **pre-registered before any test inference** ([`eval/PREREG_domain_shift.md`](eval/PREREG_domain_shift.md)).
  - Not everything is pre-registered. Post hoc and exploratory analyses (`high_gate` in round 1, the per-fold look at round 2, the robustness tables) are labelled as such where they appear.

## Main result: the starter's standard evaluation (declared primary result)

A U-Net (resnet34, 1 channel) ensemble: 5 seeds × 8 dihedral test-time augmentations, giving a fraction plus uncertainty (std across members, uncertain pixels). Configs are frozen in [`seg/configs/`](seg/configs).

| method | MAE, `bse_low` (pp) | MAE, `bse_high` (pp) | regions within 5 pp |
|---|---:|---:|---:|
| starter: training mean | 14.26 | – | – |
| starter: fitted threshold / Otsu | 20.06 / 15.67 | 20.97 / 14.41 | – |
| **U-Net `subset_v1`** (starter subset only) | **2.37** | **1.34** | 12/12 |
| U-Net `full_v1` (full dataset minus the held-out specimen) | 1.81 | 1.25 | 12/12 |

- The extra images used by `full_v1` are listed per fold in `results/inventory/extra_images_by_fold.csv` (482-486 images).
- **Honest consequence.** With this segmenter, the decision problem in the standard setting is nearly trivial. Accepting `bse_low` always gives 0 wrong stops at full coverage, so no policy (LLM or not) can improve on that. We report it as found and did not change the tolerance.
- **Uncertainty is informative.** Spearman(std, |error|) = 0.64 on cross-fit data and 0.63 on test, with one notable exception (below).

![segmentation](figures/seg_subset_v1.png)

## Extension: instrument domain shift (pre-registered, 512 px tiles)

To give the decision problem real content, every region is tiled into 512 px tiles under **other microscopes and voltages**: 544 episodes in total. A segmenter trained only on Helios NanoLab at 10 kV then faces real shift.

All rules are calibrated **only on cross-fit predictions of the training specimens**. The utility per episode is:
- +1 if accepted within 5 pp;
- −2 for a wrong stop;
- 0 for abstaining;
- minus λ·cost/C, with λ = 0.1.

Values are macro-averaged over specimens. The `llm_subset` column covers 48 shifted episodes, one per region and tile.

| policy (U@λ=0.1) | in-domain tiles | shifted (496) | llm_subset (48) |
|---|---:|---:|---:|
| always `bse_low` (subset_v1) | +0.50 | −0.29 (MAE 12.2 pp, 43 % wrong stops) | −0.20 |
| always `bse_high` (subset_v1) | +0.77 | **+0.25** | **+0.44** |
| rule_policy (grid of 960, cross-fit) | +0.45 | +0.22 | +0.18 |
| **calibrated_rule** (logistic P(ok) + myopic value of information) | **+0.81** | +0.20 | +0.34 |
| oracle best view (not feasible) | +0.93 | +0.74 | +0.80 |

Findings:
- **In domain, knowing when to stop works.** The calibrated rule beats every control, including the equal-cost random control.
- **Under instrument shift, both pre-registered rules lose to the trivial `always_high` control.** The calibrator was fit with single-specimen models. With `subset_v1` it is too cautious; with `full_v1` it becomes over-confident. What fails to transfer is mostly the *view choice*: the same calibrator, used only as an abstention gate on `bse_high` (`high_gate`, below), does better than `always_high`.
- **Training on the full dataset mitigates the shift.** `bse_low` MAE under shift drops from 12.2 pp to 5.1 pp ([figure](figures/domain_shift_full_v1.png)).

![domain shift](figures/domain_shift_subset_v1.png)

**Post hoc, designed after seeing test (reported separately, never as the main result).**
- The rule `high_gate@t` buys `bse_high` and abstains if the pre-registered calibrator gives P(ok) < t.
- At the untuned break-even t = 2/3 it reaches +0.43 / +0.49 (shifted / llm_subset) with `subset_v1`, and +0.50 / +0.53 with `full_v1`. That beats `always_high`.
- What failed in the calibrated rule was mostly *which view to buy*, not the abstention gate ([figure](figures/posthoc_high_gate.png)).

## The LLM agent (Claude)

- **Loop.** A manual tool-use loop with the Anthropic SDK ([`agent/agent.py`](agent/agent.py)), one conversation per episode.
- **Tools:**
  - `request_view` (through `Replay`);
  - `segment` (ensemble fraction, std, uncertain pixels and the calibrated P(ok));
  - `compare_views`;
  - `look` (vision: the tile, the predicted carbide tinted red, and the ensemble disagreement map);
  - `literature` (cached notes from Valency, with citations);
  - `decide`.
- **Context.** All context comes **only from training specimens**: the segmenter's training conditions, reference fractions of similar training regions, and the cross-fit accuracy of each view at this microscope and voltage.
- **Prompt.** It includes microscopist heuristics. Where a heuristic conflicts with measured accuracy, the prompt says to trust the measurement. This happens with the "never use SE with Vilella" heuristic: with this U-Net, SE high is the best view on the 980 °C specimens in cross-fit.
- **Pre-registered test.** `llm_subset`, λ = 0.1, 3 repetitions. Ablations: no vision, no literature, no metadata. Sonnet 5.5 on the dev split (training specimens only), Opus 5.5 for the final run.
- **Success criterion.** Beat the best LLM-free rule (+0.34 with `subset_v1`). We will also report against `always_high` (+0.44) and, with its post hoc label, `high_gate@2/3` (+0.49), because beating only the pre-registered rules would be a weak claim.

### Agent result (pre-registered test, reported as it came out)

48 shifted episodes, λ = 0.1, mean over 3 repetitions with [min, max]. Utility is macro-averaged over specimens. Total measured API cost: 26.85 USD.

| run | U@0.1 | coverage | wrong stops |
|---|---:|---:|---:|
| **Opus 5.5, full agent** | **+0.42** [+0.33, +0.53] | 0.76 | 8 % |
| Opus, no vision | +0.44 [+0.39, +0.46] | 0.58 | 1 % |
| Opus, no literature | +0.33 [+0.21, +0.42] | 0.78 | 11 % |
| Opus, no metadata | +0.26 [+0.26, +0.28] | 0.74 | 15 % |
| Sonnet 5.5, full agent | +0.41 [+0.38, +0.46] | 0.61 | 3 % |
| best LLM-free rule (**pre-registered bar**) | +0.34 | | |
| always `bse_high` | +0.44 | | |
| `high_gate@2/3` (post hoc, designed after test) | +0.49 | | |

What this shows:
- **The agent clears the pre-registered bar on average, but it does not beat the trivial `always_high` control.** The worst repetition sits at the bar. With `full_v1` the picture is the same: +0.40 against a bar of +0.28 and `always_high` at +0.51.
- **Where the agent helps.** On the near-noise VEGA3 images it abstains in 61 % of episodes and scores +0.13, against −0.10 for `always_high`.
- **Where it hurts.** On the Helios NanoLab at 5 and 20 kV it abstains when it didn't need to (+0.52 against +0.90).
- **Ablations.** The training-only metadata matter most: without them the agent buys far fewer views and makes twice as many wrong stops.
- **Vision changes decisions but does not improve utility.** Without `look`, the action changes in 19 % of episodes, against 8 % between repetitions of the same configuration. Wrong stops drop from 8 % to 1 % and coverage drops too; utility is +0.44 vs +0.42. With the image, the agent talks itself into accepting more often.
- **The literature tool was used in only 1 % of episodes.** Removing it changes the action in 9 % of episodes, the same as the 8 % between repetitions: the gap with the no-literature run is noise, not an effect of Valency.

Example traces were picked by a fixed rule: `results/agent/subset_v1/test/claude-opus-5-5__lam0.1__full/example_traces.md`.

![agent](figures/agent_subset_v1.png)

### Round 2: Claude as protocol designer (pre-registered, 48 different episodes)

The round-2 episodes are new (region, tile, condition) triples, but **the same 12 regions and the same 48 tiles**, each under a different microscope or voltage than in round 1. Also, `high_gate@2/3` had already been seen to beat `always_high` on all 496 shifted episodes (+0.43 vs +0.25), which include the round-2 episodes. Both facts are in the pre-registration; they limit how independent round 2 is.


Pre-registered in [`eval/PREREG_domain_shift.md`](eval/PREREG_domain_shift.md) §8, frozen before any evaluation on the new subset.
- **Setup.** In clean API sessions (no access to round-1 results), Claude Opus 5.5 gets only the cross-fit data of the two training specimens of each fold.
- **How it designs.** It explores the data, cross-validates drafts between the two training specimens, and submits a deterministic Python policy (`fit`, `act`) ([`eval/round2/design_policy.py`](eval/round2/design_policy.py)).
- **Valency test.** Two arms, with and without the Valency notes (frozen before round 1), 3 designs each. The designs and their transcripts are in `results/round2/designs/`.

| policy (U@0.1, `round2_subset`) | U@0.1 | coverage | wrong stops |
|---|---:|---:|---:|
| Claude-designed rule, with literature (3 designs) | +0.24 [+0.13, +0.44] | 0.65 | 10 % |
| Claude-designed rule, without literature (3 designs) | +0.24 [+0.19, +0.30] | 0.61 | 9 % |
| always `bse_high` | **+0.32** | 1.00 | 19 % |
| best pre-registered LLM-free rule | +0.22 | | |
| `high_gate@2/3` (designed after round 1, fixed before round 2) | **+0.40** | 0.65 | 4 % |
| frozen round-1 agent (Sonnet ×3) | +0.14 [+0.05, +0.23] | 0.64 | 13 % |

- **The designed rules do not beat the trivial control.** On the two heat-treated held-out specimens they do beat it (+0.35 to +0.51 against +0.33). On the as-cast specimen they collapse (−0.16 against +0.32): designed on two similar specimens, they learned that SE views are reliable, which is false on the third. Their internal cross-validation looked best exactly on that fold.
- **Literature: no effect** (0.00 difference between arms).
- **The round-1 agent does not replicate** on the round-2 episodes.
- **`high_gate@2/3` held** (+0.40 vs +0.32), the only positive result of round 2. The gap is small and uncertain (next section).
- Cost of round 2: 8.45 USD.

## Robustness of the `high_gate` result (post hoc, 2026-12-17)

Added after an external review, from saved per-episode results only (no training, no API calls): [`eval/posthoc/robustness.py`](eval/posthoc/robustness.py) → [`results/posthoc/robustness.md`](results/posthoc/robustness.md). Not pre-registered.

| set | `high_gate@2/3` − `always_high` | 95 % CI (bootstrap over regions) | wrong stops avoided / correct rejected | gap without VEGA3 | gap with penalty −1 / −3 |
|---|---:|---|---:|---:|---|
| round 1 (48) | +0.04 | [−0.17, +0.27] | 6 / 10 | −0.06 | −0.08 / +0.17 |
| round 2 (48) | +0.08 | [−0.19, +0.38] | 7 / 10 | −0.01 | −0.06 / +0.23 |
| all shifted (496) | +0.18 | [+0.05, +0.29] | 88 / 88 | +0.02 | +0.00 / +0.35 |

- **The gain comes almost entirely from one microscope, the VEGA3**, whose images are close to noise (`always_high` makes 51 % wrong stops there over the 496 episodes). Without it the gap is about zero. The gate is a useful detector of unreadable images, not a better policy in general.
- **It depends on the −2 penalty**, which the challenge fixes. With −1 it loses or ties; with −3 it wins clearly.
- **The 496-episode interval excludes zero, but that set is where the gate was designed** (post hoc on round 1), so it is not independent evidence.

## Error analysis

- **A confident failure the ensemble cannot see** ([figure](figures/error_confident.png)).
  - On cross-fit, a model trained only on the as-cast specimen predicts 0.0 % carbide on SE low of a 980 °C region. The reference is 20.9 %; std across members is 0.02 pp.
  - All 5 members fail the same way. Ensemble spread measures seed disagreement, not domain error.
  - Label-free signals do expose it: a 14.5 pp disagreement with `bse_low`, and a fraction far outside similar training regions. The agent gets both, through `compare_views` and its context.
- **Nital etch grooves** ([figure](figures/error_nital_grooves.png)). On as-cast Nital, the starter's global threshold misses 50 pp of carbide.
  - Measured, the error is mostly *missed* carbide (53 % of the image), not grooves taken for carbide (2.8 %).
  - The black grooves take the dark end of the intensity range. The grey carbide, which is the continuous phase here, falls above a threshold calibrated on specimens where carbide is the dark minority.
  - The U-Net gets this region within 0.3 pp.

## Reproduce

Tested on Windows 11, Python 3.11, RTX 3060 12 GB. Exact packages are in `requirements-lock.txt`. The starter is a git submodule and is imported, never modified.

```powershell
git submodule update --init
pip install -r requirements-lock.txt ; pip install -e starter
# data: starter downloader (subset) + full archive
# download HCCI_Dataset.zip (Zenodo 21931379) to data/hcci_full/, then:
cd starter ; python scripts/download_data.py --archive ../data/hcci_full/HCCI_Dataset.zip ; cd ..   # starter subset
python -I seg/prepare_full.py data/hcci_full/HCCI_Dataset.zip data/full                               # full dataset

# standard evaluation (main result)
python seg/train.py --config subset_v1 ; python seg/evaluate.py --config subset_v1
python eval/run_policies.py --config subset_v1
bash eval/pipeline_full_v1.sh                      # full_v1: train 30 models, evaluate, domain shift

# domain-shift extension (pre-registered)
python eval/ds_manifest.py
python eval/ds_segment.py --config subset_v1 ; python eval/ds_policies.py --config subset_v1
python eval/plot_domain_shift.py --config subset_v1
python eval/posthoc/posthoc_rule.py --config subset_v1   # POST HOC analysis
python eval/posthoc/robustness.py                         # POST HOC: bootstrap, per microscope, penalty (saved results only)
python eval/verify_hashes.py                              # check the pre-registered sha256 hashes against the named commits
# notebook: notebooks/results.ipynb reads saved results only (trace, tables, error-cost-coverage curve)

# error analysis
python eval/error_analysis.py

# LLM agent: one command (API key read at run time from a file outside the repo, see agent/keyfile.py; never stored in the repo)
python eval/estimate_cost.py                        # cost estimate: ~57 USD typical for the mandatory runs
python eval/run_campaign.py --max-usd 100           # dev (Sonnet) -> test (Opus: full + 3 ablations, x3) -> summary + figure
python eval/rehearse.py --i 0 --calls "[]"         # play the agent by hand on a dev episode (prompt debugging)
```

## Layout

- `seg/`: U-Net training and inference (ensemble + TTA).
- `agent/`: agent, tools, context, literature cache.
- `eval/`: policies, splits, pre-registration, campaigns and figures.
- `results/`: small summaries (large files are git-ignored).
- `figures/`: figures.
- `starter/`: the challenge starter, as a submodule.
- `notebooks/`: a short notebook that reads saved results (no GPU, no API key needed).

## Limitations

- Only 3 specimens and 12 distinct regions, and tiles and conditions are strongly correlated. We report macro averages per specimen and no per-episode significance tests.
- The reference masks are approximate (WEKA + manual correction).
- The domain-shift extension was decided after seeing that the standard setting is nearly trivial. That motivation is post hoc and is declared as such.
- Round 2 reuses the same regions and tiles as round 1, and the round-2 margin of `high_gate` is within noise (see Robustness). A truly independent test needs new specimens.
- We did not test *why* nothing learned transfers. More specimens is one candidate; more instruments is another (training on all instruments of the same specimens cut the `bse_low` shift error from 12.2 to 5.1 pp).
- Times in the lab notebook and pre-registration headers were approximate and some are wrong; the git commit times are authoritative (PREREG §11).

## Use of AI tools

We used Claude Code (Claude Opus 5.5) as a pair programmer to write the code and analyses and to help draft the documentation. The research question, rules, experimental design and decisions are ours. Claude via the API is also the object of study (operator and designer); Valency supplied the literature notes.

## License

Code and documentation: [MIT](LICENSE). The challenge starter (`starter/`, a submodule) keeps its own license. The data are not redistributed here: download them from [Zenodo 21931379](https://zenodo.org/records/21931379) (CC BY). Figures derived from the images carry the same attribution.
