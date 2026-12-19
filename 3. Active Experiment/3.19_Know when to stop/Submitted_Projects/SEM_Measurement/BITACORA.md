# LAB NOTEBOOK · MicHackathon-3.19

Detailed project memory for Claude. CLAUDE.md has the essentials; everything else goes here. **Entries are added at the end of "Log", never deleted.**

Hackathon details: website https://kaliningroup.github.io/mic_hackathon_3/ · challenges https://github.com/KalininGroup/2026_ML_for_Microscopy · Slack #challenge-3-19 · challenge contact: Bashir Kazimi (FZ Jülich).
Challenge starter: key docs in starter/docs/ (challenge.md, evaluation.md, baseline-results.md, plan.md) and starter/data/README.md.

Clarification from the organizer via Slack (Dec 15): the full dataset may be used for training, excluding all views of the held-out specimen from training and tuning. The standard starter evaluation must be kept, the extra images used must be listed, and a result trained only on the starter's training subset must be included.

What only Jesús can do: create the Claude API key (team credits, org "MicroSapiens", arriving in 1-2 days; in the meantime a personal key with $5-10 can be used), the Valency account and the configuration of its MCP, and the DTMicroscope login (discarded).

---
## 1. Verdict: 3.19 yes

| | 3.19 Knowing when to stop | 1.21 Steels (SKKU) |
|---|---|---|
| Data | 48 images: 12 regions × 3 specimens × {SE, BSE} × {low, high dwell}, ~290 MiB, automatic downloader (Zenodo 21931379, CC BY). In addition, **full dataset (774 pairs) allowed for training** excluding the held-out specimen | 170 SEM-mask pairs (Zenodo 11224127) |
| Starter | Yes, public and functional. I have installed it and run it in synthetic demo mode: it runs on CPU, without errors. I could not download the real data from here (Zenodo blocked on my network); do it on your machine | No code starter; the README's "Instructions" link points to the 1.22 folder (broken) |
| Metric | Very well defined: fraction MAE (pp), accepted coverage, wrong-stop rate, cumulative cost, 3 folds by specimen, random with 20 seeds | Requires comparing B1 researcher, B2 one LLM, B3 several LLMs + human effort. Alone, B1 eats up your time |
| Fit with the Anthropic prize | It is an "Active Experiment" challenge: the agent decides acquisitions in a microscope replay | AutoML agent, less "instrument" |
| Margin | Huge: **the training mean (14.3 pp) beats all image-based methods** and the quality gate does not beat random. Any decent segmenter already improves | Paper baseline already strong |

Real risks of 3.19, without sugarcoating:
- Only 12 test regions and 3 specimens. No strong statistical conclusion is possible; this must be stated and per-region traces shown.
- The masks are approximate (WEKA + correction).
- The risk you already knew about: that a threshold rule on uncertainty matches the LLM. The design below turns it into an explicit experiment instead of hiding it.

## 2. Agent design

### Core idea
The baseline only decides "go up to BSE high yes/no" in batch. There are **four views** and three actions (accept, request view, abstain). The rich decision is **which view to request and why**, and that depends on things a threshold cannot see: the chemical etch (Nital vs Vilella), the state of the specimen (as-cast, quenched 980 °C), the type of visible failure (inverted contrast, noise, etch relief) and whether the fraction is physically plausible. That is where an LLM with tools can contribute.

### Tools (Claude API tool use)
1. `segment(view)` → fraction, uncertainty map and numerical summary. Model: 2D U-Net (or 2D nnU-Net, which you master) per fold, trained on the full dataset minus the held-out specimen, with uncertainty from an ensemble of 3-5 seeds or TTA. Returns mean, standard deviation of the fraction across members and fraction of uncertain pixels. Also train the "starter subset only" version (required by the organizer).
2. `request_view(view)` → wrapper around the starter's `Replay`: returns the image, charges the dwell cost and never exposes labels.
3. `compare_views()` → agreement between detectors/dwell: fraction difference, IoU between predicted masks of two views.
4. `look(view)` → thumbnail of the image and of the uncertainty map so Claude can see it (vision). Useful for "the contrast is inverted" or "the etch relief confuses the edges".
5. `literature(query)` → Valency (MCP). Concrete use: priors for eutectic carbide fraction in high-chromium white cast iron by state (as-cast / quenched), BSE contrast of Cr-rich M7C3 carbides versus matrix, effect of Nital vs Vilella on SE. Responses are cached at the start (one call per question, not per region) and cited in the summary. This is what the Valency prize values: that the literature changes decisions, not the number of searches.
6. `decide(action, fraction, confidence, rationale)` → final, logs the trace.

Metadata the agent receives: specimen state, etch, Overview/Detail, cost of each view, remaining budget. Never the mask.

### Per-region loop (sequential, not in batch)
`bse_low` free → segment → the agent reasons → accepts / requests a specific view / abstains → repeat until accepting, abstaining or exhausting the budget. Everything goes into a JSON of traces (what the README says: "decision trace").

### Evaluation that demonstrates (or refutes) the value of the LLM
Same folds, same declared budgets, same 5 pp tolerance, fixed before seeing test.
- Starter controls: training mean, always low, always high, random (seeds 0-19, distribution), quality gate.
- **Strong baseline without LLM (key)**: the best rule with the same numerical tools (threshold on ensemble standard deviation + disagreement between views + fixed view order), with thresholds tuned on the training specimens. If the agent does not beat this, the LLM is decorative and that must be said.
- Agent ablations: without vision, without Valency, without metadata.
- Metrics: MAE (pp), accepted coverage, wrong-stop rate, cost, per specimen and macro-average. Error-cost-coverage curve with several budgets.
- More evaluation cases: crop each 1024² region into 4 tiles of 512² → 48 decisions per budget (correlated, declare it). Also keep the standard result of 12.
- Repeat each agent run 3 times (it is not deterministic) and report mean and range.

An honest result like "the agent matches the rule in error but chooses SE in the Vilella regions and saves X in cost", or even "it does not beat it, and here is why", is deliverable. What does not count is comparing only against the starter's random.

### Stretch (only if everything is done by Thursday noon)
DTMicroscope via MCP: I don't recommend it. It requires university login, it's another instrument and it will scatter you. Better to polish video and summary.

## 3. What only you can do
- **Claude API key.** The team credits (org "MicroSapiens") take 1-2 days. Not blocking: today and tomorrow morning the work is data, segmentation and evaluation, without LLM. If you want to test the agent earlier, create a key in your own Console account with $5-10 prepaid: one pass of 12 regions with Sonnet costs cents; the 3 repetitions × ablations with vision, a few dollars. Use Sonnet to iterate and Opus only for the final run.
- **Valency**: create account and MCP key/configuration.
- **DTMicroscope**: login with university email (only if you did the stretch).
- Claude Code with your Pro is enough to program everything today; watch out for the Pro usage limit (5 h windows). Launch it in a new folder and let it work while you teach.

## 4. Hour-by-hour plan (Madrid)

**Tuesday 15**
- Now, before you leave: paste the prompt from section 5 into Claude Code and leave it working.
- 19:00-21:00: review what it has done. Look at the 4 views of 2-3 regions with your own eyes (dark BSE on carbides? Is SE fooled by the relief?). Confirm that the baseline numbers match docs/baseline-results.md.
- 21:00-24:00: download the full dataset and take inventory (which specimens, voltages, detectors). Launch the per-fold segmenter training overnight on the 3060.

**Wednesday 16**
- 09:00-12:00: segmenter results (subset vs full). Uncertainty via ensemble/TTA. Check that the fraction deviation correlates with the error in the training folds.
- 12:00-14:00: tools (`segment`, `request_view`, `compare_views`, `look`) and the strong rule without an LLM.
- 15:00-19:00: agent loop with the API (your key or the team's). Queries to Valency, cached.
- 19:00-23:00: full evaluation harness, first table. Send the organizer a question on Slack if anything about the evaluation is unclear (support is available until 23:00).

**Thursday 17**
- 09:00-13:00: ablations, 3 repetitions, 512 tiles. Freeze results at 13:00.
- 13:00-17:00: figures (error-cost-coverage curve, 2-3 decision traces: a useful improvement, a confident error, a correct abstention).
- 17:00-20:00: 1-2 page summary with limitations.
- 20:00-23:00: 2-min video, repo README, submission. Buffer until 05:59 for unforeseen issues.

## 5. What I have checked and what I have not
- Checked: READMEs for 3.19 and 1.21; public starter, installed and run in demo mode (all policies produce output); API of the `Replay` and the benchmark; published baseline results.
- Not checked: download of real data (Zenodo is not accessible from my environment), nor the 1.21 dataset. What exactly Valency is and how its MCP is configured: depends on your account.

---

## Key results (update the live table here)

| Policy | Budget | MAE (pp) | Coverage | Wrong-stop | Cost | Notes |
|---|---|---|---|---|---|---|
| training_mean (starter, published) | — | 14,26 | 1,00 | | | baseline-results.md |
| always_low fitted / otsu (published) | — | 20,06 / 15,67 | 1,00 | | | |
| always_high fitted / otsu (published) | — | 20,97 / 14,41 | 1,00 | | | |
| random seed 17 fitted / otsu (published) | 0,5 | 19,48 / 14,43 | 1,00 | | | |
| quality_gate fitted / otsu (published) | 0,5 | 22,35 / 15,09 | 1,00 | | | |
| quality_gate fitted / otsu (reproduced) | 0,5 | 22,35 / 15,09 | 1,00 | | 5 662 310 | identical to the published one |
| random fitted / otsu, seeds 0-19 (mean [min-max]) | 0,5 | 20,34 [19,26-21,77] / 14,97 [14,43-15,62] | 1,00 | | 5 662 310 | seed 17 is one of the good ones |
| **U-Net subset_v1 · always bse_low** | — | **2,37** | 1,00 | **0,00** | 419 430 | 12/12 within 5 pp |
| U-Net subset_v1 · always bse_high | — | 1,34 | 1,00 | 0,00 | 10 905 190 | 26× cost |
| U-Net · random bse_high (20 seeds) | 0,25 / 0,5 / 0,75 | 2,03 / 1,76 / 1,60 | 1,00 | 0,00 | 3,0 M / 5,7 M / 8,3 M | |
| rule_policy@λ (all λ) | — | 2,37 | 1,00 | 0,00 | 515 550 | ≈ always_low |
| **U-Net full_v1 · always bse_low** | — | **1,81** | 1,00 | 0,00 | 419 430 | full dataset without the held-out |
| U-Net full_v1 · always bse_high | — | 1,25 | 1,00 | 0,00 | 10 905 190 | |
| rule_policy@0.1 (full_v1) | — | 1,40 | 0,75 | 0,00 | 515 550 | abstains unnecessarily |

## Log

### 2026-12-15 16:45 · Preparation (outside the repo)
- The READMEs for 3.19 and 1.21 were reviewed and 3.19 was chosen.
- Starter installed and run in synthetic demo mode on another machine: everything correct. The real data have not been downloaded yet.
- Next step: phase 1 (environment, data and reproducing the baselines).

### 2026-12-15 17:05 · Phase 1, steps 1-2: repo, starter and environment
- `git init -b main` at the root. `.gitignore` excludes `data/`, `*.npy/npz/zip`, weights (`*.pt/pth/ckpt`, `weights/`, `checkpoints/`), and in `results/` only pngs/npy/raw/preds/cache (the small csv/json files are versioned).
- Starter cloned into `starter/` and registered as a **git submodule** (commit `9521d94`). This way it is imported without copying or modifying its code. Its data (`starter/data/raw`, `starter/data/processed`) and `starter/results/` are ignored by the starter's own `.gitignore`, so the submodule stays clean.
- Conda environment `mic319` (Python 3.11.18): `pip install -r starter/requirements.txt` (installs `reliable_sem` in editable mode with dev extras), `torch 2.6.0+cu124` / `torchvision 0.21.0+cu124` (cu124 index), `segmentation-models-pytorch 0.6.0` (with timm 1.0.32), `pandas 3.1.2`, `matplotlib 3.11.2`, `numpy 2.4.6`, `scipy 1.17.1`.
- `torch.cuda.is_available()` → **True**, NVIDIA GeForce RTX 3060, driver 610.88, CUDA 12.4.
- Starter tests: 22 passed.
- `requirements-lock.txt` at the root with the exact `pip freeze`.
- Decision: submodule instead of copying the starter, because the rule is "do not modify it, import it" and this way the commit is pinned.

### 2026-12-15 17:25 · Phase 1, step 3: subset data and reproduced baselines
- `python scripts/download_data.py` (HTTP Range mode) **failed with HTTP 504 from Zenodo** midway (7 of 48 images). Instead of retrying, the full zip downloaded for step 6 (`data/hcci_full/HCCI_Dataset.zip`, 4 300 445 667 bytes, **MD5 `ecd4e3bf92ebdf75b201f2ebd1b3e7ee` = the published one**) was used with the official route: `python scripts/download_data.py --archive "<ruta>/HCCI_Dataset.zip"` → 98 members, "Prepared 12 ROIs / 48 images". The output is identical to that of the range route (same `prepare`).
- Baselines (from `starter/`):
  - `python scripts/run_baseline.py --data data/processed --output results/public --abstain`
  - `python scripts/run_baseline.py --data data/processed --output results/public_otsu --method otsu --abstain`
- **They match docs/baseline-results.md to the hundredth**:

| Policy | fitted (pp) | otsu (pp) |
|---|---:|---:|
| training_mean | 14.26 | 14.26 |
| always_low | 20.06 | 15.67 |
| always_high | 20.97 | 14.41 |
| random_upgrade s17 @0.5 | 19.48 | 14.43 |
| quality_gate @0.5 | 22.35 | 15.09 |
| quality_gate_abstain | 50.90 (cov. 1/12 = 0.08) | 35.33 (cov. 4/12 = 0.33) |

- Mean proxy cost per ROI: low = 419 430 (0.3-0.5 µs × 1024²), low+high = 10 905 190; with fraction 0.5 → 5 662 310.
- Copy in `results/baselines/{fitted,otsu}/` (roi_results.csv + summary.json).
- **Error per view and ROI (pilot_diagnostics, evaluator only)**, fitted, pp: no view dominates. BSE low ≤5 pp in 4/12 ROIs. SE high rescues Q980_0h_WC Vilella (Detail 28→7, Overview 29→3), where BSE fails. AsCast_Detail_Nital gives ~50 pp in both BSE (fitted and otsu) and 1-15 pp in SE: **systematic failure of BSE in that region**, not noise. Otsu-SE is much worse than otsu-BSE except in AsCast_Detail_Nital (SE high 1.2 pp). This suggests that "which view to request" depends on the specimen and the etch, as the design assumed, but with 12 regions it is anecdotal.

### 2026-12-15 17:35 · Phase 1, step 4: random_upgrade distribution (seeds 0-19)
- Script `eval/random_sweep.py`. It imports `Dataset`, `ThresholdModel`, `QualityGate`, `Replay` and `budget_matched_random` from the starter. It fits each fold only once (instead of calling the CLI 60 times) and requests the images via `Replay`. **Validation:** seed 17 at 0.5 gives 19.48 (fitted) and 14.43 (otsu), same as the starter.
- Commands: `python eval/random_sweep.py --method fitted` and `--method otsu` → `results/random_sweep/{fitted,otsu}/{random_sweep.csv,summary.json,config.json}`. Figure: `python eval/plot_random_sweep.py` → `figures/random_sweep.png`.
- Macro MAE (pp), 20 seeds, mean ± sd [min-max]:

| fraction | random fitted | gate fitted | random otsu | gate otsu |
|---|---|---:|---|---:|
| 0.25 | 20.40 ± 0.71 [18.81-21.10] | 20.15 | 15.47 ± 0.41 [14.52-15.71] | 15.34 |
| 0.50 | 20.34 ± 1.00 [19.26-21.77] | 22.35 | 14.97 ± 0.57 [14.43-15.62] | 15.09 |
| 0.75 | 20.86 ± 1.05 [19.93-22.22] | 21.00 | 14.84 ± 0.54 [14.37-15.55] | 14.13 |

- Honest conclusions:
  - **The published seed 17 is one of the lucky ones**: with fitted at 0.5 it gives 19.48 versus a mean of 20.34. Always compare against the distribution.
  - With fitted at 0.5, the quality gate is worse than all 20 seeds. With otsu it is in the middle of the distribution, except at 0.75 (14.13), where it is the only image-based method that beats training_mean (14.26), by only 0.13 pp.
  - The distribution is discrete, because with 4 ROIs per fold there are few possible subsets. With 12 regions, differences of <1 pp mean nothing.
  - Training mean (14.26) still beats everything else. **That is the real bar for the segmenter.**

### 2026-12-15 17:45 · Phase 1, step 5: inspection of the 4 views
- Script `eval/plot_views.py` → `figures/views_full.png` (1024 px crop) and `figures/views_zoom.png` (256 px central zoom). Shows 4 ROIs (AsCast_Detail_Nital, AsCast_Overview_Vilella, Q980_0h_WC_Overview_Vilella and Q980_9h_AC_Detail_Vilella) in the 4 views, alongside the mask. Table `results/exploration/view_contrast.csv` with d' = (carbide mean − matrix mean)/pooled σ, in 1-99 % normalized intensity, for the 12 ROIs × 4 views.
- **Leakage warning:** this analysis uses masks from the 3 specimens, so it is **descriptive only**. No threshold, polarity or prompt is fixed with it. The U-Net will learn the polarity per fold, using only the training specimens.
- **Carbide contrast by view:**
  - **BSE (low and high): carbides darker than the matrix in 12/12 ROIs** (d' from −0.79 to −3.13). This is physically expected: Cr-rich (and C-rich) M7C3 has a lower mean Z than the Fe matrix. BSE high improves d' with Nital (mean −1.35 → −1.87) but not with Vilella (−1.38 → −1.42). BSE low has scan noise (horizontal streaks) and in Q980_0h_WC looks blurrier than high.
  - **SE: weaker, etchant-dependent contrast.** With Nital, carbides come out somewhat darker (low −0.68, high −1.20). With Vilella, the bulk contrast almost vanishes in AsCast (d' +0.19 / −0.11): SE mainly sees the **edges** (bright relief halos at the carbide/matrix interface) and not the interior. SE low is very noisy.
  - **Visible pitfalls:**
    1. *AsCast_Detail_Nital* (f = 0.62, the carbide is the continuous phase). In BSE, the matrix is bright textured islands and the carbide is the grey network, surrounded by black etch grooves. Those black grooves are the darkest thing in the image, so a global threshold on BSE confuses groove with carbide and misses by about 50 pp. SE separates better (14 pp fitted, 1-4 pp otsu).
    2. *Q980_9h_AC* (9 h destabilization): the matrix is full of **fine secondary carbides**, bright in BSE and SE, which do **not** count as eutectic in the mask. They are a potential false positive for any intensity-based segmenter, even though here they are bright and the eutectic ones dark.
    3. *Q980_0h_WC*: the quenched matrix has a fine texture (martensite/austenite) and in BSE low the carbide and matrix blur together. This is where SE high comes to the rescue (Overview Vilella 29 → 3 pp).
    4. *AsCast_Overview_Vilella SE*: there is a **darker rectangle** (contamination or charging from a previous scan) in the lower right corner of both SE images. It is an acquisition artifact that the agent's `look()` view could detect.
  - Reference fractions: AsCast 0.33-0.62, Q980_0h_WC 0.22-0.42 and Q980_9h_AC 0.19-0.28. There is an ordering by condition, but within a specimen the Detail images have more carbide than the Overview ones, so the per-condition prior from the literature would have to be wide.
- Design implications: (a) a learned segmenter has to distinguish etch grooves and secondary carbides, not just threshold; (b) the value of SE is case-specific (it helps in Q980_0h_WC and in AsCast_Detail_Nital and hurts in Q980_9h_AC). A per-specimen rule does not transfer, and that is where the agent might or might not add value.

### 2026-12-15 18:05 · Phase 1, step 6: full HCCI dataset downloaded and inventoried
- Download: `curl -L -C - --retry 10 -o data/hcci_full/HCCI_Dataset.zip "https://zenodo.org/api/records/21931379/files/HCCI%20Dataset%20.zip/content"` (about 12 min). It is 4 300 445 667 bytes and the **MD5 matches** `source.json`. It stays in `data/` (outside git) and **unextracted**: the inventory is read directly from the zip.
- Scripts: `python -I eval/inventory_full.py data/hcci_full/HCCI_Dataset.zip` → `results/inventory/{full_inventory.csv,summary.md}`; `python -I eval/inventory_regions.py ...` → `results/inventory/full_inventory_regions.csv` (with the hash of the carbide mask and the full-frame fraction for each image).
- Zip contents: 777 metadata rows, of which **774 have an image and a mask** (IDs 10, 20 and 30 are missing). There are also 8 macOS junk files `._*.png` in Images/ and Masks/, plus `__MACOSX/`, which must be ignored. Columns: File Name, SEM, Detector, Gun, Voltage, Magnification, Etching, Sample, Kind, Pixel Size, Beam Current, Dwell Time, Dwell Time cat, Chamber Pressure and Working Distance.
- Inventory (pairs):
  - Specimens: AsCast 260, Q980_0h_WC 258, Q980_9h_AC 256. **There are only 3 specimens**, the same ones as in the starter.
  - Microscopes: Helios G4 PFIB CXe 212, Helios NanoLab 215, VEGA3 XMH 135 and Zeiss Gemini 212.
  - Voltages: 5, 10 and 20 kV, about 86 per specimen and voltage.
  - Detectors: BSE 277, SE 283, InLens 212 (Helios and Zeiss only) and ABS 2 (IDs 443 and 444 only).
  - Dwell: low of 0.3/0.32/0.5 µs (Zeiss 1.25-1.67 µs) and high of 10 µs (PFIB also 5 µs; Zeiss 9.7-25.7 µs).
  - Etching and region type balanced (about 130 Nital/Vilella and Detail/Overview per specimen).
- **Key finding: the full dataset consists of the SAME 12 regions as the starter**, each acquired under about 60-66 conditions (4 SEM × 3 kV × detectors × 2 dwell). Each region has **a single carbide mask** (`n_mask_variants = 1` in all 12) and a single recorded frame size (for example, AsCast_Detail_Nital 1920×2515). There are no new microstructures.
  - Consequence 1: training with the full dataset on the fold of a held-out specimen adds **acquisition diversity** (other SEMs, kV and detectors) and **labeled area** (the full frame is about 4.3-5.5 Mpx versus the 1 Mpx crop), but there are still **8 mask geometries** per fold. It is used as a "physical" data augmentation, not as more independent samples. It must be stated that way in the summary.
  - Consequence 2 (rule 1): excluding the held-out specimen means excluding its 4 full regions, i.e., about 256-260 images across all conditions. Filtering by `Sample` is enough and is safe.
  - Consequence 3: the full-frame fraction differs greatly from that of the 1024 crop. For example, AsCast_Detail_Nital gives 0.304 at full frame versus 0.620 in the crop. Evaluation is done on the starter crop, so fraction priors, whether from the literature or the training mean, are of little value at crop scale: spatial variability within a single specimen is enormous.
  - Note: the training regions of the starter subset can also be used at full frame (`--crop 0`) without touching the held-out. That is an intermediate option between "only the starter subset" and "the whole dataset".
- Nothing has been trained with the full dataset.

### 2026-12-15 18:45 · U-Net segmenter (starter subset): design frozen and training launched
- **Pre-registered config** `seg/configs/subset_v1.json`, committed before training (commit "Segmentador U-Net: código y config subset_v1 congelada…"):
  - smp.Unet with resnet34 encoder pretrained on ImageNet and 1 input channel. Image only, normalized by its 1/99 percentiles like the starter, **no view channel**: a single model for the 4 views.
  - Patches of 384, batch 8, 2500 iterations, AdamW (lr 3e-4, wd 1e-4) with cosine and warmup of 100, AMP, BCE + Dice loss.
  - Augmentations: dihedral, scale 0.75-1.33, gamma, contrast/brightness, noise and blur. The last three simulate dwell and detector.
  - **Ensemble of 5 seeds (0-4) × dihedral TTA 8.** Mask = mean prob > 0.5. Uncertainty = std of the fraction across members + fraction of pixels with prob in [0.2, 0.8].
  - Fixed iterations, no early stopping and no validation on the held-out.
- **Design decision: train 6 sets**, the 3 pairs (= outer folds) and the 3 single specimens. The single-specimen models predict the other specimens (*cross-fit*). In the fold with held-out S, the cross-fit rows between the two training specimens make it possible to calibrate uncertainty → error and to tune the `rule_policy` and thresholds **without touching S**. It is the same scheme as the starter's QualityGate, with the limitation that the inner model is trained on 1 specimen rather than 2, so it will be somewhat more pessimistic than the outer one.
- Command: `python seg/train.py --config subset_v1` → `weights/subset_v1/<set>/seed{0-4}.pt` (outside git). Log in `results/seg/train_subset_v1.log`. About 115 ms per iteration and ~5 min per model, ~2.5 h for the 30 models. It can be relaunched: it skips weights that already exist.
- Evaluation prepared: `python seg/evaluate.py --config subset_v1` → `results/seg/subset_v1/{predictions.csv,summary.json}`. It requests the test images **via Replay** and reads the labels only for scoring.
- **Full dataset extracted** (not trained on): `python -I seg/prepare_full.py data/hcci_full/HCCI_Dataset.zip data/full` → 774 full-frame image `.npy` files + 12 per-region labels + `data/full/index.csv` (3.7 GB, outside git). All PNGs are grayscale RGBA. Verified: the central 1024 crop of the full labels and images is **identical** to the starter subset in all 12 regions (mask and 4 views).

### 2026-12-15 19:30 · rule_policy and sequential environment, frozen BEFORE seeing test
- `agent/env.py` implements the per-region session with the common tools `request_view`, `segment`, `compare_views` and `decide`, plus the trace.
  - `ReplaySession` (test): images arrive only via `Replay` and segmentation uses the fold's ensemble, with an assert that the region's specimen is not in the training set. The segmentation cache contains no labels (`results/seg/<cfg>/cache/`).
  - `TableSession` reproduces the same interface from cross-fit predictions of training specimens, for tuning thresholds.
- `eval/rule_policy.py` defines the **rule_policy**, the best LLM-free rule using the agent's signals.
  - How it works: bse_low → accept if the ensemble std ≤ t_std; otherwise, request the next view from `order` and accept if its std ≤ t_std or if the agreement with the previous view ≤ t_agree; if the views run out, abstain or accept.
  - Grid of 2880 combinations: order (6 permutations), max_views 1-4, t_std {0.5, 1, 2, 3, 5, ∞} pp, t_agree {off, 2, 3, 5, 8} pp, fallback and combine (min_std / mean). If a view does not fit in the budget, it is skipped.
- **Declared objective** (the same one that will be given to the agent): utility = +1 per acceptance with |err| ≤ 5 pp, −2 per wrong stop, 0 per abstention, − λ·cost/C, where C = cost of one 10 µs view at 1024² (10 485 760). λ ∈ {0, 0.05, 0.1, 0.25, 0.5} gives the points of the error-cost-coverage curve. With −2/+1, accepting only pays off if P(correct) > 2/3.
  - Why this objective: it penalizes wrong stops (the focus of the challenge), does not reward abstaining by default (0 versus +1), and cost enters explicitly and is swept.
- Per-fold tuning: only with the cross-fit rows between the two training specimens (8 ROIs). **This is very little: the rule may overfit.** This will be stated in the summary, but it is the same information the agent will have.
- `eval/run_policies.py` runs on test: the U-Net controls always_low, always_high and random_up@{0.25, 0.5, 0.75} (seeds 0-19); rule_policy@λ; unet_random_matched@λ (same total extra cost per fold as the rule, random views, seeds 0-19); and training_mean. It scores with the starter's `summarize`.
- Smoke test with synthetic data: tuning takes about 1.5 s per λ and the budget is respected.

### 2026-12-15 22:10 · Results of the U-Net segmenter subset_v1 and of the rule_policy (test)
- All 30 models are trained (about 4.8 min each, 2 h 25 min in total; final loss between 0.07 and 0.37 depending on the batch). Weights in `weights/subset_v1/`.
- **Leakage check:** the `train_items` of the 30 checkpoints contain only the specimens from their training set (verified by script). The test ensemble is always that of the pair without the held-out specimen, with an assert in `ReplaySession`.
- `python seg/evaluate.py --config subset_v1` → `results/seg/subset_v1/{predictions.csv,summary.json}`. Figure: `python eval/plot_seg_results.py` → `figures/seg_subset_v1.png`.
- **Test MAE (pp) per view, macro per specimen:** bse_low **2.37**, bse_high **1.34**, se_low 5.69 and se_high 2.18.

| vista | AsCast | Q980_0h_WC | Q980_9h_AC | macro | ROIs ≤5 pp | IoU macro |
|---|---:|---:|---:|---:|---:|---:|
| bse_low | 2.76 | 2.22 | 2.12 | 2.37 | 12/12 | 0.869 |
| bse_high | 1.62 | 1.29 | 1.12 | 1.34 | 12/12 | 0.903 |
| se_low | 8.31 | 0.91 | 7.83 | 5.69 | 6/12 | 0.740 |
| se_high | 5.06 | 0.68 | 0.81 | 2.18 | 10/12 | 0.871 |

  - For reference, starter bse_low: 20.06 (fitted) and 15.67 (Otsu); training mean: 14.26. **The U-Net trained on only 8 starter ROIs reduces the error about 6-fold.** AsCast_Detail_Nital, which failed by ~50 pp with thresholding, ends up at 2.4 pp: the model learns not to confuse the etching grooves with carbide.
  - The worst case with bse_low is 4.5 pp (Q980_0h_WC_Overview_Nital), and three other ROIs are between 3.8 and 4.0 pp. They are close to the tolerance, but all below it.
  - Cross-fit (1-specimen models, weaker): bse_low 3.78 pp with 83 % of ROIs within tolerance, bse_high 1.74 (96 %), se_high 4.51 (71 %) and se_low 8.24 (46 %).
- **The uncertainty is informative:** Spearman(fraction std, |error|) = 0.64 in cross-fit and 0.63 in test; with uncertain pixels, 0.66 and 0.74. In the figure, with std ≤ ~1 pp almost every error is < 5 pp. Errors > 5 pp appear with std ≳ 1.5 pp, mostly in SE. There is **one clear confident error**: a cross-fit se_low with std ≈ 0.02 pp and error ≈ 21 pp. It is a good example for the video.
- `python eval/run_policies.py --config subset_v1` → `results/policies/subset_v1/` (roi_results.csv, summary.json, rule_params.json with the parameters tuned per fold and λ, traces.jsonl). The rule_policy tuned on cross-fit ends up being almost always_low: it accepts bse_low with std ≤ 1-2 pp and, in the AsCast fold, requests se_low but keeps bse_low (min_std). On test it gives 2.37 pp, coverage 1.0, 0 wrong stops and a mean cost of 515 550. **λ changes nothing**, because accuracy dominates the utility. The equal-cost random comparator gives the same result (2.37).

#### Honest conclusion and open decision (for Jesús)
- **With the pre-registered 5 pp tolerance and this segmenter, the subset decision problem is almost trivial: always accepting bse_low already gives 0 wrong stops with coverage 1.0.** No policy, with or without an LLM, can improve on wrong stops or coverage. The only option is to lower the MAE by paying for expensive views (always_high: 1.34 pp at 26× cost; random 50 %: 1.76 pp). The LLM has no room to beat the rule_policy on the main criterion. It has to be stated that way, not hidden.
- **Neither the tolerance nor anything else has been changed after seeing test.** Options to give the decision part some content (one must be chosen before continuing; any of them is declared as an extension or post hoc analysis, never replacing the pre-registered result):
  1. **Domain shift with the full dataset** (recommended). Take as the "first view" held-out acquisitions from other SEMs or kV (VEGA3, 5/20 kV), where the model has not seen that appearance, leaving the replay with the registered views. There bse_low probably fails and deciding does matter. It requires a new split or manifest, which the starter allows as an extension. It fits with "Know when to stop" and with the Anthropic prize (decisions about the instrument).
  2. **Low-data regime**: use the 1-specimen ensemble (83 % within tolerance with bse_low) as the agent's segmenter. The decision problem exists, but it is artificial.
  3. **Stricter tolerance (2 pp)** as a sensitivity analysis declared post hoc. It is the cheapest, but the weakest because of rule 4.
  4. **512 crops (48 cases)**: more cases and larger per-tile errors, so there would be more non-trivial decisions. It was in the plan and is compatible with 1-3.
- full_v1 has not been trained either. With 2.37 pp on the subset, its main value would be robustness to other SEMs and kV, i.e., option 1.

### 2026-12-15 23:05 · Jesús's decision: option 1 (domain shift) + option 4 (512 tiles). Pre-registration
- Instruction: define the split and the policies, including a recalibrated strong rule without an LLM, and commit before looking at test. The starter result remains the declared main result. Launch full_v1.
- **full_v1 launched** (`python seg/train.py --config full_v1`, log in `results/seg/train_full_v1.log`). About 6 min per model sharing the GPU, ~3 h for the 30.
- **Full pre-registration in `eval/PREREG_domain_shift.md`.** Committed BEFORE any test inference for the scenario; at that time only the cross-fit segmentation of training specimens was running. Summary:
  - Split `eval/ds_manifest.py` → `results/domain_shift/manifest.json`: 544 episodes (region × SEM × kV × 512 tile of the central 1024 crop). All start with bse_low, so only 136 of 143 conditions are included. Strata: in_domain (NanoLab at 10 kV, 48), starter_tiles (the same 48 with the 4 starter views, which is option 4 on the standard evaluation), shifted (496) and llm_subset (48 shifted episodes, one per region and tile, chosen with seed 0).
  - Segmenters: `subset_v1` (main analysis of the extension: the instrument change is real) and `full_v1` (mitigation).
  - Objective identical to the standard one (+1/−2/0 − λ·cost/C, with C = one 10 µs view at 512²).
  - **Recalibrated strong rule `calibrated_rule@λ`**:
    - A logistic regression, fitted only with cross-fit, estimates P(|err| ≤ 5) from the ensemble std, the uncertain pixels, the fraction, the agreement with bse_low, the detector, the dwell, the kV and the SEM.
    - Accepts if P ≥ 2/3, the utility break-even point.
    - Requests a view according to the myopic expected value with cross-fit priors by (SEM, kV, view).
  - In addition: generalized rule_policy@λ (grid of 960, learned order) and the controls always_low/high, random_up@0.5, random_matched@λ, training_mean and oracle_view.
  - Pre-registered LLM agent: llm_subset, λ = 0.1, 3 repetitions and ablations. Criterion: utility@0.1 > max(calibrated_rule, rule_policy). **There is no `ANTHROPIC_API_KEY` in the environment**, so the agent remains pending.
- Technical change: `Ensemble.batched` puts the 8 TTA transformations into a single batch (square inputs only). It is about 2× faster and differs by ≤ 5e-4 in prob from the loop. The already published subset_v1 results in the standard scenario were computed with the loop and do not change.
- Smoke tests with synthetic data: calibration takes 0.1 s and the grid 13 s per fold. As λ increases, the calibrated rule reduces cost.
- Launched `python eval/ds_segment.py --config subset_v1 --roles crossfit` (log in `results/domain_shift/seg_crossfit_subset_v1.log`).

### 2026-12-15 23:45 · LLM agent: code ready (not run against the API)
- `agent/agent.py` uses a manual tool use loop with the official SDK (`anthropic` 2.21.0). I choose a manual loop rather than the tool runner to control the trace, the ablations and the mock client.
  - Tools: request_view, segment (returns fraction, fraction_std, uncertain_px and `p_ok_calibrated`, the same logistic as the calibrated_rule), compare_views, look (1152×384 PNG image with tile | mask contour | ensemble std) and literature and decide.
  - Fixed, cacheable system prompt, with the objective +1/−2/0 − λ·cost/C.
  - Ablations: no_vision, no_literature and no_metadata.
  - Models: `claude-sonnet-5-5` for iterating and `claude-opus-5-5` for the final run, with effort `medium` by default. I enable `fallbacks: "default"` on refusals and **log in the trace which model responded** (`served_models`), in case a fallback changes the evaluated model.
  - `MockClient` reproduces the calibrated_rule with the same message interface, for testing without the API.
- `eval/run_agent.py`: `--split dev` uses 24 shifted episodes from training specimens with the single-specimen ensemble, to iterate on the prompt without touching test; dev is optimistic and is not reported. `--split test` uses the pre-registered llm_subset. It can be resumed: it skips episodes already done.
- **Pending from Jesús**: (1) `ANTHROPIC_API_KEY`, which is not in the environment; (2) Valency (account and MCP). Without a literature cache, the `literature` tool responds "unavailable". **I have not invented literature notes**: `agent/literature_cache.json` will be filled with real Valency responses and their citations.

### 2026-12-16 01:40 · Domain shift extension, subset_v1: results of the pre-registered policies
- Commands: `python eval/ds_segment.py --config subset_v1` (cross-fit 5960 views + test 3172, label-free) and `python eval/ds_policies.py --config subset_v1` → `results/domain_shift/subset_v1/{episode_results.csv, summary.json, calibration.json, traces.jsonl}`.
- Agent test with the MockClient on 3 dev episodes: the plumbing works end to end (request → segment → request → decide), including scoring. `look()` also works. Example: VEGA3 at 10 kV, bse_low: the image is almost pure noise and the ensemble disagrees a lot.
- **Results, mean utility@λ (macro by specimen):**

| set | always_low | always_high | random_matched@0.1 | rule_policy@0.1 | **calibrated_rule@0.1** | oracle (bound) |
|---|---:|---:|---:|---:|---:|---:|
| starter_tiles (48, option 4) | +0.50 (MAE 2.69, ws 17 %) | +0.77 (1.54) | +0.69 | +0.45 | **+0.81** (MAE 1.56, ws 2 %, cov. 1.0) | +0.93 |
| shifted (496) | −0.29 (MAE 12.2, ws 43 %) | **+0.25** (3.99, ws 21 %) | +0.01 | +0.22 | +0.20 (cov. 0.64, ws 11 %) | +0.74 |
| llm_subset (48) | −0.20 | **+0.44** | +0.14 | +0.18 | +0.34 (cov. 0.71, ws 8 %) | +0.80 |

- Honest reading:
  1. **In-domain 512 tiles (option 4):** the decision is no longer trivial, because bse_low makes 17 % wrong stops per tile. The calibrated_rule beats all controls (+0.81 versus +0.77 for always_high and +0.69 for the equal-cost random). **"Know when to stop" works here.**
  2. **With an instrument shift**, bse_low collapses (12.2 pp MAE and 43 % wrong stops). There is a lot of headroom: the oracle reaches +0.74.
  3. **Both pre-registered rules lose to the trivial control always_high** on shifted (+0.20/+0.22 versus +0.25) and on llm_subset (+0.34 versus +0.44). As anticipated in the pre-registration, calibration with single-specimen models makes it too conservative: on shifted it accepts only 64 %.
  4. **By microscope (shifted, U@0.1):** on the VEGA3 the calibrated_rule almost always abstains (coverage 16-22 %) and scores ≈ 0, versus −1.49 for always_high at 5 kV. There it "knows when to stop". On the Helios and on the Zeiss at 20 kV it is too cautious: Helios NanoLab at 20 kV gives +0.11 versus +0.65 for always_high, and PFIB at 20 kV gives −0.01 versus +0.49. The rule_policy also fails, but in a different way.
- **For the agent** (pre-registered criterion: beat max(calibrated, rule_policy)@0.1 = +0.34 on llm_subset): it must also beat always_high (+0.44) for the result to mean anything. I will state it this way even though the pre-registration only names the rules. There is a clear gap: abstain where the image is noise (VEGA3) and accept where the image looks good even if the pessimistic calibrator hesitates.
- **I have not changed any rule after seeing this.** A post hoc recalibrated rule (for example, with a threshold lower than 2/3 or a calibrator fitted differently) could only be reported as a separate post hoc analysis.

### 2026-12-16 ~04:00 · Literature via Valency (MCP connected in the session)
- Valency became accessible in this Claude Code session through the claude.ai connector. I ran 4 `semantic_search_papers` queries; the queries contain only scientific terms, with no project or personal data.
- `agent/literature_cache.json` contains notes **paraphrased from the abstracts only**, each with its citation:
  - BSE contrast versus kV (Aoyama et al. 2016, doi:10.1093/jmicro/dfv026): higher kV gives more Z contrast; at low kV, channeling and topography dominate.
  - BSE contrast due to defect density (Sato et al. 2016, doi:10.1093/jmicro/dfv022).
  - **Secondary carbides in HCCI destabilized at 980 °C** (Guitar et al. 2023, Sci. Rep., doi:10.1038/s41598-023-36364-1, from Mücklich's group, the same one behind the dataset; Wiengmoon 2021; Xiong 2024).
  - **Transfer of segmenters across etchings and modalities** (Goetz et al. 2021, arXiv:2107.13841, also from the Mücklich and Müller group): mIoU drops from 82 % to 61 % and to 50 % without domain adaptation.
  - Gray-level overlap between carbide and matrix (Gercek et al. 2025, arXiv:2511.11485).
  - For **ranges of eutectic carbide fraction in HCCI I did not find a specific source**, so the cache says so explicitly and no prior is invented.
- Decisions that may change, and that the `no_literature` ablation will measure: distrust the segmenter on microscopes or kV different from those used in training (Goetz), prefer BSE at high kV over low kV (Aoyama), and suspect false positives in Q980 (Guitar). Whether the literature helps decision-making will be measured by comparing decisions with and without `literature`, not by counting searches.

### 2026-12-16 ~06:00 · full_v1 trained and evaluated (standard and domain shift)
- Pipeline `bash eval/pipeline_full_v1.sh`: the 30 models (about 7-13 min each, sharing the GPU), then `seg/evaluate.py`, `eval/run_policies.py`, `eval/ds_segment.py` and `eval/ds_policies.py`. Extra images per fold listed in `results/inventory/extra_images_by_fold.csv` (482-486).
- **Standard evaluation of the starter (main result):** MAE with bse_low **1.81 pp** (subset_v1: 2.37) and with bse_high 1.25 (1.34). By view: se_high 2.74 and se_low 4.41. ROIs ≤ 5 pp: 12/12 in BSE and 9/12 in SE. Spearman std-error: 0.58 in cross-fit and 0.55 in test. The rule_policy@0.1 abstains unnecessarily in 25 % of cases (MAE 1.40 on the accepted ones, 0 wrong stops), so in utility it falls below always_low.
- **Domain shift (utility@0.1, macro):**

| conjunto | always_low | always_high | rule_policy@0.1 | calibrated_rule@0.1 | random_matched@0.1 | oracle |
|---|---:|---:|---:|---:|---:|---:|
| starter_tiles | +0.62 (ws 12 %) | **+0.90** | +0.62 | +0.40 (ws 17 %) | +0.50 | +0.93 |
| shifted | +0.11 (MAE 5.1, ws 29 %) | **+0.38** | +0.35 | +0.13 (cob. 0.89, ws 23 %) | +0.13 | +0.74 |
| llm_subset | −0.01 | **+0.51** | +0.28 | −0.03 | +0.03 | +0.87 |

- Honest reading:
  1. **The full dataset works as mitigation for the instrument shift:** in shifted, the MAE with bse_low drops from 12.2 to 5.1 pp and wrong stops from 43 % to 29 %.
  2. **The calibrated_rule is not robust.** With subset_v1 it is too cautious; with full_v1, too confident. Its calibrator is fitted with single-specimen models, whose error does not resemble that of the two-specimen model. This is a finding in itself: **calibrating confidence across specimens with 3 specimens does not transfer**, which is exactly what the challenge README asks to study.
  3. **always_high is the hardest control to beat** in almost all sets and with both segmenters. Only the calibrated_rule with subset_v1 on starter_tiles beats it (+0.81 versus +0.77).
  4. For the agent: the real bar is always_high on llm_subset (+0.44 with subset_v1 and +0.51 with full_v1). There is room up to the oracle (+0.80 / +0.87).
- Figures: `figures/domain_shift_full_v1.png` and `figures/domain_shift_subset_v1.png`.
- **Pending:** run the LLM agent. It needs `ANTHROPIC_API_KEY`; Claude Code's `/login` does not create an API key for the SDK.

### 2026-12-16 ~09:30 · POST HOC ANALYSIS (designed after seeing test): `high_gate@t` rule
- Instruction from Jesús: add a rule recalibrated a posteriori **only as a separate analysis**, labeled as "designed after seeing test". The main result and the pre-registration do not change.
- Design (motivated by what was seen in test): always_high wins in shifted but collapses on the VEGA3, where the calibrated_rule is right to abstain. `high_gate@t` acquires bse_low and bse_high, and accepts bse_high if P(ok|bse_high) ≥ t according to the fold's **pre-registered** logistic model (cross-fit, no held-out). Otherwise, it abstains. I sweep t ∈ {0, 0.1, …, 2/3} and report the whole curve. I do not choose t using test.
- Commands: `python eval/posthoc/posthoc_rule.py --config {subset_v1,full_v1}` → `results/domain_shift/<cfg>/posthoc/summary.json`; `python eval/posthoc/plot_posthoc.py` → `figures/posthoc_high_gate.png` (title in red: POST HOC).
- Utility@0.1 (macro). t = 0 is equivalent to always_high; t = 2/3 is the break-even threshold, which is not tuned:

| conjunto | subset_v1 t=0 | t=0.4 | t=2/3 | full_v1 t=0 | t=0.4 | t=2/3 |
|---|---:|---:|---:|---:|---:|---:|
| starter_tiles | +0.77 | +0.77 | +0.77 | +0.90 | +0.85 | +0.81 |
| shifted | +0.25 | +0.45 | +0.43 | +0.38 | +0.47 | +0.50 |
| llm_subset | +0.44 | +0.55 | +0.49 | +0.51 | +0.57 | +0.53 |

- Reading: **combining the good view (bse_high) with the calibrator only as an abstention gate** beats always_high and the pre-registered rules on shifted, with both segmenters and across the whole 0.2-2/3 range. What was failing in the calibrated_rule was mainly the choice of view (pessimistic priors), not the gate. With t = 2/3, which has nothing tuned, it still wins on shifted. **But it is post hoc**: the idea came from looking at test. If the LLM agent does not beat this curve, the honest conclusion will be that a simple two-step rule is enough.
- For the agent report: it will be compared with the pre-registered criterion (max of the pre-registered rules) and, separately and with the post hoc label, with high_gate@2/3.

### 2026-12-16 ~10:30 · Expert rules in the prompt + prompt rehearsal without API (NOT a result)
- **Jesús's expert rules** added to the SYSTEM (`agent/agent.py`) as rules 1-6, verbatim, translated into English like the rest of the prompt. Honest caveats:
  - **Rule 2 (VEGA3 = noise → abstain):** the VEGA3 noise had already been seen in dev with the mock (01:40 entry), but the idea that abstaining there pays off came from **looking at test results** (the VEGA3 on shifted). This is a possible mild contamination of the prompt with test. The natural ablation (removing rule 2) can be run if there is budget left over.
  - **Rule 4 (Vilella → do not use SE) contradicts the cross-fit data for this segmenter** (subset_v1, training specimens only). Percentage within 5 pp: se_high 77 % with Vilella versus 66 % with Nital. On Q980_0h_WC and Q980_9h_AC, se_high is the **best** view (90 % and 87 %, versus 82 % and 78 % for bse_high). The rule holds for thresholding intensities (see d' in the exploration entry), but the U-Net learns from edges. **I keep it, but I add to the prompt that, if a heuristic clashes with `crossfit_view_accuracy`, the measurement prevails.** Pending confirmation from Jesús.
  - Rule 6 ("fraction very different from similar samples"): to make it applicable, the context now includes `similar_training_regions`, the reference fractions of the 4 tiles from regions with the same etch and type in the segmenter's TRAINING specimens. They are training labels, and the code asserts that the episode's specimen is not among them. They vary a lot between tiles (0.00-0.71), so it is a weak prior.
- **New `agent/context.py`**, context derived only from training: `segmenter_training_conditions` (needed for rule 1), `similar_training_regions` and `crossfit_view_accuracy` (the cross-fit per-view accuracy rate on that SEM and kV, with n). It is **the same signal the calibrated_rule uses** to choose a view, so the comparison is fair. With `--no-metadata` no context is passed.
- **Rehearsal (`eval/rehearse.py`)**: I acted as the agent on dev episodes 0-3, with exactly the prompt, tools and images of the real agent. The reference is only revealed after deciding (`--reveal`).

| ep | condition | my decision | result |
|---|---|---|---|
| 0 | AsCast Nital Overview, Zeiss 10 kV | bse_low P(ok)=0.57 → I request bse_high (P=0.84, std 1.6 pp) → I accept 0.377 | error 1.35 pp ✓ |
| 1 | Q980_9h_AC Vilella Detail, VEGA3 10 kV | noise, P=0.09 → I abstain | ref = 0.00; bse_low (0.03) would have been right by luck; bse_high would have failed (5.3 pp) |
| 2 | Q980_9h_AC Vilella Overview, PFIB 5 kV | P=0.73 but unseen kV → I request bse_high: it matches (Δ 0.27 pp, IoU 0.92, P=0.88) → I accept 0.205 | **error 7.5 pp ✗: confident wrong stop** |
| 3 | AsCast Nital Detail, VEGA3 5 kV | noise, absurd f = 0.95 → I abstain | ref = 0.67 ✓ (bse_high also fails: 0.91) |

- **Where I reasoned badly or lacked information, and what I changed:**
  1. **The red contour from `look` is misleading:** with f = 0.95 (ep. 3) it drew the *holes* and looked like a small mask. I couldn't tell which side the carbide was on. → Now the predicted carbide is tinted red and the text gives the fraction. With the fill, the failure in ep. 2 is visible: smooth, bright, carbide-shaped regions are left without mask.
  2. **I took the bse_low/bse_high agreement as confirmation (ep. 2).** It is weak evidence: same contrast mechanism and same segmenter. → Added rule 7: agreement between the two BSE is weak; look for smooth, well-delimited regions without mask.
  3. **I didn't know which view usually works on each microscope and kV**, and I requested bse_high out of habit. The mock (the calibrated_rule logic) got ep. 2 right with se_low (1.8 pp) thanks to those rates. → Added `crossfit_view_accuracy`.
  4. **Units:** `fraction_std` = 0.038 is easy to misread (it is 3.8 pp). → Units explained in the prompt.
  5. Rule 1 could not be applied without knowing the training conditions. → Added to the context.
- Smoke test with the mock: works end to end, also with `--no-metadata`.
- My utility@0.1 on these 4 episodes: ≈ −0.32 (always_high would have scored ≈ −1.3). With n = 4 and dev, **it means nothing and is not reported**.

### 2026-12-16 ~12:00 · Agent ready to launch with a single command + cost estimate
- **Single command** (as soon as the key exists): `python eval/run_campaign.py`, with `--max-usd 100` by default and `--optional` for the extra stages.
  1. `estimate_cost.py --exact`: counts the real prefix with the token counting endpoint.
  2. **dev** with Sonnet 5.5, ×1 (24 episodes). It is followed by a **plumbing gate, not a performance gate**: it stops if more than 10 % of the episodes end with an error, a refusal, or without `decide`. I do not look at the dev utility to decide whether to continue, so as not to implicitly tune anything on dev.
  3. **test subset_v1 with Opus 5.5**: full, no_vision, no_literature and no_metadata, ×3 each (576 episodes). With `--optional`, additionally full_v1 Opus ×3 and subset_v1 Sonnet ×3.
  4. At the end, `summarize_agent.py` and `plot_agent.py` → `results/agent/<cfg>/test/summary.{json,md}` and `figures/agent_<cfg>.png`.
  - Before each stage it measures the actual spend in the traces (`usage`) and stops if it exceeds `--max-usd`. It is resumable.
- `run_agent.py`:
  - `--workers 4` (threads; the API is the bottleneck).
  - It prewarms the segmentation cache (label-free), so the threads do not touch the GPU.
  - The client uses `max_retries=8` with the SDK's backoff.
  - Smoke test with the mock: 6 episodes × 2 repetitions with 3 threads, resumption included. OK.
- `summarize_agent.py`, per repetition:
  - Macro-average per specimen, as in the pre-registration, and mean / min / max over repetitions.
  - Tokens and USD.
  - Tools used per episode and `served_models`, to detect fallbacks.
  - **Paired decision change between full and each ablation**: if removing `literature` does not change actions or views, Valency did not contribute, and this will be stated.
  - Compares against the pre-registered bar and the controls. It also shows, with its label, the post hoc high_gate@0.67.
- **Cost estimate** (`python eval/estimate_cost.py`; prices from the official docs as of 2026-12-16):
  - Opus 5.5: $4 input / $5 cache write / $0.20 read / $20 output per MTok.
  - Sonnet 5.5: $2 / $2.5 / $0.10 / $10.
  - Prefix ≈ 2.6k tokens (estimated at 3 characters/token), image ≈ 590 tokens, literature ≈ 1.1k.
  - Per-episode scenarios: low (4 turns, 1 image, 200 output tokens per turn), typical (7, 2, 400) and high (10, 3, 900).

| stage | episodes | USD low | typical | high |
|---|---:|---:|---:|---:|
| dev Sonnet ×1 | 24 | 0.40 | 1.16 | 3.27 |
| test subset_v1 Opus, 4 configurations ×3 | 576 | 19.3 | 55.4 | 156.9 |
| **mandatory total** | 600 | **19.7** | **56.6** | **160.2** |
| optional (full_v1 Opus ×3 + Sonnet ×3) | 288 | 7.2 | 20.8 | 58.9 |

  - The cost is dominated by **output** (reasoning with effort medium). The largest uncertainty is how much Opus reasons per turn. After the first dev episodes, the measured spend calibrates the estimate. With `--max-usd 100` the high scenario would not complete: one would have to drop to `--effort low` or cut ablations (no_metadata first).

### 2026-12-16 ~13:00 · Error analysis: confident failure and Nital grooves (descriptive)
- `python eval/error_analysis.py` → `figures/error_confident.png`, `figures/error_nital_grooves.png` and `results/exploration/error_analysis.json`. The labels are used only to describe failures that have already occurred; nothing is tuned.
- **A) Confident failure** (standard evaluation, cross-fit): the model trained only on AsCast, on Q980_9h_AC_Overview_Nital in se_low.
  - It predicts f = 0.0003 versus the reference 0.209: **error of 20.8 pp with std of 0.02 pp** and uncertain_px = 0.05 %.
  - The 5 members give between 0.0000 and 0.0005: **they all fail the same way**, so the ensemble std cannot detect it. It is a shared domain failure (SE low of a treated state seen by models that only saw AsCast), not noise between seeds.
  - In the same region, bse_low gives 0.145 (std 3.2 pp, error 6.3).
  - **Label-free signals that do give it away:** (1) the discrepancy with bse_low, 14.5 pp; (2) a fraction ≈ 0 in an Overview region, whose similar training regions are 0.09-0.31. These are exactly what `compare_views` and rules 6 and 7 of the prompt measure, and the `agree_first` feature of the logistic model.
  - In the std–error scatter plot (all subset_v1 predictions) it is the only point with error > 5 pp and std < 0.5 pp. The overall correlation holds: large errors come with std ≳ 1.5 pp, especially in SE.
- **B) Nital grooves** (AsCast_Detail_Nital, the fold of the held-out AsCast): the starter's "fitted" threshold, tuned on Q980, versus the fold's subset_v1 U-Net.
  - bse_high: the threshold gives f = 0.12 versus the reference 0.62 (**error of 50 pp**); the U-Net, 0.62 (**0.3 pp**).
  - se_high: the threshold gives 0.48 (14 pp error); the U-Net, 0.66 (3.5 pp).
  - **Correction to the exploration entry (2026-12-15).** There I wrote that "a global threshold in BSE confuses groove with carbide and fails by about 50 pp". Measured now, **the error is almost entirely missed carbide, not grooves taken for carbide**: false negatives in 53 % of the image and false positives in 2.8 %.
  - The mechanism: the black band of the groove and the edges occupy the dark end after the 1-99 % normalization. The carbide, medium gray and continuous phase (62 %), stays above the 0.55 threshold, calibrated on Q980, where carbide is the minority, dark phase. The groove pixels (proxy: < 5th percentile in a 6 px strip next to the edge, outside the carbide) are few (0.4 %); the threshold marks all of them as carbide, and the U-Net 66 % in BSE and 9 % in SE.
  - Reading: the confusion with grooves exists, but it is a second-order effect on the area. What breaks the threshold is the **change in fraction and continuous phase between states**, which the U-Net resolves by shape and texture.
- Implication for the agent: the expert's rule 3 (elongated black zones in SE with Nital may be grooves) is correct as a description, but its effect on the area is small with the U-Net. The subset_v1 cross-fit data (training only) show SE worse with Nital than with Vilella (se_high: 66 % versus 77 % within 5 pp), which is consistent with the direction of the rule.

### 2026-12-16 ~14:00 · README and video script (draft)
- `README.md` (new, at root): the problem, the main result (standard evaluation), the domain-shift extension with its table, the post hoc analysis with its label, the agent (with the "pending" gap), the error analysis, how to reproduce it (commands verified against the scripts) and the limitations.
- `docs/VIDEO_SCRIPT.md`: 3:00 draft in 7 blocks with timings, text to read and the figure for each shot. **[AGENT]** marks the gaps left for the agent's result. Notes: the trace to be shown is chosen with a rule fixed beforehand (the first one in the file), not the prettiest one, and there is a plan B if the agent loses.
- **Decision: README and script in English**, because the hackathon jury is international. The lab notebook and CLAUDE.md remain in Spanish. If Jesús prefers them in Spanish, translating them is immediate.
- Pending among what doesn't need the key: nothing blocking. The 1-2 page summary is still missing; it is best written once the agent's result is in; its structure is that of the README.

### 2026-12-16 ~15:00 · API credits: the key is read from a file outside the repo
- Instruction from Jesús: the key is in `D:\Proyectos\anthropic_key.txt`, outside the repo. The scripts read it only when they run; it is never printed, never copied into the project and not exported in the Claude session.
- New `agent/keyfile.py`. `make_client()` reads the file only when creating the client and passes the key to the SDK as `api_key=`, without touching `os.environ`. It rejects a key file that is inside the repo. If `ANTHROPIC_API_KEY` existed in the environment, it would take priority, although I don't use it. It is used by `AnthropicClient`, `estimate_cost.py --exact` and `run_campaign.py`, the latter to check that the key exists. CLAUDE.md and README updated. I have not read or displayed the contents of the file: I have only checked that it exists.
- Tasks 1 (post hoc rule) and 2 (expert rules in the prompt) of the new list **were already done** in the 09:30 and 10:30 entries (commits eaf533e and 6c0ecd7). I am not repeating them.
- **Cost estimate with real token counting** (`python eval/estimate_cost.py --exact`): prefix of 3 011 tokens (2.53 characters/token; I had previously assumed 3.0).
  - **dev with Sonnet ×1 (24 episodes): 0.42 / 1.19 / 3.33 USD** (low / typical / high).
  - **Each test configuration with Opus ×3 (144 episodes): 5.1 / 14.3 / 40.0 USD.**
  - The 4 mandatory configurations: 20.7 / 58.5 / 163 USD.
  - The actual measurement from the first dev run will replace this estimate.

### 2026-12-16 ~16:30 · Agent on dev: 3 prompt iterations (dev only) and freeze
- `python eval/run_agent.py --split dev --model claude-sonnet-5-5 --reps 1` (24 episodes). New `eval/dev_baselines.py`: controls on the same dev episodes, using training labels, which are allowed. The mock does not work as a control on dev: its calibrator includes those episodes, so its +0.74 is optimistic.
- **Controls on dev**: always_low −1.01, always_high −0.24, best view according to the cross-fit prior +0.02, oracle +0.88. Dev is harder than test because it uses single-specimen models.

| iteration | change | U@0.1 | coverage | wrong stops | cost (C) | USD |
|---|---|---:|---:|---:|---:|---:|
| 1 | prompt with the expert rules (state as of 12:00) | +0.11 | 0.38 | 8 % | 0.37 | 0.35 |
| 2 | "distrusting means buying a better view, not abstaining", with the value of a view ≈ λ·cost versus +1; abstain without buying only if there is noise or no view is good; field `condition_seen_by_segmenter` | +0.30 | 0.60 | 8 % | 0.55 | ~0.43 |
| 3 | rule 1 made operational: with an unseen condition, do not accept bse_low alone; confirm with a second good view, preferably from another detector | **+0.43** | 0.62 | 4 % | 0.74 | ~0.42 |

- Diagnosis of iteration 1: the agent abstained after bse_low **without buying another view** in 9 episodes where some view was correct. It applied "distrust" (rule 1) as "abstain". It also confused the Helios G4 PFIB with the training NanoLab ("conditions match"); hence the boolean field.
- Diagnosis of iteration 2: there were 2 wrong stops. The first, the PFIB at 5 kV t0, is the same episode that fooled me in the trial run: it accepted bse_low alone saying "unseen conditions, moderate confidence". The second, AsCast Detail Vilella PFIB at 10 kV, misses by 5.1 pp with all views between 4 and 5 pp: bad luck, not a reasoning error. It still fails in iteration 3, as expected.
- **Tool use** (iteration 3, per episode): 1.9 request_view, 1.9 segment, 0.54 look and **0 literature**. The agent **never consulted the literature** on dev. I have not added instructions to force it, because that would only inflate the number of calls. Whatever it contributes will show up in the no_literature ablation; if it comes out null, that will be stated. The expert rules in the prompt already capture part of that literature.
- Measured tokens per episode (Sonnet, iteration 3): 3.5 turns; 4.4k cache write, 9.8k cache read and 0.55k output. **0.017 USD per episode.** With the same tokens on Opus it would be 0.035 USD, about 5 USD per configuration ×3 (144 episodes). My "typical" estimate of 14 USD overestimated the output. **Estimate for test**: 4 mandatory configurations ≈ 20-30 USD; the optional ones (full_v1 with Opus and subset_v1 with Sonnet) ≈ 8-10 USD.
- Noise: a single repetition on dev, so the difference between iterations includes sampling variation. I did not do more iterations so as not to overfit to 24 episodes.
- **Frozen**: hashes and test plan in `eval/PREREG_domain_shift.md` §7. Decision: also launch the secondary ones (`--optional`), because they fit comfortably within the 100 USD cap.

### 2026-12-16 ~19:00 · AGENT RESULT ON TEST (pre-registered, reported as is)
- Command: `python eval/run_campaign.py --optional --max-usd 100`. The dev gate passed (0/24 errors). **Total measured spend: 26.85 USD**: dev 0.42 + Opus 5.8 / 4.4 / 5.8 / 3.7 + full_v1 4.9 + Sonnet 1.8. There were 0 errors and 0 refusals, and `served_models` = always the requested model, with no fallbacks. The frozen files (`agent/`, `eval/run_agent.py`) have not changed since commit a8ea68c (empty `git diff`).
- **llm_subset, U@0.1, macro per specimen; mean [min, max] over 3 repetitions:**

| run | U@0.1 | coverage | MAE accepted | wrong stops | cost (C) | change vs full |
|---|---:|---:|---:|---:|---:|---:|
| **Opus full (subset_v1)** | **+0.42 [+0.33, +0.53]** | 0.76 | 2.12 | 8 % | 1.11 | |
| Opus no_vision | +0.44 [+0.39, +0.46] | 0.58 | 2.06 | 1 % | 1.24 | action 19 %, views 38 % |
| Opus no_literature | +0.33 [+0.21, +0.42] | 0.78 | 2.25 | 11 % | 1.17 | action 10 %, views 25 % |
| Opus no_metadata | +0.26 [+0.26, +0.28] | 0.74 | 2.73 | 15 % | 0.36 | action 19 %, views 89 % |
| Sonnet full (subset_v1) | +0.41 [+0.38, +0.46] | 0.61 | 2.08 | 3 % | 1.01 | |
| Opus full (full_v1) | +0.40 [+0.35, +0.45] | 0.88 | 2.23 | 14 % | 0.60 | |

- Controls on llm_subset, U@0.1 (subset_v1 / full_v1):
  - **pre-registered bar** (max. rule without LLM): +0.34 / +0.28;
  - always_high: +0.44 / +0.51;
  - high_gate@2/3, POST HOC: +0.49 / +0.53;
  - oracle: +0.80 / +0.87.
- **Honest reading:**
  1. **Pre-registered criterion: met on average** with subset_v1 (+0.42 vs. +0.34) and with full_v1 (+0.40 vs. +0.28). But the worst repetition of subset_v1 (+0.33) sits at the bar: the advantage is not robust across repetitions.
  2. **The agent does not beat the trivial control always_high** (+0.42 vs. +0.44 with subset_v1; +0.40 vs. +0.51 with full_v1). Nor does it beat the post hoc two-step rule (+0.49 / +0.53). **An LLM adds nothing over "always buy the good view and, at most, abstain with the calibrator".**
  3. Where it wins and where it loses, by microscope (subset_v1, agent vs. always_high):
     - **VEGA3**: +0.13 vs. −0.10. It abstains in 61 % of episodes, and there it does "know when to stop".
     - **Helios NanoLab at 5/20 kV**: +0.52 vs. +0.90. It abstains 25 % of the time unnecessarily: rule 1 ("be distrustful if the condition is not the training one") makes it too cautious precisely where the image is good.
     - PFIB (0.68 vs. 0.70) and Zeiss (0.34 vs. 0.38): tie.
     - By episode and repetition: better than always_high by more than 0.5 in 17/144 and worse in 31/144.
     - With full_v1 it wins on the Zeiss (0.73 vs. 0.38) and loses on the PFIB, the NanoLab and the VEGA3.
  4. **Vision: adds nothing.** Without `look`, utility is equal or better (+0.44 vs. +0.42), with fewer wrong stops (1 % vs. 8 %) and less coverage. With the image, the agent talks itself into accepting more often and makes more mistakes.
  5. **Literature (Valency): adds nothing to the decisions.** The agent called it in **1 % of episodes** (0.01 calls per episode). The full − no_literature difference (+0.09) is variation across repetitions, not an effect of the content: the ranges overlap and the tool was barely used. What did enter the decisions are the expert heuristics included in the prompt, some of them supported by that literature (Goetz 2021 on the drop under domain shift; Guitar 2023 on secondary carbides at 980 °C). No ablation measures that pathway.
  6. **Metadata (training context + state, etch, SEM, kV): this is what contributes most.** Without it, it drops to +0.26: it buys far fewer views (cost 0.36 vs. 1.11) and commits twice as many wrong stops (15 %). The cross-fit precision per view is the signal that guides what to buy.
  7. Sonnet ≈ Opus (+0.41 vs. +0.42) at a third of the cost.
- Example traces chosen by fixed rule (first episode, first wrong stop and first abstention of rep0): `eval/agent_traces.py` → `results/agent/subset_v1/test/claude-opus-5-5__lam0.1__full/example_traces.md`. The first episode is a genuinely good example: at 5 kV, the agent discards bse_low because it "counted the groove edges as carbide", buys SE (cross-fit 0.97) and accepts with an error of 3.4 pp.
- Figures: `figures/agent_subset_v1.png` and `figures/agent_full_v1.png`.
- Nothing is tweaked after seeing test. Any improvement (for example, softening rule 1 when the high-cross-fit-precision view agrees) would be post hoc.

---

## 2026-12-16 ~17:00 · ROUND 2 PRE-REGISTERED AND FROZEN (nothing evaluated on it)
**What:** second round with 48 new shifted episodes (`round2_subset`, seed 2, no overlap with `llm_subset`), decided after round 1 to test ideas 1 (Claude designs the rule in code) and 3 (measurable Valency: arms with and without literature notes). Idea 2 (hybrid) is discarded because it was born from seeing test. Round 1 remains the declared result. Full detail in `eval/PREREG_domain_shift.md` §8.
**Changes:**
- `eval/ds_manifest.py` adds `round2_subset`. It was checked that the rest of the manifest remains identical.
- `eval/run_agent.py` accepts `--split round2`.
- New: `eval/round2/{design_policy.py, sandbox_runner.py, eval_round2.py}`.
**Decisions:**
- **Claude designs via the API in clean sessions, not me**, because this session has already seen round 1. The prompt is neutral and frozen by hash.
- The designer only sees cross-fit data from the fold's 2 training specimens. It evaluates its drafts with cross-validation between them and never sees the held-out.
- 3 designs × 2 arms × 3 folds = 18 Opus 5.5 sessions (effort medium, like the agent). Cap of 30 USD.
- **What has already been seen is declared:** shifted aggregates (which include these 48), label-free segmentations and `high_gate`. `high_gate@2/3` becomes confirmatory.
**Evaluator validation** (on round 1, without touching round 2): an always_high code policy gives +0.44, and the references reproduce round 1 (+0.44 / +0.49 / Sonnet agent +0.41).
**Next:** launch the 18 designs and the Sonnet agent ×3, version the designs, evaluate once and, in parallel, write the 1-2 page summary.

## 2026-12-16 ~17:20 · Round 2: technical fix before designing
The first design session failed in the client, before any call (0 tokens): the SDK requires streaming if `max_tokens` = 32000. It is lowered to 16000, as in the agent, and declared in PREREG §8.7 with the new hash. Nothing else changes.

## 2026-12-16 ~18:00 · Round 2: 18 designs done and versioned (BEFORE evaluating)
- **Designs:** 18 design sessions (2 arms × 3 repetitions × 3 folds), all served by `claude-opus-5-5`. None forced (all submitted on time). Cost: 6.62 USD (0.38 per session).
  Command: `python eval/round2/design_policy.py --arm {lit,nolit} --rep {0,1,2}`.
- **Internal cross-validation** (U@0.1, only between the two training specimens; this is not test):
  - AsCast fold: 0.78-0.82;
  - the two Q980 folds: 0.23-0.35.
  - always_high in that same validation, on the AsCast fold: 0.35.
- **Literature in the lit arm:** all 9 designs declare at least one note used; `segmenter_domain_shift` in 9/9 and `bse_contrast_voltage` in 7/9.
- **Example** (lit rep0, AsCast): starts with se_low, moves up to se_high if the ensemble std is high and abstains if it is still high; the thresholds are fixed, not tuned per cell.
- **Frozen agent** with Sonnet ×3 on round2_subset: 144/144 episodes and 0 errors. Its log has not been looked at yet.
- Hashes of the `policy.py` files in `results/round2/designs/policy_hashes.sha256`.
- **Next:** `python eval/round2/eval_round2.py`, only once.

## 2026-12-16 ~18:15 · ROUND 2 RESULT (evaluated only once, as is)
Command: `python eval/round2/eval_round2.py` → `results/round2/summary__round2_subset.{json,md}`. Results on round2_subset (48 new episodes), subset_v1, U@0.1, macro per specimen:

| policy | U@0.1 | coverage | wrong stops |
|---|---:|---:|---:|
| Claude designs the rule, with literature (3 designs) | +0.24 [+0.13, +0.44] | 0.65 | 10 % |
| Claude designs the rule, without literature (3 designs) | +0.24 [+0.19, +0.30] | 0.61 | 9 % |
| always_high | **+0.32** | 1.00 | 19 % |
| rule_policy@0.1 / calibrated_rule@0.1 | +0.22 / −0.06 | | |
| high_gate@2/3 (designed after round 1, fixed before this one) | **+0.40** | 0.65 | 4 % |
| frozen agent from round 1 (Sonnet ×3) | +0.14 [+0.05, +0.23] | 0.64 | 13 % |
| random_up@0.5 / random_matched@0.1 (seeds 0-19) | +0.06 [−0.12, +0.29] / +0.04 [−0.10, +0.19] | | |
| oracle_view | +0.73 | | |

**Pre-registered verdicts (§8.4):**
- **H1 is NOT met.** The policies designed by Claude (+0.24) beat the pre-registered rules (+0.22, narrowly) but not always_high (+0.32). The worst design scores +0.13. The same happens in the arm without literature.
- **H2: no evidence of a contribution from Valency.** The lit − nolit difference is 0.00. The lit designs do declare notes used in rules, but that does not change the result.
- **H3 is met.** high_gate@2/3 (+0.40) > always_high (+0.32). The post hoc rule from round 1 is confirmed on new data. It is the only positive result of round 2.
- **The round 1 agent does not replicate.** With Sonnet it scores +0.14, below the pre-registered rule (+0.22) and always_high. In round 1 it scored +0.41.

**Why the designs fail (exploratory, described after seeing the result):**
- Per specimen, the designs beat always_high on the Q980 folds: lit +0.40/+0.49 and nolit +0.51/+0.35, versus +0.33/+0.32.
- They lose heavily on the AsCast fold: −0.18/−0.14 versus +0.32. That fold is precisely the one that looked best in the internal cross-validation (0.78-0.82).
- Designed with the two heat-treated specimens, they learned that the SE views are the most reliable (true for those) and go to se_low/se_high. On the as-cast specimen that fails: Helios −0.04 versus +0.90 for always_high.
- Cross-validation between two similar specimens gave false confidence. It is the same phenomenon as in round 1 (confidence calibrated across specimens does not transfer), now in a policy written by the LLM.

**Round 2 cost:** 6.62 USD for design plus 1.83 USD for the Sonnet agent = **8.45 USD**. It is below the 30 USD cap.
**Thursday 15:00 notice:** does not apply; round 2 was evaluated on Wednesday at ~18:15.

## 2026-12-16 ~18:30 · Documents updated with round 2
README (new section "Round 2"), `docs/SUMMARY.md` (section 4 and conclusions) and `docs/VIDEO_SCRIPT.md` (block 1:25-1:50, ~2 min in total) reflect the result as is: the rules designed by Claude do not beat always_high, Valency does not contribute, the round 1 agent does not replicate and high_gate@2/3 is confirmed. **Pending:** review the length of the summary (target of 1-2 pages) and record the video.

## 2026-12-16 ~18:50 · Summary trimmed and script reordered
- **`docs/SUMMARY.md`:** goes from 1350 to ~1060 words, about 2 pages at 11 pt (estimated; there is no pandoc to check it in PDF).
  - Headline: "high_gate@2/3 is confirmed on new data; learned policies do not transfer across specimens".
  - Round 1 and round 2 in a single table. high_gate appears as post hoc in round 1 and as fixed in advance in round 2.
  - The per-fold analysis is marked as exploratory.
- **`docs/VIDEO_SCRIPT.md` v3:** starts with the headline, not with the agent. Order: headline → task → why it is hard → round 1 → round 2 → closing. 243 words of narration (~1:45 at 140 words/min, with margin for pauses). The production notes ask for high_gate and the per-fold analysis to be labeled on screen.

## 2026-12-16 ~20:00 · Translation to English, license, .gitignore, secret check, publication
- **Translated to English** (with the Anthropic API: Sonnet 5.5 for code, Opus 5.5 for documents):
  - this lab notebook and the pre-registration, with the Spanish originals kept verbatim in `docs/original_es/`;
  - comments, docstrings, printed messages and figure labels in 37 code files, plus the Markdown result summaries.
  - README, `docs/SUMMARY.md` and `docs/VIDEO_SCRIPT.md` were already in English. CLAUDE.md stays in Spanish: it holds the working instructions for the assistant, not project documentation.
- **Checks:**
  - Documents: same number of headings, numbers (1836/1836 in the lab notebook, 467/467 in the pre-registration) and code spans as the originals.
  - Code: for every Python file, the syntax tree with strings masked is identical. In the files whose strings reach a model (agent, environment, context, round-2 designer and sandbox), only comments and docstrings changed; this is checked automatically.
  - Behaviour: re-running the round-2 evaluation with the translated code gives identical numbers.
  - Declared in PREREG §9; the frozen versions remain those of the commits named in §7-§8.
- **Figures:** all 11 regenerated with English labels. One long title was wrapped onto two lines.
- **`.gitignore`** rewritten in English. It now also excludes key and secret files (`.env*`, `*.key`, `*.pem`, `*key*.txt`, `*secret*`, `*credentials*`, `anthropic_key*`) and more weight and data formats. No tracked file matches the new rules.
- **MIT license** added (`LICENSE`). The README notes that the starter keeps its own license and that the data (Zenodo, CC BY) are not redistributed.
- **Secret check:** the full history (`git log --all -p`) and the current tree were searched for Anthropic, GitHub, AWS, Slack and Google key patterns and for files named like keys or credentials. Nothing was found; the only match is the loader `agent/keyfile.py`, which contains no key. The user's email address does not appear either.
- Translation cost: 2.74 USD (measured).

## 2026-12-16 ~20:15 · CLAUDE.md removed from the public repo
At the user's request, `CLAUDE.md` (local assistant instructions) is no longer tracked and is now in `.gitignore`. The local file is unchanged. It still exists in older commits, because the history was not rewritten.

## 2026-12-16 ~20:30 · History rewritten to remove CLAUDE.md
- With the user's agreement, `CLAUDE.md` was removed from every commit with `git filter-branch --index-filter`, then pushed with a force push.
- Before the rewrite, a full backup bundle was saved outside the repo (`D:\Proyectos\MicHackaton-3.19_backup_before_rewrite.bundle`).
- Checks: same 37 commits, with the same messages, dates and order, and no commit in `main` touches `CLAUDE.md`.
- Commit references in this lab notebook and in the pre-registration were updated (old → new table in PREREG §10, full map in `docs/original_es/commit_id_map.txt`). The Spanish originals keep the old IDs verbatim.

## 2026-12-17 12:10 · External review (Jorge's Claude) and corrections, all from saved results
From now on, entry times are taken from the clock when the entry is written, not estimated.
- **Review received** (a teammate's Claude session cloned the repo and recomputed from saved predictions). Verdict 7/10: method is serious, but the headline "confirmed on new data" does not hold. I checked every number it gave; **all of them reproduce**.
- **New post hoc analysis** `eval/posthoc/robustness.py` → `results/posthoc/robustness.{json,md}` (no training, no API). `high_gate@2/3` − `always_high`, U@0.1, macro by specimen:
  - round 1: +0.04, 95 % bootstrap over regions [−0.17, +0.27], avoids 6 wrong stops / rejects 10 correct;
  - round 2: +0.08 [−0.19, +0.38], 7 / 10;
  - 496 shifted: +0.18 [+0.05, +0.29], 88 / 88 (but this is where the gate was designed).
  - Without VEGA3: −0.06 / −0.01 / +0.02. With penalty −1: −0.08 / −0.06 / +0.00; with −3: +0.17 / +0.23 / +0.35.
  - VEGA3 over 496: `always_high` −0.63 (51 % wrong stops), `high_gate` +0.01.
  - Agent (Opus, round 1): action disagreement full vs full between reps 8 %, vs no_vision 19 %, vs no_literature 9 %, vs no_metadata 19 %. Wrong stops: full 8 %, no_vision 1 %, no_literature 11 %, no_metadata 15 %.
- **Times checked.** The "~" times in this notebook and in PREREG §7-§8 were wrong (e.g. "agent frozen ~16:30", "agent result ~19:00"). Git commits and file mtimes give the real, clean order: dev iterations 11:42-11:46, freeze `a8ea68c` 11:47, test runs 11:52-12:42, result `9a579b0` 12:44; round 2 prereg `674ec1b` 16:57, designs 16:59-17:05, committed `db64e4a` 17:05:43, evaluation 17:06:31, result `2585dad` 17:07. Recorded in PREREG §11 (old sections untouched).
- **Hashes checked.** `eval/verify_hashes.py`: all 14 pre-registered sha256 match the files in the named commits; 11 as CRLF, 3 (round-2 scripts) as LF, because they were hashed on Windows with whatever line endings were on disk.
- **Docs corrected** (README, SUMMARY, video script v4): new headline ("Claude lost to always-buy-the-good-scan; a simple gate beat both, mostly on near-noise VEGA3 images; suggestive, not conclusive"); round 2 described as same regions/tiles under other conditions; "vision did not change decisions" → "changed actions, not utility"; "learned policies do not transfer" narrowed to view choice; "bottleneck is specimen diversity" → untested, instrument diversity equally possible; script no longer says every number is pre-registered.
- **Use of AI tools declared** in README and SUMMARY (Claude Code wrote most code/docs; Jesús's decisions listed). **Jesús must check that paragraph.**
- **Deliverables added:** `notebooks/results.ipynb` (built by `notebooks/make_results_notebook.py`, executed, reads saved results only: tables, one trace, error-cost-coverage curve, robustness); `docs/SUMMARY.pdf` (2 pages, `docs/build_summary_pdf.py`, Edge headless; `pip install markdown==3.7` in `mic319`, docs only).
- Posthoc per-episode CSVs are now versioned as `.csv.gz` so `robustness.py` runs on a fresh clone.
- Not done, on purpose: no round 3 (same three specimens).
- Pending: Jesús reviews the AI-use paragraph and the script; record the video; submit (export SUMMARY.pdf or paste into Google Doc).

## 2026-12-17 ~12:30 · Team credit and AI note simplified
- README and SUMMARY now say "Team MicroSapiens" with the six members' names, instead of "one-person project". There is no per-person breakdown; the challenge does not ask for one.
- The "Use of AI tools" note is now short and neutral: Claude Code was used as a pair programmer for the code and analyses and helped draft the documentation; the research question, rules, design and decisions are the team's. SUMMARY.pdf regenerated (2 pages).

## 2026-12-17 ~13:15 · Slides for the video
- `docs/slides/video_deck.pptx` (8 slides, 16:9), generated by `docs/slides/build_deck.js` (pptxgenjs installed outside the repo). There is one slide per block of the v4 script; the headline and closing blocks take two slides each. The narration is in the speaker notes. All numbers are taken from the README, robustness.md and the saved results. Chart labels are written with a literal "." so a Spanish-locale PowerPoint does not show "+0,44".
- Checks: the skill validator passes, and the deck was exported to PDF through PowerPoint and inspected slide by slide.

## 2026-12-17 ~13:40 · Video script v5, organised by slide
- The narration now lives in a single file, `docs/slides/narration.json`. It feeds both the deck's speaker notes (`build_deck.js`) and `docs/VIDEO_SCRIPT.md` (`docs/slides/make_script.py`), so the two cannot drift apart. Each slide shows the time, what is on screen, the text and a cue for when to move on ("next slide after: …").
- Changes: added the spoken introduction ("Hi, I'm Jesús, from team MicroSapiens…"); dropped "Folds by specimen…"; trimmed to 262 words. That is about 1:52 of speech, or ~2:04 counting 1.5 s per slide change (the brief says ~2 min).
