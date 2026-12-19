# Presentation review package — manifest

- **Package:** `BeyondVision_Final_Presentation.zip`, built 2026-12-17T00:39:59+01:00 by `scripts/make_presentation_package.py`
- **Git commit:** `f368a41fb43284bea99ae44b30456fa690b845be` (research repository, local, clean working tree; no remote, nothing pushed)
- **Delivery material unchanged since** `d34c682b541f2c35e80e0e037c863e2b16c58342`, the commit the two submission copies were built from: `git diff` over the packaged files is empty. Later commits add only this packaging script, its test and log entries.
- **Files:** 31 + this manifest, 4.1 MB before compression; every file is a byte-for-byte copy under its repository path (PNG data is not re-encoded; ZIP compression is lossless).
- **Purpose and limits:** internal review of presentation only. The package contains slides and figures that show the organisers' AFM image and held-out choices (section 5). Building it authorises no publication, push or submission. Research results, frozen models, the evaluation protocol and the wording of abstract, narration and slides are as committed; nothing was rerun, refitted or redrawn for this package.

## 1. Abstract

- `docs/ABSTRACT.md` — source; **713 words** (761 whitespace-delimited tokens including table markup and heading marks).
- `docs/abstract/Beyond_Vision_Abstract.pdf` — **2 pages** (A4, Arial 10.5 pt, margins 18 / 19 mm; the text ends on page 2, about 1.4 pages were used when it was built). Printed from the `.html` by headless Chrome.
- `docs/abstract/Beyond_Vision_Abstract.docx` — for upload to Google Docs (pandoc, reference document with reduced type and margins). Pagination in Google Docs has **not** been checked.
- `scripts/build_abstract.py` — rebuilds the three files from the Markdown source (needs pandoc and Chrome).
- Contains one table (held-out accuracy) and no figure.

## 2. Video

- `docs/VIDEO_SCRIPT.md` — narration **251 words**; shot list 0:00–1:56 (116 s). Spoken time ≈ 100 s at 150 words per minute, ≈ 116 s at 130; target ≈ 2 minutes. **Not recorded.**
- Title: *Beyond Vision: Same Image, Different Preferences — Reverse-engineering AI decision-making in autonomous microscopy*.

| # | Slide | Time | Dwell | Words | Pace needed (wpm) | Narration |
|---|---|---|---|---|---|---|
| 1 | `01_title.png` | 0:00–0:14 | 14 s | 36 | 154 | An AI agent looks at twenty small patches of one microscope image and picks one, a hundred times per run. We see only the patches and the picks. What does it behave as if it values? |
| 2 | `02_model.png` | 0:14–0:27 | 13 s | 26 | 120 | We describe each patch with eleven simple image features and fit a small choice model: a weighted sum, turned into a probability over the twenty candidates. |
| 3 | `03_protocol.png` | 0:27–0:40 | 13 s | 27 | 125 | The last thirty decisions of every run were locked away. Models, baselines and the comparisons to test were frozen and reviewed before those labels were opened, once. |
| 4 | `04_accuracy.png` | 0:40–0:58 | 18 s | 40 | 133 | On the held-out decisions, chance is five percent. Our frozen models reach twenty, twenty-three and forty-seven percent: above chance in all three runs. The organisers' brightness baseline gets zero, four and nine of thirty, a gap we did not test. |
| 5 | `05_rewards.png` | 0:58–1:14 | 16 s | 42 | 158 | The first run behaves as if it prefers strong curvature: dark valleys and band edges. The second, smoother patches that are bright for their own range. The third, fine edges with little spread once each patch is rescaled to its own range. |
| 6 | `06_maps.png` | 1:14–1:22 | 8 s | 16 | 120 | On the image, each run's held-out picks tend to fall where its own map is dark. |
| 7 | `07_contrasts.png` | 1:22–1:31 | 9 s | 15 | 100 | Four comparisons were fixed in advance. All four met their criterion on the held-out decisions. |
| 8 | `08_transfer.png` | 1:31–1:41 | 10 s | 17 | 102 | The runs show different revealed preference patterns: only each run's own model ranks its picks above chance. |
| 9 | `09_limits.png` | 1:41–1:56 | 15 s | 32 | 128 | The limits: one image, thirty held-out decisions per run, and predictive models of behaviour, not the agent's reasoning or prompt. Everything, including what did not hold up, is logged in the repository. |

| Slide | Pixels | On the slide | Content |
|---|---|---|---|
| `reports/video/01_title.png` | 1920 × 1080 | Title; the AFM image with the 20 candidate windows of one decision outlined, the 20 patches themselves, and the pick framed (`gpt0`, development decision 0) | shows the organisers' AFM image, 20 patches, candidate positions and one development-step choice |
| `reports/video/02_model.png` | 1920 × 1080 | Schematic: patch → 11 features → weighted utility → softmax over 20 candidates → pick | schematic, no data |
| `reports/video/03_protocol.png` | 1920 × 1080 | Timeline: decisions 0–69 development, 70–99 held out; freeze → review → evaluate once → report | schematic, no data |
| `reports/video/04_accuracy.png` | 1920 × 1080 | Held-out top-1 per run against chance and the organisers' baseline | aggregate numbers only |
| `reports/video/05_rewards.png` | 1920 × 1080 | Explanation-model coefficients of the three runs by feature family | aggregate numbers only |
| `reports/video/06_maps.png` | 1920 × 1080 | AFM image and the three utility maps with each run's 30 held-out picks | shows the AFM image **and** held-out choices |
| `reports/video/07_contrasts.png` | 1920 × 1080 | The four pre-specified comparisons with estimates and intervals | aggregate numbers only |
| `reports/video/08_transfer.png` | 1920 × 1080 | 3 × 3 mean-rank transfer between runs | aggregate numbers only |
| `reports/video/09_limits.png` | 1920 × 1080 | What the result does and does not show; team line | text only |

**How the slides are made.** `scripts/make_video_assets.py` is the only editable source (no PowerPoint or Keynote file): matplotlib 3.11, 16 × 9 in at 120 dpi = 1920 × 1080, white background. Font: matplotlib's default, DejaVu Sans (no font file is set or packaged); title 34 pt bold, subtitle 21 pt, body 17–27 pt, footer 17 pt; base sizes in the `STYLE` dictionary. Colours: `gpt0` #257de0, `gpt1` #f47230, `gpt2` #00b894 (fixed per run everywhere); text #191919, secondary text #666666, grid #e6e6e6, panels #f3f3f3; maps use a one-hue light-to-dark ramp per run (`RAMP` in `scripts/make_figures.py`). Slides 2, 3 and 9 are drawn from fixed text; 4, 5, 7 and 8 read `reports/locked_eval.json`, the freeze records and DEV summaries (`--aggregate` redraws these seven without raw data); 1 and 6 need the raw data, 6 also the per-step file, so they can only be redrawn on the research machine.

## 3. Figures

Six final figures in `reports/figures/`, PNG at 200 dpi (matplotlib, DejaVu Sans, base size 9 pt, title 11 pt bold, note 7.5 pt; same colours as the slides). **No vector version exists**; the scripts write PNG only. `scripts/make_final_report.py` draws them (style constants in `scripts/make_figures.py`); both need the repository's `src/dmf` package and are included for reading and for visual edits, not to be run from this package. Each figure carries its own title and a caption note at the bottom; the full note text is in the `finish(...)` calls of the script.

| Figure | Pixels | Title on the figure | What it shows | Conclusion it supports | Content | Redrawing needs |
|---|---|---|---|---|---|---|
| `reports/figures/final_accuracy_locked.png` | 2481 × 1229 | Held-out prediction: all three GPT traces above chance; gpt2 is the most predictable | Top: top-1 hits of 30 held-out decisions per trace with nominal Wilson 95 % intervals, for the frozen prediction model (filled dot, the pre-specified primary endpoint), the explanation model, the best single-feature rule found on steps 0–69 and the organisers' example reward (largest mean intensity); chance is 1.5 of 30. Bottom: the place of the chosen candidate in the prediction model's ordering of the 20. | The frozen prediction models score 6, 7 and 14 of 30 (20 %, 23 %, 47 %) against 5 % chance; all three pass the pre-specified one-sided binomial test at 0.05 / 3. The gap between `gpt2`'s 14 / 30 and the organisers' baseline (9 / 30) was not tested. Same image, unseen candidate sets — not new image content. | held-out choices as a histogram of model ranks (lower row); no image content | summary result; lower row needs the per-step file |
| `reports/figures/final_contrasts_locked.png` | 2467 × 985 | The four statements fixed in advance all hold on the held-out decisions | The four pre-specified directional comparisons: held-out estimate with its Bonferroni-adjusted 98.75 % bootstrap interval, next to the development estimate with its nominal interval. | All four met their held-out criterion: separate vs shared weights for `gpt0`/`gpt1` +0.41 nats per decision [0.18, 0.63]; `gpt0` curvature-feature ablation +0.40 [0.14, 0.67]; `gpt2` edges-family ablation +0.60 [0.10, 1.09]; `gpt0` model on `gpt2`'s choices, mean rank − 0.5 = −0.29 [−0.39, −0.16]. Incremental predictive information, not a causal or physical attribution. | aggregate numbers only | summary result and DEV summaries |
| `reports/figures/final_reward_functions.png` | 2235 × 911 | Reward functions of the three GPT traces — explanation models | Coefficients of the 11 standardised patch-content features (four families) of each trace's explanation model, fitted on steps 0–69, with the 95 % range over 300 bootstrap refits of the whole pipeline (stability); held-out top-1 in each panel title. | `gpt0` behaves as if it prefers a positive-curvature proxy (dark valleys, band edges); `gpt1` smoother patches that are bright relative to their own range (families and direction only); `gpt2` fine-scale edges with lower spread, both measured on the patch rescaled to its own range. Read families and direction, not single coefficients. | aggregate numbers only | freeze records and DEV summaries |
| `reports/figures/final_preference_maps.png` | 2498 × 826 | What each trace behaves as if it values, mapped onto the AFM image — with its held-out choices | The AFM image and, per trace, the content utility of the 20 × 20 window centred at every pixel under the explanation model, as a percentile among all windows (darker = higher); circles mark the centres of the 30 candidates the trace chose on steps 70–99. | Each trace's held-out choices tend to lie where its own utility map is high, and the three maps differ. Utility of a patch, not a choice probability: a choice depends on the 19 rivals offered with it. | shows the AFM image **and** held-out choices | raw data and the per-step file (local only) |
| `reports/figures/final_chosen_vs_predicted.png` | 2344 × 1477 | Chosen patch against the frozen model's first choice — the first twelve held-out decisions of each trace | For steps 70–81 of each trace, in order and without selection: the chosen patch above the prediction model's first choice; a coloured frame marks agreement, "#k" gives the chosen candidate's place among the 20. | Shows what hits and near misses look like; an illustration of the accuracy result, not separate evidence. | shows the organisers' patches **and** held-out choices | raw data and the per-step file (local only) |
| `reports/figures/final_transfer_locked.png` | 2396 × 772 | Only the own-model point estimates are above chance | Mean rank (minus 0.5) that each trace's frozen prediction model gives the candidates each trace chose, 3 × 3, held-out with nominal 95 % bootstrap intervals and development values as diamonds. | Own-model estimates +0.31, +0.29, +0.36; the six cross-trace estimates lie between −0.29 and −0.03. Descriptive except one cell (`gpt2`'s choices under the `gpt0` model); two cross-trace intervals include zero. Predictive heterogeneity between runs, not evidence about prompts, objectives or the absence of any shared preference. | aggregate numbers only | summary result and DEV summaries |

## 4. Evidence that the numbers must match

- `reports/final_results.md` — the table form of the single held-out evaluation (E-030).
- `reports/locked_eval.json` — the summary result (counts, intervals, contrasts, transfer matrix, hashes). It holds no step-level choice; the step-by-step file is not in this package.
- `docs/FINAL_EVAL_PROTOCOL.md` — approved v1.0, hash-frozen; not to be edited.
- Headline numbers: top-1 6 / 30, 7 / 30, 14 / 30 (p = 0.0033, 0.00057, 4.1 × 10⁻¹¹, unadjusted, against the threshold 0.05 / 3); top-3 14, 15, 21; organisers' baseline 0, 4, 9; best development rule 1, 2, 4; development nested-CV estimate 31.7 %, 35.7 %, 55.1 %.

## 5. Material derived from the organisers' image or from decision records

| Material | Contains |
|---|---|
| `reports/video/01_title.png` | AFM image, the 20 candidate patches and positions of one decision, one development-step choice of `gpt0` |
| `reports/video/06_maps.png` | AFM image; positions of the 30 held-out choices of each run |
| `reports/figures/final_preference_maps.png` | AFM image; positions of the 30 held-out choices of each run |
| `reports/figures/final_chosen_vs_predicted.png` | organisers' patches; the chosen candidate of held-out steps 70–81 of each run |
| `reports/figures/final_accuracy_locked.png` | lower row: distribution of the chosen candidates' model ranks (no image content, no step identity) |
| All other slides and figures, the abstract, README, results table, `reports/locked_eval.json` | aggregate statistics of the decision records only |

Not in the package: raw data, `reports/locked_eval_per_step.json`, notebooks, model source code, research logs, earlier review packages. Whether the first four rows may be shown outside the judging process depends on the organisers' data-sharing terms, which have not been established (`docs/SUBMISSION_CHECKLIST.md` §2.3). The `public` submission copy leaves them out.

## 6. Still to be done by a person

- Record the video (screen recording of the nine slides with the narration), check length ≤ 2:00 and legibility at 1080p.
- Upload the `.docx` to Google Docs, check that it stays within two pages, set link sharing.
- Confirm the submission portal, required formats and exact deadline; the official files give none.
- Decide public or access-controlled repository (`public` or `restricted` copy) and check the data-sharing terms.
- Add the repository or folder link to the abstract and the last slide (or as a video caption) once it exists.
- Decide whether a statement on AI tools is required and what it says.
- Rebuild the two submission copies after any further change, then push or upload, and submit.

## 7. Known presentation, layout and submission issues

1. **Three titles are in use.** Abstract: "Same image, different revealed preferences: interpretable reward functions predict held-out choices of an LLM agent selecting AFM image patches"; video: "Beyond Vision: Same Image, Different Preferences — Reverse-engineering AI decision-making in autonomous microscopy"; the README has its own variant.
2. **The figures were sized for a notebook and README**, not for projection: notes are 7.5 pt and titles 11 pt at 200 dpi. The slides redraw the same data at larger sizes; the figures themselves should not be dropped into a video unchanged.
3. **No vector figures** (see section 3). SVG or PDF output is a one-line change per figure, but three of the six can only be redrawn where the raw data and the per-step file are.
4. **Narration pace is uneven:** the pace a shot needs ranges from about 100 to 158 words per minute (table in section 2); slides 1 and 5 are the tightest. The shot list ends at 1:56, leaving 4 s of margin.
5. **Slide 7 is dense** (four comparisons with estimates and intervals) and is on screen for 9 s; the narration does not read the values.
6. **The abstract has no figure.** About 0.6 of a page is free; the checklist suggests `reports/video/04_accuracy.png`.
7. **Fonts differ between media:** DejaVu Sans in slides and figures, Arial in the abstract PDF, the Google Docs default after upload.
8. **No repository link** appears yet in the abstract, the README or the last slide: the location is undecided.
9. **No separate AI-tool statement exists.** The involvement of Claude Code and ChatGPT is documented in the repository copy (`CLAUDE.md`, `docs/REVIEW_LOG.md`), which this package does not include.
10. **Slides 1 and 6 and two figures depend on the data-sharing terms** (section 5); the checklist gives the fallback of dropping slide 6 with its sentence and replacing slide 1 by a plain title card.
11. **The two submission-copy manifests in this package describe copies built from** `d34c682`. The copies will be rebuilt after the presentation review, so file counts and hashes there will change.
12. `README.md` embeds five of the six figures by relative path; `docs/SUBMISSION_CHECKLIST.md` and the README refer to files that are in the repository but not in this package (notebooks, logs, code).
13. `README.md` and `docs/SUBMISSION_CHECKLIST.md` give the test count as 91, which is right for the submission copies; the research repository now has 94 (three tests of this packaging script). To be brought in line when the copies are rebuilt.

## 8. Checks on this package

- Working tree clean at `f368a41`; every member except the two submission-copy manifests is a tracked file and equals its committed content.
- Nine slides, each 1920 × 1080, in the order of the shot list; six final figures at their committed resolution.
- No raw data, no per-step file (also checked by content hash), no virtual environment, `.git` or cache; no secret-like string; no local user path; no JSON array that looks like a column of choices (30, 70 or 100 integers in 0–19).
- E-mail-like strings (listed, not blocking): `release/BeyondVision_Submission_restricted/SUBMISSION_MANIFEST.md`: (e-mail address removed), (e-mail address removed) — the organiser's contact address as printed in the official challenge README, quoted by the export audit.
- The archive is reopened after writing: CRC test, member list and SHA-256 of every member compared with the source file.

## 9. File list

**A. Abstract**

| File | Bytes | SHA-256 |
|---|---|---|
| `docs/ABSTRACT.md` | 5032 | `e6a862e74c41032a855190f090dad9251442b951f4a244d94fa801c08e270b91` |
| `docs/abstract/Beyond_Vision_Abstract.docx` | 13598 | `bb0eca38dc4cd4015ca6cbd21d4fbc88f91e590f42624ee0bc1b82ff0e07f7f5` |
| `docs/abstract/Beyond_Vision_Abstract.pdf` | 157621 | `b86908346523b4e972c4b6fb6f38ac4eed87b7c4a0b0b962a48125afa9fd92fb` |
| `docs/abstract/Beyond_Vision_Abstract.html` | 7248 | `6315cd983451d626f33377789e5c9298d38924466657ebf8a3288b859b084d1d` |
| `scripts/build_abstract.py` | 4462 | `4ae236acaa068706987bc38ae45154643da5aedf636ce8e2b6bb375f5ea62c9b` |

**B. Video**

| File | Bytes | SHA-256 |
|---|---|---|
| `docs/VIDEO_SCRIPT.md` | 3825 | `704505a82604b72541aad9c8d9404bdf4114e58e3e74d4047a73d842c018afc5` |
| `reports/video/01_title.png` | 393299 | `30021f6ccbd3a6cf569bd907227438581a568d249d22f202060706cf1a00b17c` |
| `reports/video/02_model.png` | 126578 | `cc728abd5a656a88d0a2a70dde45b30659f4851d6c3a6a945c496e12c6c50895` |
| `reports/video/03_protocol.png` | 131312 | `55cf326e3e4bb839448c60e0c07656c4f8e6a89a5daa1a6a51033bddecadd06c` |
| `reports/video/04_accuracy.png` | 121929 | `086093527ad4322529b27d197325b430e026d09d684fd863421958e835b59e11` |
| `reports/video/05_rewards.png` | 157146 | `e57cd75c878c6a8327e60e6b125efb3c06574b9bb2c14f886d09aa0f40cb2b07` |
| `reports/video/06_maps.png` | 674170 | `80c7a29c06b1f832e3b30c1eb755ac372bd8246b86bf254a0c0d35a7dca573a4` |
| `reports/video/07_contrasts.png` | 142445 | `ce4ae2b0d44d93ff91f88d513ba27ede7382f39170a40dd208776d50089d4674` |
| `reports/video/08_transfer.png` | 128651 | `9393874ddd9751d63a29273b377be4c025dd8e09b4cc4c99763b55ca352b1360` |
| `reports/video/09_limits.png` | 123309 | `87040b0fdd1c456c7580fd61e4680268aa9cab84a7447c5c0a837a5b933ad68c` |
| `scripts/make_video_assets.py` | 22642 | `e583623bce51858d393618be2056318f431339cbf1dee0ed4a1d31b8bea8f6d0` |

**C. Figures**

| File | Bytes | SHA-256 |
|---|---|---|
| `reports/figures/final_accuracy_locked.png` | 193979 | `46e3f32b140e1d535eaf01159a81cae592be204dfaf51fadbda0026243d8e54c` |
| `reports/figures/final_contrasts_locked.png` | 142024 | `0466e49f0e80f33f21042804922bcae68e76a1acaecae49f5131c5bd50dcb9f8` |
| `reports/figures/final_reward_functions.png` | 175584 | `55641f7982442c95c88d0a6432c74c25f3dd2c5662d0bb0ce5d84bd121bdb913` |
| `reports/figures/final_preference_maps.png` | 746109 | `24357f04c31db956411173a309ed9128962274c46464305f22e661059b4f5923` |
| `reports/figures/final_chosen_vs_predicted.png` | 281882 | `3d542b5814ac2ce663214a0e47be40185cbf446d52f7413dacef430220f06631` |
| `reports/figures/final_transfer_locked.png` | 145403 | `db59b82796f698619e180322cc6d7c2a467a888af9711148be66cc7e6d86491f` |
| `scripts/make_final_report.py` | 35697 | `a6fe0631df23d82d068c97d95856881bcc2e2d26f72b3532edcfe4dc7495f849` |
| `scripts/make_figures.py` | 20591 | `c0ae6d1a3bea835dcc772d37067f315a69e680b7d87326414815884a28750da3` |

**D. Evidence**

| File | Bytes | SHA-256 |
|---|---|---|
| `reports/final_results.md` | 10622 | `ea8b692364053b212160f5cb47d703866ff513a9c9568af1e915431bd70dae3a` |
| `reports/locked_eval.json` | 53781 | `74c0750598fb1eb8a0bde8c7d93166d52b7a21d87728136d3b612bcece7d6c21` |
| `docs/FINAL_EVAL_PROTOCOL.md` | 19940 | `a7c7d3b10b9098a359a047e366bdd0f40f3d072e500b8309b70875d7d8fb3785` |

**E. Project and submission**

| File | Bytes | SHA-256 |
|---|---|---|
| `README.md` | 16094 | `d1676db261b49de05cb5f1a9b82bcdd55d5f47935168f81aa34a15d339d0c7e5` |
| `docs/SUBMISSION_CHECKLIST.md` | 8204 | `5641ff8f7554ab42a7d38072dcd2b21d04a6c413d126295e148c6b83c9ad86f5` |
| `release/BeyondVision_Submission_restricted/SUBMISSION_MANIFEST.md` | 19800 | `1ed4397b8f09f0ee6c99a51f7d1aa02cfdc10573d5d99b28eedc2d4dea1ecd0b` |
| `release/BeyondVision_Submission_public/SUBMISSION_MANIFEST.md` | 19639 | `ed7aa69806966b8efd10ef425e865c0e11ce3b18181f1da5610ce68ba09c1d12` |
