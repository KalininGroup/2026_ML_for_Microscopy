# Submission checklist — team Beyond Vision, challenge 1.3

State on 17 December 2026, after the final presentation revision (D-046): every deliverable is prepared locally. **Nothing has been pushed, published or submitted**, and nothing will be without the lead's go-ahead (D-043). Deadlines: official 2026-12-18 05:59 CET, internal 2026-12-17 22:00 CET.

## 1. The deliverables and how to use them

| Deliverable | File | What to do with it |
|---|---|---|
| **Abstract** (1–2 pages) | `docs/abstract/Beyond_Vision_Abstract.docx` | Upload to Google Drive, open with Google Docs, check that it is still within two pages and that Figure 1 and the formulas display well, set sharing to "anyone with the link can view". 863 words with one figure; two pages A4 at 10.5 pt, the second a little over half full. PDF backup: `docs/abstract/Beyond_Vision_Abstract.pdf`. Source: `docs/ABSTRACT.md`; rebuild with `python scripts/build_abstract.py` |
| **Video** (≈ 2 minutes) | `docs/VIDEO_SCRIPT.md` and `reports/video/01_title.png` … `09_limits.png` | Nine 1920 × 1080 slides in order; narration of 229 words over 1 min 53 s, as a shot table and as one continuous text, with recording notes. Slides 1, 5 and 6 show the organisers' image; their alternates `01_title_public.png`, `05_rewards_public.png`, `06_maps_public.png` do not (replacement sentence in the script). Record full-screen with any screen recorder, export MP4. Not recorded yet |
| **Repository** | `release/BeyondVision_Submission_restricted/` or `release/BeyondVision_Submission_public/` (each also as `.zip`) | A separate copy with a fresh one-commit Git history, or a ZIP for a shared drive. See sections 2 and 3. **Never the research repository itself** |
| Final results | `reports/final_results.md`; `notebooks/final_report_aggregate.ipynb` | Linked from the README; nothing to do |
| README | `README.md` | Front page of the repository copy |

## 2. Decisions that are the lead's

1. **Where and how to submit.** The official files in this project (`1.3_README.md`, `Introduction.md`) give no submission procedure. The challenge repository linked from `1.3_README.md` was read once on 16 December by an automated fetch (not checked by hand): public, with an MIT licence file, and with no submission instructions, no deadline and no statement on sharing the challenge data. Portal, required formats and the exact deadline need to be confirmed from the organisers' channel.
2. **Public or access-controlled repository** — this selects the profile:

   | | `restricted` | `public` |
   |---|---|---|
   | Intended for | giving the judges the fuller evidence: a private repository or a shared folder | showing code, aggregate results and the write-up to anyone: a public repository or portfolio |
   | Access it needs | restricted to the judges and organisers (collaborators on a private repository, or named people on a shared folder); not "anyone with the link" unless the data-sharing terms allow the imagery | none: it holds nothing but code, aggregate results, schematic illustrations and text |
   | Raw data, per-step file of held-out choices | not included | not included |
   | Organisers' three files (`1.3_README.md`, `Introduction.md`, `llm_decision_making.ipynb`) | included | left out |
   | Figures and slides showing the AFM image or patches (`utility_maps_dev.png`, `feature_probe.png`, `01_title.png`, `05_rewards.png`) | included | left out |
   | Figures showing held-out choices (`final_preference_maps.png`, `final_chosen_vs_predicted.png`, `06_maps.png` and its panel file) and the full notebook that embeds them | included | left out; the README shows a note in their place |
   | Slide alternates without imagery (`*_public.png`) | included | included |
   | Tables, aggregate figures, aggregate notebook, code, tests, logs, freeze records | included | included |

3. **Data-sharing terms.** Whether figures of the organisers' image, and figures that show which candidates were chosen, may be public was not established by this project. The same question applies to the **video**: slides 1, 5 and 6 show the AFM image or windows of it, and slide 6 shows where the held-out picks lie. If the terms do not allow it, record with the three alternates (`*_public.png`; `docs/VIDEO_SCRIPT.md` gives the replacement sentence for shot 6 and the option of dropping it), or keep the video within the judging process.
4. **`reports/locked_eval_per_step.json`** stays unpublished (D-043). Without it and the raw data a reader can view everything and rebuild the tables and three figures, but cannot redraw the accuracy figure's lower row, the maps or the chosen-against-predicted figure. Its SHA-256 is in `reports/locked_eval.json`, so it can be authenticated later if it is ever shared.
5. **Git identity.** The fresh repository inside each copy has one commit carrying the local Git name and e-mail address. For a public push, check that this is the identity wanted; `git commit --amend --reset-author` after `git config user.email …` changes it.
6. **Statement on AI tools.** Not treated as a required deliverable: no requirement from the organisers has been confirmed, and no statement was added to the abstract, the video or the slides (lead's decision, D-046). The research records that document the tools (`CLAUDE.md`, `docs/REVIEW_LOG.md`, `docs/EXPERIMENT_LOG.md`) stay in the repository copy as they are. If the organisers ask for a disclosure, give it as it was: Claude Code did the implementation under the lead's direction, ChatGPT acted as reviewer; no claim of unaided work.

## 3. Publishing a copy, once decided (not executed)

```
# after any further commit in the research repository, rebuild the copy first
.venv/bin/python scripts/make_submission_export.py --profile restricted --git    # or: --profile public --git

cd release/BeyondVision_Submission_restricted                                     # or ..._public
git log --stat | head -40                                                         # one commit; look at what is in it
git remote add origin <URL of the NEW, empty repository>
git push -u origin main
```

Read `SUBMISSION_MANIFEST.md` inside the copy before pushing: it lists every file with its hash, what was left out and why, the files that differ from the research commit, and the checks that were run on the copy. For a shared drive, upload the `.zip` next to the copy instead.

The research repository (this folder) has no remote and must not get one: its history contains the per-step file. It is not rewritten or deleted; it is the audit record.

## 4. What was verified for this state

- **Frozen material unchanged:** strict verification of both freeze records passes; `reports/locked_eval.json`, the attempt marker, the per-step file, the access log (20 lines, 10 on held-out steps in the single run) and the `gpt2` transfer result are byte-identical to the state reviewed in round 4.
- **Tests, by version:** research repository (with the organisers' data): 94 passed. `restricted` copy: 76 passed, 18 skipped. `public` copy: 74 passed, 20 skipped. The skipped tests read the organisers' data (18) or check presentation files that the public copy leaves out (2). The figures for the copies are the ones recorded in each `SUBMISSION_MANIFEST.md`.
- **Aggregate route in a clean directory** (tracked files only, no `data/`, no per-step file): integrity checks pass with the raw-data comparison reported as not done; `reports/final_results.md` and the three aggregate figures are rebuilt byte-identical; the aggregate notebook builds and executes; tests 73 passed, 18 skipped (the 18 read the raw data).
- **Fresh environment:** a new virtual environment built from `requirements.txt` and `pip install -e .` in that clean directory (Python 3.13.7, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, matplotlib 3.11.2, scikit-learn 1.10.0, igor2 0.5.17) gives the same 73 passed, 18 skipped; with `requirements-notebook.txt` added, `jupyter nbconvert --execute` runs `notebooks/final_report_aggregate.ipynb` from top to bottom without an error output (11 code cells, 4 figures).
- **Each export** is rebuilt, tested and audited by the export script itself (no forbidden file, no per-step content, no secret-like string, no local path, no array that looks like a column of choices); the outcome is in the copy's `SUBMISSION_MANIFEST.md`.
- **Presentation material:** both pages of the abstract PDF and all twelve slide files were rendered and looked at after the last change; no slide was redrawn from the step-by-step file of held-out choices (slide 6 is recomposed from its earlier panels).
- **Not verified here:** how the `.docx` paginates in Google Docs; playback of the video (not recorded); access to any link by a judge.

## 5. Last checks on the day

- [ ] Abstract opens from a private browser window; still ≤ 2 pages; repository link added to it.
- [ ] Decided whether the video uses slides 1, 5 and 6 or their `*_public.png` alternates.
- [ ] Video ≤ 2:00, audible, slides legible at 1080p; link opens from a private window.
- [ ] Repository or folder link opens for someone who is not the owner (for a private repository: judges added).
- [ ] The pushed repository shows one commit and no `reports/locked_eval_per_step.json`, no `data/`.
- [ ] Submitted through the organisers' form before 2026-12-18 05:59 CET; confirmation saved.

## 6. What the text may and may not say (for the abstract page, the form and the video)

- Say: predicted above chance on 30 held-out decisions per run (20 %, 23 %, 47 % against 5 %); all four pre-specified directional comparisons met their held-out criterion; different revealed preference patterns; "behaves as if".
- Add when the `gpt2` accuracy is quoted: the organisers' brightness baseline scores 9 of 30 there, and the difference was not tested.
- Do not say: the agent's true or hidden objective, reasoning or prompt; "no common preference"; domain-wall or stripe detection; a noise ceiling; generalisation to new images; that the models are calibrated.
