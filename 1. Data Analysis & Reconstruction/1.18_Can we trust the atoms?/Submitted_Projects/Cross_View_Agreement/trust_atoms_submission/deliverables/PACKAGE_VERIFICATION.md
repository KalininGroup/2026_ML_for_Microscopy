# Package verification log (17 Dec 2026)

This log covers the submission package built from the accepted freeze v4 (`FREEZE_MANIFEST.json`, SHA-256
`bc48798089c99f53e80d76dc8cfe73ebaa6a6d489e058f02bfc7997b2cf7e651`).

* Interpreter: `C:\Users\Hossein\.venvs\py31314\Scripts\python.exe`, Python 3.13.14, always run with `-I -B`.
* Packages: numpy 2.3.4, scipy 1.16.2, pandas 2.3.3, matplotlib 3.10.7, nbformat 5.10.4, nbclient 0.10.2,
  ipykernel 7.0.1, jupyter_client 8.6.3.

## 1. Fresh-extraction run of the documented steps

The verified zips were `trust_atoms_submission.zip` (SHA-256 `9f4f6f96…99764f8`) and
`trust_atoms_replication_supplement.zip` (`c0338b08…a74b7`). Both were extracted with PowerShell
`Expand-Archive` into an empty directory outside the package. The steps of `SUBMISSION_README.md` were then run in order.
After this run, the only changes were adding this log and regenerating `PACKAGE_MANIFEST.json` and the zips. The
final zips were then re-checked with `verify_package.py`; see section 5.

| Step | Command | Result | Time |
|---|---|---|---|
| Integrity, core | `verify_package.py` | PASS: 613 package files; 116 freeze-v4 files byte-identical; 0 unlisted files | 3 s |
| Unit tests | `tests\run_tests.py` | 14/14 passed | 2 s |
| Path A | `scripts\build_notebook.py --nb-out reproduction\notebook_rerun.ipynb` | Notebook executed, 36 cells, 0 errors (details below) | 26 s |
| Path B, core | `scripts\reproduce_all.py --out reproduction\my_run` | verdict PASS, `all_comparisons_identical: true`, 17 comparison groups | 40 s |
| Supplement | `Expand-Archive … -DestinationPath .`, then `verify_package.py --supplement` | PASS: 5659 supplement files match | 77 s + 8 s |
| Path B with replication | `scripts\reproduce_all.py --out reproduction\my_full_run --include-replication` | verdict PASS, `all_comparisons_identical: true`, 22 comparison groups, including replication CSVs | 4 min 42 s |

Path A details:

* the validation rule re-selects `gaussian_only`, matching the frozen configuration;
* regenerated Figures 1–3 are byte-identical to `outputs/figures/`;
* the synthetic-test failure ranks 1 (official confidence), 243 (Agreement) and 201 (Combined);
* 18 of 18 replication images with a zero noise estimate are failures.

Path B recomputes from the NPZ data: detector views, matching, fusion candidates, the official evaluation, the
selection rule, selective curves, Spearman correlations with bootstrap intervals, and strata. Comparison uses zero
numerical tolerance, and every prediction and per-image CSV is compared byte for byte.

## 2. Frozen project untouched

In the frozen project directory, `scripts/make_freeze_manifest.py --verify` returns PASS: 118 files, no problems.

* `FREEZE_MANIFEST.json` still hashes to the v4 value.
* The starter working tree is clean (`git status --porcelain` is empty).

Packaging only copied files out of the frozen project. No frozen code, configuration, result or figure was edited,
and none was regenerated in place.

## 3. Numbers in the deliverables

`_tools/check_numbers.py` lives outside the package. It re-derives 71 quantitative claims from
`outputs/summary_tables.md`, `outputs/supplementary_tables.md` and `outputs/post_hoc_diagnostics.json`, and finds each
one in the text of the PDF, the PPTX (slides and notes) or `NARRATION.md`. Result: **71/71 match** after the
presentation polish in section 6.

The same script confirms that three retired phrases are absent from all deliverables: "noise-free",
"I trust the result" and "pre-registration". It also confirms that "pre-registered" appears only in the explanatory
note of the PDF and of `NARRATION.md`.

Eight further phrases, such as the AUROC values and the saturation counts, are quoted verbatim from the frozen
`SCIENTIFIC_SUMMARY.md`. All eight are present there.

One rounding error was caught and fixed in the PDF draft: the union F1 CI lower bound is 0.80949, which gives
[0.809, 0.904], not 0.810.

## 4. Deliverable checks

* **`Scientific_Summary.pdf`:** 2 A4 pages; Calibri and Cambria embedded as subsets; 0.7 MB. Rendered and inspected
  page by page.
* **`Presentation_2min.pptx`:** 7 slides (8 after section 7), 16:9, editable text, tables and pictures, with alt text on every picture and
  speaker notes on every slide. It passes the OOXML structural validator. It was rendered through PowerPoint and
  inspected slide by slide. Figure crops were taken from the frozen PNGs into a working folder outside the package; the
  original figures are unchanged.
* **`NARRATION.md`:** 250 words, generated from the same source as the speaker notes. Timing is about 1:44 at
  150 words per minute and about 1:51 at 140 words per minute.

## 5. Final zips

The final zips are the ones containing this log. Their checksums are given in the hand-over report; they are not
written here, because adding them would change the zip. `verify_package.py` (core) and `verify_package.py --supplement`
were re-run on a fresh extraction of the final zips.

## 6. Presentation-only polish (second pass, 17 Dec 2026)

This pass changed only wording in the deliverables and in `SUBMISSION_README.md`. No frozen code, configuration,
data, result or figure changed. No computation was re-run, and the full computational audit was not repeated: the
computational verification in section 1 still applies to every packaged scientific file.

| Change | Where |
|---|---|
| The data-conversion description now separates the two routes: experimental images and scenes 0–29 via the starter's allowlisted `RestrictedUnpickler` in the guarded `convert_isolated.py`; replication scenes 30–499 via the data-only `safe_pickle_parse.py` | PDF § 7, `SUBMISSION_README.md` |
| "noise-free" replaced by "lowest nominal noise level (noise-00)" | PDF § 6 |
| Combined's localization advantage qualified to the 25% most-trusted images and mean matched error (replication 0.225 vs 0.247 px; test 0.231 vs 0.244 px), and stated to be similar at 50% coverage and in rank correlation | PDF §§ 4–5, slide 4 notes |
| Agreement described as a warning signal, not proof of correctness | Slide 2 (card and narration) |
| "pre-registered" replaced by "pre-specified and frozen", with a note that the frozen documents use the older term and no external preregistration exists | PDF, slides 4–5 (the slide 4 legend is now native, so the frozen figure legend is no longer shown), narration, `SUBMISSION_README.md` |
| Synthetic results stated as primary; experimental results labelled exploratory | PDF key findings, §§ 1–6 and tables; slides 3 and 6; narration; `SUBMISSION_README.md` § *Reading the results* |
| Narration shortened from 290 to 250 words | `NARRATION.md`, speaker notes |

After this pass:

* the PDF is still 2 pages (body text 8.9 pt);
* both PDF pages and slides 2, 3, 4 and 6 were re-rendered and inspected;
* the deck passes the structural validator;
* `PACKAGE_MANIFEST.json` and the core zip were regenerated and verified from a fresh extraction;
* the supplement and its zip are unchanged.

## 7. Final pass: Wei supplement and video (17–18 Dec 2026)

This pass added the post-freeze Wei findings to the deliverables and produced the video. No frozen code,
configuration, data, result or figure changed, and no new experiment was run.

| Change | Where |
|---|---|
| New slide 7, "Independent check: the Wei benchmark" (scatter of image F1 vs Agreement and vs the official confidence, three stat cards); limits slide (now 8) and takeaway updated | `Presentation_2min.pptx`, speaker notes, `NARRATION.md` |
| Wei key finding (5), a § 4 paragraph, one interpretation sentence and a § 7 pointer to the supplement; to stay within 2 pages, Figure 2 is shown at 66% width and two limitation bullets were merged (no content removed) | `Scientific_Summary.pdf` |
| Narration rewritten to 265 words for a 1:58 video; the synthetic voice (Piper, `en_US-ryan-high`) speaks at its default rate, about 157 words per minute of speech | `NARRATION.md`, speaker notes |
| Supplementary addendum added | `deliverables/Supplementary_Wei_Addendum.pdf` (identical to `trust_atoms_wei_supplement/deliverables/WEI_ADDENDUM.pdf`) |
| Video subtitles added | `deliverables/Presentation_2min.srt` |
| Supplements section, Wei note in *Reading the results*, AI-narration disclosure | `SUBMISSION_README.md` |

Checks in this pass:

* **Numbers:** `check_numbers.py` now covers **83 claims**: the 71 above plus 12 Wei claims, typed in the checker and
  re-derived from the Wei supplement's `wei_results.json` and `per_image_final.csv`, each required in a named
  deliverable. Result: 83/83 match. All Wei numbers in the PDF and slides are also generated from those files, never typed.
* **PDF:** 2 A4 pages; both pages rendered and inspected.
* **Slides:** all 8 rendered through PowerPoint; slides 6–8 inspected after the change.
* **Video** (`_tools/verify_video.py`, `_tools/build_video.py`, outside the package): 1920×1080, 30 fps, H.264/AAC,
  118.47 s. The narration is synthesized locally with Piper (open-source neural TTS, voice `en_US-ryan-high`), one
  whole sentence at a time for natural intonation; sentences are split into the 34 subtitle cues at the quietest
  point near each clause boundary. The narration's audio offset is 0 ms for all 34 cues (decoded audio
  cross-correlated with the narration track). The MP4 frame runs equal the planned cue durations. In an independent
  Chromium decode, each cue's own frame was on screen 1.5–2 frames after it started and 1.5–2 frames before it ended
  (68/68 full-frame and 68/68 subtitle-band checks); small text and the AI-narration note stayed legible at native
  resolution. Every SRT entry lies inside its cue and covers its speech. An earlier version used the Windows
  voice Microsoft Zira; it was replaced by Piper for a more natural rhythm and intonation, with the script unchanged.
  An earlier PowerPoint video export started the narration about 0.96 s late; it was discarded, and the video is
  rendered with the Windows `MediaComposition` API instead.
* **Wei reproduction instructions:** both zips were extracted side by side into an empty folder, and the commands of
  `WEI_SUPPLEMENT_README.md` were run verbatim against `trust_atoms_submission/`. The comparison script reports
  IDENTICAL: 16 CSVs byte-identical, `wei_results.json` equal apart from runtime fields.

## Challenge requirements: starter README, "What to submit"

| # | Requirement | Status |
|---|---|---|
| 1 | Runnable method, environment instructions, declared external data and models | Met: code, `requirements.txt`, `SUBMISSION_README.md`, README § *Declared data, training and tuning*; no training, no learned models |
| 2 | Prediction CSVs in the contract format | Met: `predictions.csv` with `image_id,x,y,confidence,image_confidence` for every method and ranking, for validation, synthetic test and experimental (replication: in the supplement) |
| 3 | Full-coverage results plus reliability vs coverage, every image including failures | Met: `official_eval/{summary.json,per_image.csv,selective.csv}`, `final_results.json`, Fig. 2, Fig. S1 |
| 4 | Figure with original/enhanced images, references, predictions, unreliable regions; at least one failure discussed | Met: Fig. 3 (panel c is the synthetic failure); discussed in the PDF § 4 and slide 5 |
| 5 | Short interpretation: what the data show and do not establish | Met: PDF §§ 5–6, `SCIENTIFIC_SUMMARY.md` |

The starter README sets no format for the video or the summary. The 2-minute video and 1–2 page summary formats follow
the author's brief, and should be checked against the hackathon platform's own submission form.
