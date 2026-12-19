# Official requirements vs. recommended items vs. team extras (verified 2026-12-17)

Sources:
- **S1** https://kaliningroup.github.io/mic_hackathon_3/submissions/
- **S2** https://kaliningroup.github.io/mic_hackathon_3/ (landing page)
- **S3** https://kaliningroup.github.io/mic_hackathon_3/agenda/
- **JL** JARVIS leaderboard: https://atomgptlab.github.io/jarvis_leaderboard/AI/AtomGen/ and `jarvis_leaderboard/rebuild.py` (commit 7d38bb9d…)
- **TS** The organisers' task statement for 2.8, from the hackathon transcript docx, section 2.8. The docx itself is **not** in our local files; we only have the team's paraphrase (Official_Audit_2_8/README.md:34).

## A. Officially required (stated by the organisers)
| # | Requirement | Source | Our deliverable | Status |
|---|---|---|---|---|
| A1 | Deadline December 17, 2026, 11:59 PM EST (= 10:59 PM machine time −06:00) | S1, S2, S3 | — | team lead to submit |
| A2 | One form per team per challenge; all solutions in a single submission | S1 | — | team lead (the form/portal was "updated soon" on S3, so check it) |
| A3 | Short video, about 2 minutes, explaining the approach and results | S1, S3 | `Team_CrystalForge_Video.mov` (Release `physstem-recon-final-v1`; see `00_FINAL_DELIVERABLES/README.md`) | **done** |
| A4 | 1–2 page project summary ("Google docs preferred", S3) | S1, S3 | `00_FINAL_DELIVERABLES/CrystalForge_Submission_Report.pdf` (+ DOCX) | **done** |
| A5 | Publicly accessible link to the final code (specific GitHub commit, ZIP file or notebook), including a README | S1 | This branch `final-submission` (commit id in the top-level README) plus Release `physstem-recon-final-v1` | ready once pushed; the repository is public |
| A6 | Submissions that are not publicly accessible may be deemed ineligible | S1 | Public repository | OK |
| A7 | Task: 3,155 train / 352 test; full structure; a MAE < 0.3 Å and RMSD < 0.1 Å targets; csv.zip; scripts; container or Conda environment | TS (paraphrase only) | `predictions/submission_independent_run.csv.zip`, `run_inference/`, `environment/` | delivered. The unit and aggregation of the 0.1 target are **not confirmed** |

## B. Recommended or indirectly specified (not mandatory wording)
| # | Item | Source | Our deliverable |
|---|---|---|---|
| B1 | Pin a specific commit, tag or Release | S1 wording | Release `physstem-recon-final-v1` + branch commit |
| B2 | Leaderboard metric: `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3).get_rms_dist(pred,target)[0]`. It is **dimensionless** (normalised by (V/N)^{1/3}), averaged over **matched pairs only**, and unmatched pairs are skipped without penalty. Lattice a is a separate MAE benchmark (`c2db_stem_a`) | JL | `audit/score_once.py` implements it alongside our Cartesian Å metric |
| B3 | Submission CSV inside a zip with columns `id,[target,]prediction`, prediction = POSCAR with escaped newlines | inferred from other JARVIS AtomGen contributions and the team validator, **not** a 2.8-specific official spec | `submission_independent_run.csv.zip` (`id,prediction`). Exact file stem and whether a separate a-file or metadata.json is required: **unconfirmed** |

## C. Team extras (not required)
- Frozen package with SHA256 manifests, a byte-identical Release archive and a FROZEN_AT timestamp.
- Independent re-implementation of the inference, reproduced bit-identically.
- Local Cartesian-Å scorer and the "strict hit" criterion (c error < 5 %, max site displacement ≤ 0.25 Å, rms < 0.1 Å). These are **our** proxies, not official metrics.
- Pre-registered single local test evaluation and post-test failure analysis (both **not authorised** by the organisers; see 07_SCIENTIFIC_INTEGRITY).
- Research knowledge base, figures, report/slides/video kits.

## D. Unresolved (team lead to confirm with the organisers)
1. The exact 2.8 submission file name or zip stem (public baseline files use `AI-AtomGen-stem-c2db-test-rmse.csv.zip`), and whether separate a/b/c files or metadata.json are needed.
2. Whether the reduced formula in `question` may be used as input. The public MicroscopyGPT baseline also uses formula + image (its run.sh).
3. Whether local use of the test answers is allowed. We asked; there is no reply yet.
4. Whether the "RMSD < 0.1" target is the normalised StructureMatcher value or Å; the unmatched penalty; the aggregation over 352.
5. Video format, licence expectations, judging criteria (Awards page not checked).
