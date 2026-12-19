# Official challenge material — local copies and links

Everything the organisers and the dataset authors published about challenge 2.11, kept here so
that the full context is in the repository even without the data download or network access.
Our own reading of it is in [`../00-problem-statement.md`](../00-problem-statement.md).

**Rule:** the files marked *verbatim* are exact copies. Never edit them; if a source changes,
replace the copy, update its checksum below and note what changed in the docs.

## Files in this folder

| File | What it is | Source | Retrieved | Verbatim? | MD5 |
|---|---|---|---|---|---|
| [`miro_card_2.11.md`](miro_card_2.11.md) | transcription of the Miro card 2.11, with its link and location | Miro board (see below) | 2026-12-15 | transcribed by hand; text checked against `2.11_README.md` | — |
| [`2.11_README.md`](2.11_README.md) | organisers' challenge text (same as the card) | [`KalininGroup/2026_ML_for_Microscopy`](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/main/2.%20Physics%20Discovery/2.11_Single-Bond%20Kinetics%20from%20Particle%20Diffusion/2.11_README.md), last changed in commit `a6975bc7` (2026-12-14) | 2026-12-15 | yes | `b3c16d1e6ed65e4463dd086ab68fe5d2` |
| [`dataset_README.md`](dataset_README.md) | the dataset's task statement: model, tasks, files, submission format | `Phage_tracking_kinetics_hackaton.zip` → `public/README.md` | 2026-12-15 | yes | `92511ae8feb728e932d949dbc07faa5e` |
| [`score.py`](score.py) | the organisers' scorer for bonds and parameters | `Phage_tracking_kinetics_hackaton.zip` → `public/score.py` | 2026-12-15 | yes | `4bd7b4be3a388cbb4fd0a2a695fe27ab` |
| [`zenodo_record.md`](zenodo_record.md) | Zenodo record metadata, file checksums and description | Zenodo REST API | 2026-12-15 | description text verbatim (HTML stripped) | — |

The two copies from the archive are byte-identical to the files under
`data/raw/Phage_tracking_kinetics_hackaton/public/` (same MD5). The dataset is CC BY 4.0:
attribution below. For scoring, run the copy under `data/raw/` (see `../06-submission.md`); this
copy is for reading and must stay identical to it.

Not copied, on purpose: the data tables (`conditions.csv`, `movies.csv`, `kinetics.csv`, the
submission templates and the tracks). They are raw data and stay out of git; their content is
documented in [`../02-dataset.md`](../02-dataset.md).

## Links

### Challenge and data

| What | Link |
|---|---|
| Miro board (shared link) | <https://miro.com/app/board/uXjVH5mMH78=/?share_link_id=878404743989> |
| Organisers' repository, all challenges | <https://github.com/KalininGroup/2026_ML_for_Microscopy> (MIT licence at its root) |
| Organisers' folder for 2.11 | <https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/2.%20Physics%20Discovery/2.11_Single-Bond%20Kinetics%20from%20Particle%20Diffusion> |
| Zenodo record (v0, the only version) | <https://zenodo.org/records/24957323> · DOI <https://doi.org/10.5281/zenodo.24957323> |
| Archive used by 2.11 | <https://zenodo.org/api/records/24957323/files/Phage_tracking_kinetics_hackaton.zip/content> (636,623,776 bytes, MD5 `16cca1c05ed7f1a813003d18117a3ddb`) |
| Challenge contact | Horacio Andrés Vargas Guzman (ICMAB), hguzman@icmab.es |
| Dataset authors | Dario Valter Conca, Marta Bally |

### Event

| What | Link |
|---|---|
| Event site | <https://kaliningroup.github.io/mic_hackathon_3/> |
| Agenda (deliverables, deadline) | <https://kaliningroup.github.io/mic_hackathon_3/agenda/> |
| FAQ (open data and code) | <https://kaliningroup.github.io/mic_hackathon_3/faq/> |
| Organizer Q&A (how projects are judged) | <https://kaliningroup.github.io/mic_hackathon_3/organizer-qa/> |
| Awards | <https://kaliningroup.github.io/mic_hackathon_3/awards/> |
| Resources (Valency MCP, Slack/Miro video) | <https://kaliningroup.github.io/mic_hackathon_3/resources/> |
| Claude API credits request form | <https://kaliningroup.github.io/mic_hackathon_3/api-credits/> (form: <https://tally.so/r/J12BPr>) |
| Slack workspace (invite) | <https://join.slack.com/t/mic-hackathon/shared_invite/zt-4jwkw8moj-_UYRwIcsIZgUjmk6KyM0dQ> |
| Code of conduct | <https://kaliningroup.github.io/mic_hackathon_3/code-of-conduct/> |

### Team

| What | Link |
|---|---|
| Team repository | <https://github.com/willymenacho/Single_bond_kinetics> — dataset README (CRLF copy), a 4-slide deck, the team agenda, a generic ML project checklist PDF |

## What each source adds

- **Miro card = organisers' README = Zenodo "Project 1":** the scientific goal (bond counts from
  motion, binding and bond-loss events, dissociation vs cleavage, single-molecule kinetics).
- **Dataset README:** the concrete tasks (bonds per position, four parameters per movie), the
  generative model (rates, LPS depletion, landing, D(k), noise, wobble, label fraction), the
  file layout and the submission format.
- **`score.py`:** the metrics (rounded exact share and MAE for bonds; mean absolute log10 error
  with floors for the parameters) and an extra optional target `n_binders` that no other source
  mentions.
- **Event pages:** deliverables and deadline (agenda), openness requirement (FAQ), judging focus
  and prizes (Q&A, awards). The submission procedure is still "will be updated soon"
  (checked 2026-12-15).

## Attribution

Conca, D. V., & Bally, M. (2026). *Questions Hackaton December 2026* [Data set]. Zenodo.
<https://doi.org/10.5281/zenodo.24957323>. Licence CC BY 4.0. `dataset_README.md` and `score.py`
are reproduced unchanged from that record.
