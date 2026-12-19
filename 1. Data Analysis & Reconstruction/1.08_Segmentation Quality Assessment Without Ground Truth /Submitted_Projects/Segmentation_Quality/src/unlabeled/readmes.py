"""The short README.txt written into each results folder after a run."""
from datetime import datetime

from . import device

FOLDERS = {"CryoET": "vesicles", "WL": "placenta"}

INDEX = """RESULTS
=======
All output of the program. Every folder has a README.txt that says what its
files mean and what happened in the run that made them.

THE HAND-IN FILES
  vesicles/ranking_CryoET_all.csv     ranking of the 376 vesicle candidates (47 volumes)
  placenta/ranking_WL_all.csv         ranking of the 200 placenta candidates (20 volumes)
  lamellae/ranking_lamellae_all.csv   ranking of the 676 lamella labels (169 images)
      One column `file`, best candidate first within each volume or image.
      Rankings are only meaningful within one volume or image.
  review_priority.csv                 what an expert should check, in order, over all
                                      three datasets (after "python main.py maps")
  lamellae/review_list_lamellae.csv   lamella labels flagged by the quality alarm
  maps/                               spatial maps of likely errors (after "maps")
  validation/report.txt               all validation numbers (after "validate")

FOLDERS
  vesicles/     cryo-ET tomograms with synaptic vesicles (CryoET001 ...)
  placenta/     synchrotron CT volumes of placenta (WL001 ...)
  lamellae/     2D cryo-FIB SEM images of lamellae
  evaluation/   true quality of the volumes with ground truth ("evaluate")
  validation/   held-out tests ("validate")
  maps/         spatial error maps and their test ("maps")

A folder is only rewritten when its dataset is run again, so its README shows
the date of its own run.
"""

RANKING_3D = """{title}
{line}
Remake:  python main.py rank --only {only}
Run:     {when}   (device: {device})
Data:    {n_volumes} volumes, {n_candidates} candidates

WHAT THE FILES MEAN

ranking_{prefix}_all.csv
    THE SUBMISSION FILE. One column, "file". Candidates are grouped by volume,
    and within each volume the best candidate comes first. Rankings are only
    meaningful inside one volume: never compare a file of {example} with a file
    of another volume.

ranking_{prefix}/<volume>.csv
    The same ranking, one file per volume.

scores_{prefix}.csv
    Everything behind the ranking, one row per candidate:
      volume_id   the volume (the ROI) the candidate belongs to
      file        the candidate's mask file
      score       {score_meaning}
                  Higher is better. Only compare scores inside one volume.
      rank        1 = best in its volume
      pca_score   a score that needs no ground truth: the main
                  pattern in the shape measurements. Only a cross-check.
      broken      True if the file could not be read; it is ranked last
      the other columns are the shape measurements the score is made from,
      as shares of the candidate's own size (see README.md of the repo,
      HOW IT WORKS){photo_columns}{alarm_columns}

CROSS-CHECK (PCA)
    {pca_text}

QUALITY ALARM
    {alarm_text}

{warnings}
"""

ALARM_COLUMNS = """
      estimated_dice  the candidate's Dice estimated on its own, without the
                  other candidates
      ask_expert  True if estimated_dice is below the alarm limit

review_list_{prefix}.csv
    The candidates flagged by the alarm, lowest estimate first: the list for
    an expert, one yes/no decision each."""

ALARM_TEXT = {
    "passed": "Passed its test in 'validate', so estimated_dice and ask_expert are\n"
              "    included, and flagged candidates are in review_list_{prefix}.csv.",
    "failed": "Failed its test in 'validate' (see results/validation/report.txt), so\n"
              "    it is left out. The score is RELATIVE ONLY: it orders the candidates\n"
              "    of a ROI, but cannot say whether a candidate is good on its own.",
    "not validated": "Not included, because 'python main.py validate' has not been run\n"
                     "    yet. Run it, then 'rank' again. Until then the score is relative only.",
}

SCORE_MEANING = {
    "CryoET": "the estimated Dice with the (unknown) ground truth, 0 to 1.\n"
              "                  An estimate, not a measurement: use it for ordering.",
    "WL": "an estimate of how high the candidate ranks among the\n"
          "                  candidates of its volume, 0 (worst) to 1 (best).",
}

PHOTO_COLUMNS = """
      photo_contrast  how much darker the image is under the mask than just
                  around it, in standard deviations. Vesicle membranes are
                  dark, so a well placed mask has about 1; about 0 means it
                  sits in the wrong place.
      misplaced   True if photo_contrast is below {min_contrast} x the median of its
                  volume. Such a candidate is ranked normally but should be
                  looked at by a person."""

LAMELLAE = """LAMELLAE
========
Remake:  python main.py rank --only {only}
Run:     {when}
Data:    {n_images} images, labels per image: {slots}
Mode:    {mode}

THE QUESTION
Each image has several labels: some from models, one proofread by a person.
The program finds the proofread one, and estimates the quality of every label
on its own (the "quality alarm").

WHAT THE FILES MEAN

ranking_lamellae_all.csv
    THE SUBMISSION FILE. One column, "file" (the label path as written in
    data.csv). Within each image the labels are ordered by their probability
    of being the proofread label, best first. Ask the organizers whether they
    want this path form.

ranking_lamellae/<image>.csv
    The same ranking, one file per image.

proofread_answers.csv
    One row per image:
      answer       the label the program thinks was proofread
      confidence   how sure, 0 to 1 (its probability of being proofread)
      odd_patch    True if the chosen label has a region that no other label
                   has: worth a look before trusting the answer
      p_<label>    the probability of each label being the proofread one{train_columns}

quality_alarm.csv
    One row per label:
      estimated_dice  the estimated Dice with the proofread label, judged from
                      this label alone
      ask_expert      True if the estimate is so low that a person should check
                      the label{alarm_truth}

review_list_lamellae.csv
    THE EXPERT'S TO-DO LIST. Only the labels with ask_expert = True, worst
    estimated Dice first: check them from the top down.
{report}
{warnings}
"""

TRAIN_COLUMNS = """
      proofread    the true answer, from key.csv
      correct      whether the program was right
      lamella      which images show the same lamella (answers were always
                   made by a model that never saw that lamella)"""

EVALUATION = """EVALUATION
==========
Made by: python main.py evaluate
Run:     {when}

report_3d.txt
    How well the 3D ranking works on the volumes that have ground truth.
    Each volume is ranked by a model that was trained without it.
      Spearman   1 = the predicted order is the true order, 0 = random order
      Dice lost  how much worse the top-ranked candidate is than the truly
                 best one (0 = the best was ranked first)
    Few volumes have ground truth (vesicles 5, placenta 2), so these numbers
    are rough.
"""


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def write_index(out):
    (out / "README.txt").write_text(INDEX, encoding="utf-8")


def warning_text(problems):
    if not problems:
        return "WARNINGS\n    none"
    return "WARNINGS (please look at these candidates)\n" + "\n".join(f"    {p}" for p in problems)


def write_3d(folder, prefix, table, problems, alarm_status="not validated", disagree=()):
    from .config import DATASETS, MIN_CONTRAST
    text = RANKING_3D.format(
        title=DATASETS[prefix]["name"].upper(), line="=" * len(DATASETS[prefix]["name"]),
        only=FOLDERS[prefix], when=now(), device=device.name(), prefix=prefix,
        n_volumes=table["volume_id"].nunique(), n_candidates=len(table),
        example=table["volume_id"].iloc[0], score_meaning=SCORE_MEANING[prefix],
        photo_columns=(PHOTO_COLUMNS.format(min_contrast=MIN_CONTRAST)
                       if "photo_contrast" in table else ""),
        alarm_columns=ALARM_COLUMNS.format(prefix=prefix) if "ask_expert" in table else "",
        alarm_text=ALARM_TEXT[alarm_status].format(prefix=prefix),
        pca_text=("It agrees with our order in every ROI." if not disagree else
                  "It disagrees with our order in: " + ", ".join(disagree) + ".\n"
                  "    Look at these ROIs by eye (python main.py look)."),
        warnings=warning_text(problems))
    (folder / "README.txt").write_text(text, encoding="utf-8")


def write_lamellae(folder, data, trained, problems):
    report = ("\nproofread_report.txt\n    How often the answer was right, tested on lamellae the model never saw,\n"
              "    and how well the quality alarm finds poor labels.\n") if trained else ""
    text = LAMELLAE.format(
        only="lamellae", when=now(), n_images=len(data.table), slots=", ".join(data.slots),
        mode=("key.csv found: trained and tested; the model was saved to models/"
              if trained else "no key.csv: answers from the saved model in models/"),
        train_columns=TRAIN_COLUMNS if trained else "",
        alarm_truth=("\n      true_dice, origin  the real Dice and where the label came from (key.csv)"
                     if trained else ""),
        report=report, warnings=warning_text(problems))
    (folder / "README.txt").write_text(text, encoding="utf-8")


def write_evaluation(folder):
    (folder / "README.txt").write_text(EVALUATION.format(when=now()), encoding="utf-8")


VALIDATION = """VALIDATION
==========
Made by: python main.py validate   (run 'python main.py evaluate' first)
Run:     {when}

Every number here comes from ROIs or images that the tested model never saw in
training. Few ROIs have ground truth (vesicles 5, placenta 2),
so all numbers are rough, and the judges' hidden 90% will likely score lower.

report.txt
    Everything below in words, per dataset:
      Spearman    how well our order matches the true order within one ROI
                  (1 = same order, 0 = random). Mean and range over the ROIs.
      nested      the same, with the tree settings chosen inside the loop on the
                  other ROIs only: the honest estimate. The ranking itself keeps
                  today's settings (frozen).
      Dice lost   true best Dice minus the true Dice of our first choice.
      baselines   random order, and ranking by labelled volume alone.
      PCA         a score that needs no ground truth; where it
                  disagrees with ours, look at that ROI by eye.
      deleted vesicles, damage left out, image measure: the robustness
                  tests.
      quality alarm: estimates each candidate's Dice on its own and flags poor
                  ones (true Dice below 0.8) for an expert. If it fails its test,
                  the 3D score counts as relative only.
      lamellae    proofread label found, shuffled answers (should fall to about
                  25%), each segmentation model left out, and the alarm.

per_roi_<dataset>.csv     the ranking numbers of every held-out ROI
alarm_<dataset>.csv       every held-out candidate: true and estimated Dice,
                          and whether the alarm flagged it
alarm_verdicts.csv        whether each 3D alarm passed (used by 'rank')
risk_coverage.png         accept candidates from most to least trusted: the
                          lower the curve, the better the alarm orders them
"""


def write_validation(folder):
    (folder / "README.txt").write_text(VALIDATION.format(when=now()), encoding="utf-8")
