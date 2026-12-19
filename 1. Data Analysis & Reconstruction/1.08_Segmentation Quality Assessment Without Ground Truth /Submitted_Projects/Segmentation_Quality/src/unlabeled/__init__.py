"""
Unlabeled: segmentation quality assessment without ground truth
=============================================================

One program for the three datasets of challenge 1.8:
  * cryoET synaptic vesicles   (3D, files CryoET*)
  * placenta synchrotron CT    (3D, files WL*)
  * cryo-FIB lamellae          (2D, folder with data.csv)

For every image or volume, the candidate segmentations are ranked from best to
worst. No ground truth of that image is used, and candidates are never overlaid,
merged or voted on.

How the 3D score works
----------------------
1. Measure the shape of each candidate: roughness, tiny fragments, blobs that
   are too thick, gaps, flat cut faces and, for vesicles, how many membrane
   rings are closed. The labelled volume shows whether objects are missing.
2. Express each cue relative to the other candidates of the same volume. For
   the placenta, also note how full the volume is: the same noise matters much
   more in a nearly empty volume than in a dense one.
3. A forest of decision trees turns the cues into a score. It learned from
     vesicles: the 40 candidates of the 5 volumes with ground truth, and
               copies of them in which whole vesicles were deleted (the score
               averages one model without and one with these copies)
     placenta: 4620 damaged copies of 330 blocks (160 cut from the
               two ground truths, half inverted, and 170 random patterns)
   These examples are stored in training_CryoET.csv and training_WL.csv.
4. Vesicles only: a placement check compares each candidate with the photo.
   Membranes are darker than their surroundings, so a label that misses them
   loses its contrast. This raises a warning and never changes the ranking.

Usage
-----
    python main.py rank     [FOLDER]   rank everything found in FOLDER
    python main.py evaluate [FOLDER]   test on volumes with ground truth
    python main.py train    [FOLDER]   rebuild the training_*.csv files

FOLDER defaults to data/raw; sub-folders are searched.
Input files are never modified. Results are written to results/ (change with -o).

Requirements: numpy pandas scipy scikit-learn matplotlib tifffile imagecodecs
"""

import os as _os
import warnings as _warnings

# scikit-learn can print this notice once per tree when the forests run in
# parallel. It is harmless here (no scikit-learn config is used) but floods the
# screen. The environment variable passes the same filter to worker processes.
_NOTICE = "`sklearn.utils.parallel.delayed` should be used"
_warnings.filterwarnings("ignore", message=_NOTICE)
_os.environ["PYTHONWARNINGS"] = ",".join(
    filter(None, [_os.environ.get("PYTHONWARNINGS"), "ignore:" + _NOTICE]))
