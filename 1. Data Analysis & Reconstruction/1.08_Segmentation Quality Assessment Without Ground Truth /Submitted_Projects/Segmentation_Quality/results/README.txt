RESULTS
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
