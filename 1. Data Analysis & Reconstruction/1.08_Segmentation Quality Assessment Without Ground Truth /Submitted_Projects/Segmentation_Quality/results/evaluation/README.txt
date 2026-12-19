EVALUATION
==========
Made by: python main.py evaluate
Run:     2026-12-17 22:43

report_3d.txt
    How well the 3D ranking works on the volumes that have ground truth.
    Each volume is ranked by a model that was trained without it.
      Spearman   1 = the predicted order is the true order, 0 = random order
      Dice lost  how much worse the top-ranked candidate is than the truly
                 best one (0 = the best was ranked first)
    Few volumes have ground truth (vesicles 5, placenta 2), so these numbers
    are rough.
