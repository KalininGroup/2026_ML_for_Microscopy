LAMELLAE
========
Remake:  python main.py rank --only lamellae
Run:     2026-12-17 02:08
Data:    169 images, labels per image: A, B, C, D
Mode:    key.csv found: trained and tested; the model was saved to models/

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
      p_<label>    the probability of each label being the proofread one
      proofread    the true answer, from key.csv
      correct      whether the program was right
      lamella      which images show the same lamella (answers were always
                   made by a model that never saw that lamella)

quality_alarm.csv
    One row per label:
      estimated_dice  the estimated Dice with the proofread label, judged from
                      this label alone
      ask_expert      True if the estimate is so low that a person should check
                      the label
      true_dice, origin  the real Dice and where the label came from (key.csv)

review_list_lamellae.csv
    THE EXPERT'S TO-DO LIST. Only the labels with ask_expert = True, worst
    estimated Dice first: check them from the top down.

proofread_report.txt
    How often the answer was right, tested on lamellae the model never saw,
    and how well the quality alarm finds poor labels.

WARNINGS (please look at these candidates)
    img_0015: no label passed the quality alarm, ask an expert
    img_0112: no label passed the quality alarm, ask an expert
