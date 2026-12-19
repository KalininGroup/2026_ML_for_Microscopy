# How we used Valency (Bond) in this project

Team Unlabeled · Challenge 1.8, Segmentation Quality Assessment Without Ground Truth

Valency, through its MCP server Bond, was our literature layer from the first
idea to the final write-up. We connected the Valency MCP to Claude, following
the organisers' guide, and used Claude as our research assistant. Claude searched
Valency, opened the papers and helped us read them; we asked the questions and
made the decisions. Valency mattered most in three places:

- **Method.** It found the papers that set the shape of our method.
- **The placenta model.** A warning we found through Valency led to the test that
  caught the model's biggest weakness.
- **Honesty of the write-up.** Reading the cited papers in full showed that
  five of our claims went further than their sources, and we corrected them.

## 1. Initial research: deciding what to build

We started with open questions rather than paper titles, and Valency's search
by meaning was the right tool for that. Typical questions:

- Can the Dice score of a single segmentation be predicted without ground truth,
  by training on damaged copies of the ground truth?
- Can a segmentation be judged from the image alone (boundary contrast, region
  uniformity)?
- Has anyone ranked segmentation models in electron microscopy or cryo-ET
  without annotations?
- How should failure detection be evaluated?

The answers set the direction of our method:

| What Valency surfaced | What we took from it |
|---|---|
| Zenk et al., a benchmark of failure-detection methods ([doi:10.1016/j.media.2024.103392](https://doi.org/10.1016/j.media.2024.103392)) | Agreement between several predictions works best, but the organisers ruled out combining the candidates. So we knew from the start that each 3D candidate had to be judged on its own; the lamella model compares labels with each other only through summary numbers, never by merging or voting. We also took the risk-coverage curve (AURC) from it as our way of evaluating the quality alarm. |
| Kohlberger et al., predicting segmentation error without ground truth ([doi:10.1007/978-3-642-33415-3_65](https://doi.org/10.1007/978-3-642-33415-3_65)) | Our core design: measure each candidate's own features and let a learned model turn them into a quality score. |
| Chen and Murphy, evaluating cell segmentation without reference ([doi:10.1091/mbc.E22-08-0364](https://doi.org/10.1091/mbc.E22-08-0364)) | Z-scoring quality measures before combining them, which we adapted to work within each volume, and an untrained principal-component score, which became our label-free cross-check. |
| Valindria et al., reverse classification accuracy ([doi:10.1109/TMI.2017.2665165](https://doi.org/10.1109/TMI.2017.2665165)) | The warning that simulated damage may not look like real failures (see Section 4). |
| Maier-Hein et al., Metrics Reloaded ([doi:10.1038/s41592-023-02151-z](https://doi.org/10.1038/s41592-023-02151-z)) | Compute every metric per image, then average. Dice is unreliable for many small objects, so report an object-level score beside it. |
| Haehn et al., guided proofreading ([doi:10.1109/CVPR.2018.00971](https://doi.org/10.1109/CVPR.2018.00971)) | A ranked review list, one item at a time, as the model for our expert-review strategy. |

We used the search results to decide which papers to read in full and which
to drop.

## 2. Preprocessing: deciding what not to do

Before touching the data we asked Valency about the usual preprocessing steps:

- denoising cryo-ET tomograms, and the artefacts denoisers can introduce;
- percentile intensity normalisation;
- harmonising intensities across images;
- removing small fragments from masks.

The literature cut both ways. Denoising helps visual contrast, but it can add
structures that are not there, and harmonisation can remove or invent
features. For the 3D data this settled a simple rule: the ranking is computed
from the masks alone, as delivered, so no choice of image preprocessing can
change it. Masks are never cleaned either: small fragments are one of the
defects we measure, so removing them first would hide exactly what we look
for. The search on small fragments led back to Metrics Reloaded. There we
found that matching objects when they overlap by more than half (IoU > 0.5) is
an accepted rule, and that
filtering out small objects changes the result. We therefore report object F1
next to Dice instead of filtering.

## 3. Verifying our sources: reading the papers in full

Once the method existed, we went back through every paper our documents cite
and read the ones we relied on in full, rather than relying on abstracts. The
reading found five places where we had claimed more than the
paper supports:

1. **Zenk et al.:** a sentence about size bias that we had used to justify
   measuring shape as shares of size is about averaging uncertainty maps, not
   shape. We now present shares as our own design choice.
2. **Valindria et al.:** the paper warns about simulated damage. It does not
   endorse training on it, which we had implied.
3. **Varma and Simon** ([doi:10.1186/1471-2105-7-91](https://doi.org/10.1186/1471-2105-7-91)):
   their result on nested validation comes with conditions that we now state.
4. **Haehn et al.:** their ranking is trained on expert labels, so it cannot be
   our evidence that ranking helps. Our evidence is our own risk-coverage result.
5. **Valindria et al., a second time:** a final re-reading of the full paper,
   just before submission, showed that our project description described
   reverse classification accuracy wrongly. We had written that it "trains on
   simulated references". In fact it trains a classifier on the new image, with
   that image's predicted segmentation as pseudo ground truth, and tests it on
   reference images with known labels. We had also written that our
   leave-one-damage-type-out test followed the paper; the test is ours, and the
   paper's warning about simulated errors is only the reason we ran it. Both
   sentences were corrected.

The full texts also changed how we counted our evidence:

- **Zenk et al.:** trained quality scorers became unreliable with about 21
  training cases. Since the candidates of one volume are not independent, our
  real sample is 5 vesicle volumes and 2 placenta volumes, not 40 candidates.
- **Spearman's 1904 paper:** it discusses the error of the coefficient. This
  led us to a chance check for each volume, because a correlation from only
  8 candidates is uncertain.

## 4. Iterations shaped by the literature

The clearest example of Valency's impact is the placenta model. It learns
almost entirely from damaged copies of the two ground-truth volumes. Because of
Valindria's warning, we planned from the start to leave each kind of damage out
of training in turn and check that the model still works. When we ran that
test, it failed: with surface bites left out, the ranking of volume WL011
collapsed from 0.78 to 0.06, because the model had partly learned the damage
types. We fixed it by training on copies with two or three kinds of damage
combined. We set the rule for accepting the fix before running it. The fix
raised the worst case to 0.57 and left the mean unchanged. The test existed
because of a paper Valency surfaced; the headline score alone (0.88) would not
have shown the weakness.

Other iterations followed the same pattern:

- **Ensemble agreement ruled out (Zenk).** This kept us on single-candidate
  shape measures for the 3D data throughout. It also explains why our numbers
  cannot be compared with Zenk's best results.
- **PCA cross-check (Chen and Murphy).** They report 0.83 agreement with expert
  judgement; on our data it reached only 0.38 for the vesicles and 0.12 for the
  placenta. We kept it as a warning for the review list rather than as a score.
- **Roundness (Glynn et al., [doi:10.1016/j.crmeth.2025.101080](https://doi.org/10.1016/j.crmeth.2025.101080)).**
  The paper behind the vesicle ground truth filters by sphericity. We tested
  roundness as a measure; the gain was too small, so we dropped it.
- **Checks on ourselves (Zenk, Varma and Simon, Spearman).**
  - We re-ran validation with settings chosen inside the loop, and stated what
    that loop does not cover.
  - We added a chance check for every volume.
  - We trained the 3D models on shuffled answers: their scores fell to −0.22
    and −0.15, against 0.90 and 0.88 with the real answers.

## 5. Reviewing our final documents

Our final account, *Iterations and decisions*, was itself reviewed against the
same literature. We used Claude, with the papers we had read through Valency, to:

- check each citation in it against the paper it cites;
- check that the numbers agree with the code and the validation output;
- complete the missing reference details.

## 6. What it added, and its limits

**What it added:**

- One place to search by meaning, check a citation by title and read the full
  text. This turned "we think this paper says X" into "we read that the paper
  says X", inside the same session where we were writing code.
- It changed the method (single-candidate scoring in 3D, a PCA cross-check, a
  ranked review list).
- It caught the placenta weakness, through the test that Valindria's warning
  led us to plan.
- It made our claims smaller and more accurate.

**Its limits:**

- A search result is a pointer, not evidence: every claim we rely on was
  checked against the full text, and even so one description of a cited
  method was wrong until a final re-reading caught it.
