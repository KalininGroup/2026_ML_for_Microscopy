# Evening of 2026-12-15 (max): object-level rerun, continuity score, and the ML discussion

Written for max first, and for sam before the morning discussion. It keeps the whole discussion, not only
its conclusions: for each idea it says who raised it, what prompted it, the objections, and how the idea
changed. Nothing here is committed yet. Files: `04d_object_level.py`, `04f_continuity.py`, and this note, all in
`notebooks/max/` on branch `max/T003-design-space`. Results land in `results/max/design_space/`.

Contents
1. What was done this evening
2. Caveat B and the subset test, re-judged with an object-level measure
3. A z-continuity score (no ground truth), and why it failed
4. The ML discussion, round by round
5. Where the discussion stands: concerns, what is known work, what may be new
6. Proposed for the morning

---

## 1. What was done this evening

- Reran caveat B and the subset test (04b) on cryo-ET, judged by objects (vesicles) instead of voxels: `04d_object_level.py`.
  Checked at three object-size thresholds (200, 500, 1000 voxels).
- Tried the z-continuity idea from the discussion as a score without ground truth: `04f_continuity.py`.
- Prepared the removal of subject 1.26 (we are committed to 1.8, no fallback) on a separate branch, `max/T005-drop-1.26`,
  in worktree `../Hackathon_for_Microscopy_3-T005`. Not committed. Touches shared files (CONTRACTS.md, `common/paths.py`,
  ROADMAP.md), so sam has to hear about it first. Details in section 6.
- Not done yet: section 3 of notebook 04 (moving these results under caveat B, next to the figures). It is better to do
  that after we agree on the yardstick (decision 5 in `candidate_tasks.md`).

Practical notes: 04d takes about 5 minutes alone (the subset loop labels about 200 consensus volumes per tomogram), and
about 15 minutes for three thresholds in parallel. It needs 04b to have run once (it reads 04b's cache). `tqdm` is not a
project dependency, so 04f prints a plain counter; adding tqdm would change `pyproject.toml`, a shared file.

## 2. Caveat B and the subset test, at object level

### Why
Section 4 of `04c_design_notes.md` raised the doubt: Dice counts voxels, so one missed vesicle out of hundreds, or two
vesicles merged into one, barely moves it. Caveat B ("agreement does not rank the good predictions") and the subset
test may partly measure Dice's blindness, not the methods'.

### How
- Objects are 26-connected components. The ground truth is binary (not one label per vesicle), so this is the only way to
  get objects. Components under 500 voxels are not counted as objects in the GT or in the predictions, because the GT
  itself contains dozens of 1-50 voxel fragments (1-2% of its voxels). The small pieces are counted separately.
- A GT vesicle is **found** if one predicted object overlaps it with IoU >= 0.5 (that match is unique). Object F1 combines
  found / predicted and found / GT. Also counted: **missed** (less than 10% covered), **merged** (one predicted object
  holds more than half of two or more GT vesicles), **split** (two or more predicted objects each cover 20% or more of one
  GT vesicle), **false objects** (less than 10% on GT).
- New ground-truth-free methods, because the object measure made them natural: object agreement (mean object F1 with the
  other predictions), object F1 against the vote of all, and against the vote of the others (leave-one-out).

### Results (500 voxels; 200 and 1000 give the same picture)

**What Dice was hiding.** Each kind of damage (caveat A, unconfirmed) has its own object-level signature:

| kind of prediction | Dice | object F1 | missed | merged | small fragments |
|---|---|---|---|---|---|
| subset (only misses voxels) | 0.845 | 0.819 | 3.7 (up to 14) | 0 | 94 |
| superset (only adds voxels) | 0.844 | 0.788 | 0 | 13.6 (up to 54) | 70 |
| mixed (speckled) | 0.837 | 0.794 | 0 | 16.0 | 1034 |

Subsets lose whole vesicles, supersets glue neighbouring vesicles together, and the speckled ones also merge. Their mean
Dice is the same to two decimals.

**Dice and object F1 disagree among the good predictions.** The best prediction by Dice is not the best by object F1 in
3 of the 5 tomograms (024, 030, 042), at every threshold. The two yardsticks rank differently, so "which is best" depends
on which one we choose.

**The good predictions are less alike than Dice said.** Spread of object F1 among the good: 0.02 to 0.115 (Dice: 0.015 to 0.05).

**The vote is an accurate enough reference at object level, which reverses one 04b conclusion.**

| tomogram | vote of all | vote after trimming | vote of the good | best single | spread among good |
|---|---|---|---|---|---|
| 008 | 0.966 | 0.617 | 0.930 | 0.901 | 0.051 |
| 020 | 0.924 | 0.787 | 0.924 | 0.896 | 0.115 |
| 024 | 0.993 | 0.803 | 0.979 | 0.868 | 0.020 |
| 030 | 0.994 | 0.860 | 0.977 | 0.936 | 0.112 |
| 042 | 1.000 | 0.875 | 1.000 | 0.913 | 0.073 |

04b said: "you cannot order predictions more finely than the error of the reference". In voxels the vote's error (0.05)
was larger than the spread among the good. In objects, the vote's error (0 to 0.076) is smaller than the spread in all 5
tomograms. So comparing each prediction with the vote should work at object level. Caution: the vote is this good only
because the errors of the different predictions cancel. That fits caveat A (the predictions look like damaged copies of the
ground truth, not confirmed by the lab); with independent real models, it may not hold.

**Ranking methods, judged by object F1:**

| method (no GT) | rho among the good, per tomogram 008 / 020 / 024 / 030 / 042 | mean rho, all 8 | top pick is the best |
|---|---|---|---|
| agreement (voxel, the baseline) | -0.4 / -0.6 / -0.4 / -0.4 / 0.74 | 0.62 | 0 of 5 |
| object F1 vs vote of the others | -0.4 / 0.2 / 0.2 / 1.0 / 0.95 | **0.83** | **3 of 5** |
| object F1 vs vote of all | -0.4 / 0.2 / 0.4 / 0.8 / 0.95 | 0.78 | 2 of 5 |
| object agreement | 0.8 / -0.8 / -1.0 / 1.0 / 0.63 | 0.64 | 2 of 5 |
| STAPLE | 0.4 / 0.4 / -0.2 / -0.4 / -0.95 | 0.38 | 1 of 5 |
| subsets of 4, no GT | 0.26 / 0.63 / -0.74 / -0.77 / -0.06 | -0.18 | 0 of 5 |
| subsets of 4, judged with GT (diagnostic) | 0.8 / 0.4 / -0.2 / -0.2 / -0.74 | 0.13 | 0 of 5 |

- The voxel agreement baseline does worse when judged by objects: it never picks the best prediction.
- Object F1 against the leave-one-out vote is the best method without ground truth: 0.73 / 0.83 / 0.82 mean rho at
  200 / 500 / 1000 voxels, top pick right 3 of 5 times at every threshold. Among the good only, it is still noisy.
- Subsets and trimming stay useless, also when judged by objects and even with the ground truth inside the method.
  Trimming loses 4 to 11 whole vesicles.
- Same warning as in 04b: with 4 good predictions per tomogram, a single rho means little.

### What this changes
- Caveat B holds, and is sharper: the voxel baseline does not rank by objects at all.
- The "reference too inaccurate" argument from 04b holds for voxels, not for objects.
- Decision 5 (the yardstick) matters: Dice and object F1 pick different winners.
- For the error maps, the object breakdown (missed, merged, split) is already a per-vesicle error report.

## 3. A z-continuity score, and why it failed

### Where it came from
From the discussion (section 4, round 4): max pointed out that a human labeller checks slices n-1 and n+1 to make sure a
vesicle is real. Claude proposed a cheap version that needs no trained model: does each prediction's foreground continue
into the neighbouring slices, the way a vesicle about 16 slices tall must?

### How
Four scores per prediction, no ground truth:
- **support either / both**: share of foreground voxels with foreground within 2 voxels (in x-y) in slice z-1 or z+1
  (either side, or both sides);
- **tall objects**: share of objects (500 voxels or more) spanning at least 8 slices;
- **profile roughness**: how jerkily each object's cross-section area changes from slice to slice.

The ground truth got the same scores, as a reference.

### Results
The score runs backwards. The worse predictions are more continuous, and **the ground truth is the least continuous of
all**:

| | support both | tall objects | profile roughness |
|---|---|---|---|
| ground truth | 0.896 | 0.860 | 0.249 |
| subset | 0.896 | 0.913 | 0.204 |
| superset | 0.921 | 0.929 | 0.187 |
| mixed | 0.917 | 0.947 | 0.198 |

Against object F1, every continuity score has a negative mean rho (-0.18 to -0.60), and none picks the best prediction in
any tomogram.

### Interpretation (a hypothesis, not checked)
- The ground truth looks like it was drawn slice by slice: rough from one slice to the next.
- The predictions look like the ground truth after 3D operations (grow, shrink), which smooth shapes in z as a side effect.
  So continuity rewards the damage.
- Part of the "tall objects" effect is a selection effect: shrinking removes small objects, leaving the tall ones.

### The lesson
Continuity of the *label alone* measures how the label was made, not whether it is right. To use continuity as a physical
check, it has to be checked against the *image*: is there membrane signal continuing in z where the label continues? That
is exactly the point max made in question 2 (section 4, round 5). This experiment supports it.

## 4. The ML discussion, round by round

Each round: what max said, what Claude answered, and why. Names of published work are quoted from memory and need
checking before being cited.

### Round 1: ML ranking, and a model that watches the network train
**max** proposed two things:
- an ML model fed with the candidate measures (the predictors) plus image landmark references, to rank the predictions and
  compare with the little ground truth we have;
- a model whose job is to watch what happens while a segmentation network is being fitted, to understand which features
  drive segmentation and weigh them correctly for each new dataset. Flagged by max as a whole new scope.

**Claude** answered:
- Ranking: yes, but the data is tiny (40 cryo-ET predictions in 5 tomograms, 18 placenta predictions in 2 volumes). A model
  trained per prediction would learn the damage recipe (4 subsets, 2 supersets, 2 speckled per tomogram) and shortcuts like
  "the biggest subset wins".
- Proposed instead to train **per object**: each predicted vesicle is one example (found, missed, merged...), which turns 40
  examples into thousands. Keep the model small, validate by leaving one tomogram out. On FIB-SEM this is task C9.
- The watcher model: a known research area (label errors spotted through training dynamics: "dataset cartography", "area
  under the margin", "confident learning"). Judged too big for the hackathon; a cheap cut suggested (one small network
  per FIB-SEM slot, compare loss curves).

**Why**: Claude read the idea as "rank predictions with ML" and went to the data limits first.

### Round 2: max pushes for the bigger version
**max**: the topic can be bigger. The aim is to link segmentation and image without ground truth: fit a model on more or
less good predictions, analyse what happens, extract the relevant features, maybe produce a much better fit. Even a proof
of concept is a discovery. If data is the limit, the hackathon accepts new subjects, and datasets from other problems could
be merged.

**Claude** reframed it as: a label that matches the image is easy to learn from the image, a wrong one is learned late or
not at all. Three levels:
1. *cross-fitting*: per prediction, train a small network on half the tomogram, test on the other half. Score = how well
   the prediction is reproduced on the unseen half. Bonus: the network's output is a cleaned segmentation.
   Limitation: a consistent bias can be learned too.
2. *training dynamics*: per-voxel learning curves as error maps, checked on the 5 GT tomograms (millions of voxels).
3. *meta-model*: dynamics features don't depend on the dataset. Damage good labels in known ways on any dataset, learn
   "dynamics -> damaged", apply elsewhere. The supervision is generated, so data stops being the limit.

Concerns raised: "hard to see" and "wrong" get confused; networks eventually memorise everything; synthetic vs real errors;
compute (GPU?). Suggested pitching it as a track C11 inside 1.8, with a go/no-go after level 1.

### Round 3: max corrects the framing
**max**: it is not about labels being right or wrong. The core is: we have images and want to detect things. Analysing every
edge and notch doesn't tell us what we want to label, and ground truth always has some imprecision (flat lines, a few
pixels of margin). The question is how relevant each edge, notch and pixel is to the image, and in what way. A model fitted
to detect one thing (vesicles) would be re-run with another purpose (centrioles, nuclei). Models are black boxes and
stochastic. With multiple predictions (maybe noise, maybe not: don't assume), learn what change in the image induces change
in the detection, and get as output a true understanding of the image. No training or validating with ground truth, which
can be biased.

**Claude** acknowledged that rounds 1 and 2 had bent the idea back into label quality. Restated it: give each pixel a profile
across detectors and purposes (change it, which detections move and how), treat the detectors' disagreements as
information, and read the result as a description of the image. Placed it among neighbouring fields:
- perturbation analysis (hide a region, watch the output move): one model and one purpose at a time;
- surrogate models (a simple model mimics a black box, then you read the simple one);
- foundation models (per-pixel features that serve many tasks, learned from raw images).

What may be new is the combination: a cross-detector, cross-purpose relevance profile used as the description of the image.

Main obstacle named: the hackathon gives the models' outputs, not the models, so we can't perturb an image and watch a model
respond. Workarounds: train stand-in networks (one per prediction), or train our own ensemble with different seeds.
FIB-SEM was proposed as the playground (5 classes on the same image, 4 versions of each label).

Risks: relevance maps can look convincing while barely depending on the model (a published sanity-check study); maps may
show the models' shortcuts rather than the image (still a finding); evaluation has to be by stability and agreement.

### Round 4: helper model, continuity, other outputs
**max**:
- reading "surrogate", thought of making it an *input*, a helper: overfit on a specific image to get better quality, with
  the adaptation loss used to rank the predictions, all without ground truth;
- between a human and a segmentation model there is no difference in the information the image gives; maybe existing
  models need feedback, the way human brains learn from similarities to understand what they look at;
- **continuity**: a labeller looks at z-slices n-1 and n+1 (or times t-1 and t+1) to reassure themselves a vesicle is there;
- asked for more outside-the-box thinking, and for outputs other than a map.

**Claude**:
- The helper is test-time adaptation / self-training (known to work in some settings). max's twist, *how much a prediction
  must change during adaptation, as a ranking signal*, is a good one.
- Concern: a loop that trains on its own output drifts toward what it already believes. It needs an anchor that isn't a label.
- Continuity is such an anchor: it comes from physics, not from an annotator. Cryo-ET denoising already learns without clean
  data this way (Cryo-CARE, from two noisy copies of the same tomogram). The loop: models propose, consistency judges, the
  model adapts on what stays consistent, repeat. Ranking = distance to the consistent state.
- FIB-SEM has time-like continuity built in (131 of 169 images are repeat exposures of 36 lamellae). It is flagged as a
  question for the organisers, because it could also be a shortcut to the key.
- The human analogy maps onto: a prior learned elsewhere (pretrained features) + consistency checks (invariances) +
  occasional correction. The occasional correction is the brief's review strategy.
- A further reframing: treat the 8 predictions as 8 instruments measuring the same image, each with an unknown distortion,
  and estimate the image structure and every distortion together, like recovering a sharp image from several blurred
  telescope frames. STAPLE is a crude version (one error rate per prediction for the whole image). max's version makes the
  distortion depend on image content.
- Outputs beyond maps: counterfactuals (minimal edits that flip a detection), a catalogue of image motifs and their effects,
  a dependency graph (objects linked across z and to their neighbours), a probability distribution per object, a stability
  number per image. Claude picked counterfactuals and the motif catalogue.
- What can't be avoided: a system judged only against itself can agree on the same wrong answer (the shared-error caveat).
  The way out is an anchor from outside the models: physics, invariances, or a little human feedback.

### Round 5: max's questions, and the answers

**Q1. "Not continuing to train on its own data, but crossing it with the image, looking at what was weird, and correcting."**
Agreed, and it is a different loop from self-training: the image is the anchor, not the model's own output. The open part
is what defines "weird". A strong candidate: the other objects in the same image. A GT tomogram holds 25 to 214 vesicles of 500 voxels or more, so
"weird" can mean "unlike the other vesicles in this image", in shape and in the image signal around them. That needs no
ground truth and no outside dataset. It is also the general form of the shell model (C4): the shell model writes down by
hand what a vesicle looks like; this would learn it from the image's own population. max kept the earlier twist
(adaptation size as a ranking signal).

**Q2. "We don't have the models for each prediction. I lost track of the shell model. And if continuity is physics, isn't
the image itself our information about physics?"**
- The models aren't needed for continuity or for the shell model: both work on the outputs plus the image.
- The shell model is still relevant, and Q1 gives it a better form (learned from the population of vesicles in the image).
- On physics: yes. The image is the measurement of the physics. The prior (a membrane is continuous and about 4-5 voxels
  thick; the microscope loses the caps along z, the missing wedge) tells how to read that measurement. You need both.
- **This evening's experiment (section 3) supports max's point**: continuity measured on the labels alone ran backwards,
  because it measured how the labels were made. Continuity has to be checked against the image signal.

**Q3.** No comment.

**Q4. "Even the proposed ground truth feels shaky. It may work well enough for them, but a human eye could debate it. It
feels like it's there for us to understand what we are looking at."**
The data agrees. The cryo-ET ground truth has dozens of 1-50 voxel fragments per tomogram, and is rougher and less
continuous in z than every prediction (section 3). The placenta ground truth has rectangular holes and smooth regions
labelled as tissue (first-look notebooks). So the ground truth is best treated as one more careful opinion, useful to check
our understanding, not as the target. Consequences:
- report agreement with the ground truth as one view among several;
- places where the ground truth disagrees with every method and with the image are findings, not failures.

**Q5. "Why not all outputs? When did humans stop at one opinion when looking at an image? Present several and let people see
which one they understand. Abstractly the output is information; its shape matters less, and choosing a shape is a loss."**
Agreed in principle: every choice of output throws information away. The counterweight is attention: showing everything
hands the sorting work to the viewer. A design that keeps both:
- one complete data layer (per voxel, per object, per prediction: every measure, every model's response, kept);
- several views of it (maps, counterfactuals, motifs, graph, per-object distributions, ranking), each a rendering, none the
  answer;
- people pick the views they understand. A view can be ranked by how useful it is, but none is deleted.
This also fits the brief: different reviewers (a biologist, a model developer) want different views of the same information.

**"Would these reactions change what can't be avoided?"**
Partly, yes:
- The unavoidable problem in round 4 was "a system judged only against itself can agree on the same wrong answer". Q1 and
  Q2 bring two anchors that are not predictions: the image signal, and the population of objects in the same image. An
  error that every prediction shares can still be caught if it disagrees with the image or looks unlike the other vesicles.
  That is the part of the problem the vote cannot see, so this is a real change.
- Q4 changes how we validate: if the ground truth is shaky, "matches the ground truth" is not the final test either.
  Validation becomes "independent anchors agree" (image, population, continuity, and the ground truth as one more voice).
- What still can't be avoided: information that isn't in the image. Where the image is ambiguous (missing wedge, noise),
  no method recovers it. The honest output there is "uncertain", which is itself useful for review.

**What this means for the deliverables (max, after the discussion).** The brief asks for a review-prioritisation strategy,
so "uncertain" is an output, not a failure: the deliverable has to flag where a reviewer should look. Two kinds of flag,
kept apart when we can tell them apart:
- *wrong*: the label disagrees with the anchors (image, other vesicles, other predictions) where the image is clear;
- *hard to see*: the image itself is ambiguous there (missing wedge, noise), so no method can decide.
Both go to the reviewer; the first kind says "check this label", the second "a human must judge here". Separating them is
the scientific question listed in section 5.

## 5. Where the discussion stands

### What is known work (to check before citing; quoted from memory)
- Label errors seen through training dynamics: dataset cartography, area under the margin, confident learning.
- Test-time adaptation and self-training (models tuning themselves on unlabelled test images).
- Learning from noise without clean data: Noise2Noise, Cryo-CARE (cryo-ET).
- Perturbation-based explanations (occlusion, randomised masks), surrogate models (LIME), concept-based explanations
  (TCAV and concept discovery), and the sanity-check study of saliency maps.
- Combining several annotators with per-annotator error models (STAPLE; later, error models that depend on the image).

### What may be new (the angle to test, not a claim)
- A per-pixel or per-object profile built from several detectors and several purposes, used as the description of the
  image, with disagreement kept as information.
- Predictions treated as instruments with content-dependent distortions, estimated jointly with the image structure.
- "Weird" defined by the population of objects in the same image, with the image as the anchor, and the size of the
  correction used as a ranking signal.

### Open concerns
- We have model outputs, not models: anything that perturbs the image needs stand-in models or our own ensemble.
- Compute: this PC, plus the lab's HIVE machine (512 GB RAM, probably a good GPU). To check: its GPU, how much we would
  use, and how many people in the lab heavy jobs would disturb. On CPU only, small 2D networks on patches are realistic.
- The 3D predictions *look like* damaged copies of the ground truth (caveat A: strict subsets and supersets, a fixed recipe
  per tomogram). This is our reading of the data, not confirmed by the lab (question for the organisers). If it holds,
  anything that works here must be re-checked on FIB-SEM, where the errors come from real models.
- Hard-to-see vs wrong: an anchor can flag both; separating them is the scientific question, and both must reach the
  reviewer (see the deliverables paragraph at the end of section 4).
- With 4-5 good predictions per volume, any ranking statistic is weak; prefer per-object and per-voxel evaluations.

## 6. Proposed for the morning

1. **Yardstick (decision 5)**: object F1 for cryo-ET, alongside Dice. This evening shows they pick different winners.
2. **Baseline update**: replace voxel agreement with object F1 against the leave-one-out vote as the cryo-ET baseline (best
   method without ground truth tonight), keeping the caveat-A warning.
3. **Continuity against the image, not the label**: a quick test of whether membrane signal continues in z where each
   prediction's objects continue. This also covers the "weird compared with the other vesicles" idea from Q1.
4. **The bigger idea as an exploratory track** (C11, by whoever wants it): start with the population-of-objects anchor on
   cryo-ET (cheap, no network), and the cross-detector profile on FIB-SEM (needs small networks). Go/no-go after half a day.
5. **Subject 1.26 removal**: branch `max/T005-drop-1.26`, ready but not committed. It edits CONTRACTS.md, README.md,
   ROADMAP.md, docs/{SUBJECTS,WORKFLOW,PLAN,KICKOFF_HANDOFF}.md, `scripts/download_data.py` (drops the `s2` dataset) and
   `src/hack/common/paths.py` (drops `S2_SARS2` and `sars2_root()`). Shared files, so sam agrees first. PLAN.md and
   KICKOFF_HANDOFF.md are pre-repo notes; deleting them could be simpler than keeping edited copies.
6. **Notebook 04**: add the object-level results under caveat B once the yardstick is agreed.
