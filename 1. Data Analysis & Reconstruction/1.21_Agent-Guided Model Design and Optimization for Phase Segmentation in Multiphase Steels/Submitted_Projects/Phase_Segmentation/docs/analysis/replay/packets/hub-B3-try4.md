# Packet hub-B3 try 4

## System prompt of the main role (verbatim)

# Briefing: phase segmentation of DP800 steel

Every track starts from this page and nothing else: the researcher (B1) and the agents (B2, B3). Your own history (your logbook, what you read) builds up from here.

## 1. Goal

Develop a deep-learning model that segments SEM images of DP800 dual-phase steel into **ferrite** and **martensite**, and improve it, starting from the common baseline B0 (section 5). What counts is the validation result of your final configuration and how you got there:
- **Accuracy:** per-phase IoU, mean IoU, precision and recall.
- **Phase-area fraction:** how well the model's martensite area fraction per image matches the ground truth. This is the number a metallurgist reads from such an image.
- **Effort:** your time, compute and (for agents) LLM use.

There is no single right answer, and you are not expected to find a global optimum. Report the best configuration you observed, keep unsuccessful tries, and link each decision to the evidence behind it.

## 2. The material and the data

- **Material:** DP800, a dual-phase steel. Its microstructure consists of two phases, ferrite and martensite, imaged by scanning electron microscopy (SEM).
- **Data:** SEM fields with pixel-wise masks, from Zenodo record 11224127 (CC BY 4.0). Each field is a 512 × 512 grayscale image.
- **Labels:** 0 = ferrite, 1 = martensite, 255 = ignored (damage and a few border pixels). Pixels with 255 are excluded from training losses and from every score.
- **Split** (`data/splits/split_v2.json`): **143 train, 20 validation, 7 test** fields. Fields that show overlapping parts of the same micrograph are always in the same split.
  - **Train** fits the weights.
  - **Validation** guides every design decision and selects your final configuration.
  - **Test** is not available to you. Each track's final configuration is evaluated on it once, at the end, by the team. Never tune on it.
- **Class balance (training fields):** 72% of the labelled pixels are ferrite and 28% martensite. Per field, the martensite fraction ranges from 7% to 64%.

## 3. How results are scored

On the 20 validation fields, all pixels with label 255 left out:

| Score | Meaning |
|---|---|
| `iou_martensite`, `iou_ferrite`, `miou` | intersection over union per phase, and their mean, over all validation pixels |
| `precision_martensite`, `recall_martensite` | of the pixels predicted as martensite, the share that is martensite; of the true martensite pixels, the share found |
| `frac_err_pp` | mean over fields of (predicted − true) martensite area fraction, in percentage points. The fraction is martensite pixels ÷ non-ignored pixels. Negative means too little martensite |
| `frac_mae_pp` | mean over fields of the absolute fraction error, in percentage points |
| `precision_ferrite`, `recall_ferrite`, `frac_err_pp_ferrite`, `frac_mae_pp_ferrite` | the same for ferrite |
| `boundary_err_rate`, `interior_err_rate` | share of wrong pixels within 2 px of a true ferrite–martensite boundary, and everywhere else |
| `boundary_share_of_errors` | share of all wrong pixels that lie in that boundary band |
| `small_regions`, `small_regions_missed` | true martensite regions smaller than 200 px, and how many of them the prediction covers less than half of |
| `false_regions` | predicted martensite regions of which less than half is true martensite |

Every run also writes its validation predictions and an **error map** per field: red = martensite the model missed, blue = ferrite predicted as martensite, yellow = ignored pixels.

## 4. How to run a try

One try = one training run with a configuration, about 8 minutes of training on the V100 GPU, then prediction and scoring on the validation fields. One GPU job runs at a time.

- **Researcher (B1):** from the repo root on the TU Wien JupyterHub:
  ```bash
  python scripts/run_experiment.py --track B1 --set <setting>=<value> \
      --hypothesis "<what you expect, and why>" --idea "<short name>" \
      --source "<paper id, or 'own reasoning'>" --human-minutes <n>
  ```
- **Agents (B2, B3):** the same run, started for them once the critic approves their hypothesis card.

**What you may change:** only the settings menu below. No code changes.

| Setting | Options |
|---|---|
| `arch` | unet, unetplusplus, fpn |
| `encoder` | resnet18, resnet34, efficientnet-b0 (ImageNet-pretrained) |
| `loss` | ce, ce+dice, focal+dice |
| `martensite_weight` | 1, 2, 4 |
| `augment` | none, flips, flips+brightness, flips+brightness+scale |
| `crop` | 256, 512 |
| `lr` | 0.0001, 0.0003, 0.001 |
| `postprocess` | none, closing |

**Fixed for every track:** the split, the scoring, the GPU, and the budget: 8 minutes of training per try, 4 tries per track.

**Failed runs:** a run that crashes or runs longer than 15 minutes still counts as a try.

**Literature:** search and read papers with the shared literature tool. Same sources for every track.
- **Agents:** the `search_papers` and `read_paper` tools.
- **Researcher (B1):**
  ```bash
  python -m mh3.literature search "<query>" --why "<hypothesis>" --track B1 --try <n>
  python -m mh3.literature read <paper id> --question "<question>" --track B1 --try <n>
  ```

At most 4 literature calls per try, the same for every track, and no other sources.

**AI use in B1:** not applicable, the team runs no B1 track.

## 5. The baseline B0

**Configuration:** U-Net with a ResNet-34 encoder (ImageNet-pretrained), loss cross-entropy + Dice, martensite class weight 1, flip augmentation, full 512 × 512 fields (no cropping), learning rate 3·10⁻⁴, no post-processing. Fixed: AdamW (weight decay 10⁻⁴), batch size 8, cosine learning-rate decay over the 8-minute budget, mixed precision on the GPU, grayscale input.

**Result** on the validation fields, 3 seeds (`results/split_v2/b0_summary.json`):

| Score | mean ± std |
|---|---|
| martensite IoU | 0.803 ± 0.001 |
| ferrite IoU | 0.916 ± 0.001 |
| mean IoU | 0.860 ± 0.001 |
| martensite precision / recall | 0.892 / 0.890 |
| martensite fraction error, mean absolute | 1.41 ± 0.20 pp |
| martensite fraction error, signed | −0.05 ± 0.09 pp |

Rerunning B0 with another seed moves martensite IoU by about ±0.002 (2 × std). Smaller differences between two tries cannot be told apart from chance. Per-field scores are in each run's `scores_val.json` (`results/split_v2/runs/`).

**When a change counts as an improvement** (the rule in `src/mh3/config.py`): a try is kept if martensite IoU rises by at least 0.005 and the martensite fraction error (`frac_mae_pp`) gets no more than 0.5 pp worse. The first try of a track is compared with the B0 mean, later tries with the best kept one.

## 6. What to record for every try

Before the run:
- **hypothesis:** what you expect to change, and why;
- **sources:** the papers it rests on, or "own reasoning".

After the run:
- **result:** the scores;
- **decision:** keep it or go back, and why.

Also record your effort:
- **B1:** your minutes (reading, thinking, analysis), with setup work recorded separately.
- **Agents:** LLM calls, tokens and time.

Failed and unhelpful tries stay in the log.

## 7. After the last try

⟦TEAM DECISION. *Proposed (Nick):* rerun the best configuration with 2 more seeds, so its result has a spread like B0's. Then the team scores it once on the 7 test fields. No tuning after that.⟧


# Skill: propose one try as a testable hypothesis

1. **Start from the evidence you have.** Read the logbook and the last analysis first. State a number only if you read it there or in a tool result.
2. **Consider 2–3 candidate changes**, then pick one. Weigh the expected gain, the risk of making another score worse, and whether the result will be interpretable.
3. **Change as little as possible.** One setting per try lets you attribute the effect. Change several settings only when they belong to one idea, and say why.
4. **Write the hypothesis as: If [change], then [effect on one score], because [mechanism].** The mechanism should connect the change to what the images and the error analysis show.
5. **Predict a size, not just a direction.** Differences within the baseline's seed noise cannot be told apart from chance, so a useful prediction is larger than that noise.
6. **Say what would prove you wrong** before the run.
7. **Cite what you used.** Every passage that helped you choose or reject an option goes into evidence: the passage id, words copied from the researcher's reply, in `supports` the setting it is about, in `expect` whether it speaks for or against and what follows for this try. Don't name a paper or passage in the hypothesis or own_reasoning without such an item; without copied words, drop the claim. Leave evidence empty only when no passage influenced the choice.
8. **Budget:** every try costs one of a fixed number of GPU runs, crashed runs included. Prefer the try whose result will teach you the most, whatever the outcome.


# Skill: research with a small literature budget

You have at most 4 literature calls per try (search and read together). Failed calls count.

1. **Ask one question per try.** Take it from the last analysis: what error do you see, and what could change it? Write the question before you search.
2. **Search with the concepts, not the whole sentence.** Split the question into 2–3 concepts (the error, the method, the image type) and use their usual technical words.
3. **Read before you rely.** A title or an abstract is not evidence of a method's effect. Read the passage that reports the result, ideally Methods or Results.
4. **Check that the source applies.** Note the material, the imaging method, the data size and the metric of the paper. A result on different images is a reason to test an idea, not proof that it works here.
5. **Copy, don't paraphrase.** Researcher: for every passage that could change the choice, return the passage id, one complete sentence copied exactly, and whether it speaks for or against which option. Include findings against an option and findings of no effect. Only copied words can be cited.
6. **Say what stayed open.** End with what you looked for and did not find. "Not enough evidence" is a valid answer.


## The card format (submit_card; code checks it)

```python
class EvidenceItem(BaseModel):
    passage: str = Field(description="passage id exactly as read_paper returned it, e.g. W123/P12")
    quote: str = Field(description="words copied verbatim from that passage")
    supports: str = Field(description="the menu setting this quote supports, e.g. lr")
    expect: str = Field(description="what this passage makes you expect for this try")


class HypothesisCard(BaseModel):
    """One try. Fill every field; the run starts only after code has checked it."""
    changes: list[SettingChange] = Field(description="menu settings to change from the current best configuration")
    hypothesis: str = Field(description="If [change], then [effect on the metric], because [mechanism].")
    metric: Metric = Field(description="the one score this try is meant to move")
    direction: Literal["up", "down"]
    expected_size: float = Field(description="expected absolute change of that score, e.g. 0.01 for IoU, 0.5 for pp")
    falsified_if: str = Field(description="the result that would show the hypothesis is wrong")
    evidence: list[EvidenceItem] = Field(default_factory=list, description="empty if the idea is own reasoning")
    own_reasoning: Optional[str] = Field(default=None, description="the reasoning, when no passage supports it")


```

## Your prompt for this try (verbatim)

Track B3. Tries left: 1.
Current best configuration (the next try changes this): {"arch": "unet", "encoder": "resnet34", "loss": "ce+dice", "martensite_weight": 1, "augment": "flips", "crop": 512, "lr": 0.0003, "postprocess": "none"}
Its validation scores (the reference for the keep rule): {"iou_martensite": 0.8033, "frac_mae_pp": 1.412, "recall_martensite": 0.8902, "boundary_err_rate": 0.2879, "small_regions_missed": 85.6667}
Seed noise band (2 x B0 std) per score: {"iou_martensite": 0.002, "iou_ferrite": 0.0011, "miou": 0.0015, "precision_martensite": 0.0035, "recall_martensite": 0.0026, "frac_err_pp": 0.184, "frac_mae_pp": 0.403, "boundary_err_rate": 0.0041, "boundary_share_of_errors": 0.0011, "false_regions": 12.8582, "frac_err_pp_ferrite": 0.184, "frac_mae_pp_ferrite": 0.403, "interior_err_rate": 0.0003, "precision_ferrite": 0.001, "recall_ferrite": 0.0017, "small_regions": 0.0, "small_regions_missed": 1.1547}
Logbook so far: [{"try": 1, "change": {"arch": "unetplusplus"}, "hypothesis": "If the decoder is switched from U-Net to U-Net++ (encoder and all else unchanged), then martensite IoU rises by about 0.006, mostly through fewer boundary-band errors, because the nested, densely connected skip pathways fuse high-resolution encoder features at several decoder depths and so should place ferrite\u2013martensite boundaries more precisely. The baseline's boundary_err_rate of 0.288 suggests boundaries are where most of the remaining error is.", "status": "ok", "iou_martensite": 0.8049916224728294, "frac_mae_pp": 1.0923420591570294, "decision": "revert", "verdict": "inconclusive"}, {"try": 2, "change": {"lr": 0.001}, "hypothesis": "If the learning rate is raised from 3e-4 to 1e-3 (U-Net/ResNet-34, all else unchanged), then martensite IoU rises by about 0.006 (to \u22650.808), because under the fixed 8-minute cosine budget the baseline is probably not converged. A larger step size should get further along the loss curve in the same time and sharpen phase-edge placement. That should show up as boundary_err_rate falling below 0.2838, and as less under-prediction in high-martensite fields.", "status": "ok", "iou_martensite": 0.8053567251321321, "frac_mae_pp": 1.3189544247696687, "decision": "revert", "verdict": "confirmed"}, {"try": 3, "change": {"augment": "flips+brightness"}, "hypothesis": "If brightness augmentation is added to flips (U-Net/ResNet-34, lr 3e-4, all else as B0), then martensite IoU rises by about 0.005 (to \u22650.808), because SEM fields vary in brightness and contrast, and the model presumably separates the phases partly by absolute gray level. That would explain the poor fields (field 85 at IoU 0.64) and the fraction bias that depends on how much martensite a field has. Training on fields with randomised intensity should push the model toward morphology cues (martensite islands, their relief and edges) that hold up across contrast. Interior errors on outlier fields should drop, and frac_mae_pp should fall too.", "status": "ok", "iou_martensite": 0.80380694538701, "frac_mae_pp": 1.665850452164074, "decision": "revert", "verdict": "inconclusive"}]
Analysis of the last try: {"observations": ["Martensite IoU 0.8033 (B0 reference) -> about 0.8038 (delta +0.0005, seed band 0.0020). This is no measurable effect, and far below the +0.005 keep threshold. The card predicted +0.005.", "The card's falsification rule was met: IoU came in below the 0.8053 threshold it names. That threshold is the value from try 2, not B0, so the rule as written is internally inconsistent. Either way the prediction failed.", "Fraction accuracy did not change: frac_mae_pp +0.25 pp (band 0.40), frac_err_pp -0.0005. The signed bias is still about 0 overall, so the mean error is unchanged.", "Boundary and interior errors did not move: boundary_err_rate +0.0007 (band 0.0041), interior_err_rate -0.0003 (band 0.0003, borderline). Boundary errors remain about 29% of the error band, which is the same as before.", "Small regions: small_regions_missed +2.3 (band 1.15), so more small true martensite regions are under-covered. False_regions +18.3 (band 12.9), so more spurious martensite blobs. Both move in the wrong direction, though the false-region change is within noise.", "Signed fraction error by true-fraction tercile: low +0.92 pp, mid +0.85 pp, high -2.21 pp. Compared with try 2 (high -1.34 pp), the high-martensite under-prediction is larger here. Brightness augmentation did not reduce the fraction bias in high-martensite fields.", "Worst field 85: IoU 0.666 (true 30.2%, predicted 31.7%). This is near the 0.643 seen in try 2, so the contrast-outlier explanation for this field is not supported. Field 85 is over-predicted, not under-predicted.", "Decision: revert, as the code computed (IoU gain below 0.005 threshold). Nothing in this try moved the primary metric or the fraction error beyond noise."], "candidate_causes": ["Brightness/contrast is not the source of the remaining error (favoured): IoU, boundary and fraction metrics all stayed within seed noise, and the worst field did not improve. For: a null result on all primary metrics. Against: a single seed, and a small real gain of about 0.001 cannot be excluded.", "Phase-edge label ambiguity sets a floor on boundary error (plausible): boundary_err_rate stayed at 0.288-0.289 across U-Net++, higher lr, and brightness augmentation. For: three independent changes left the boundary band unchanged. Against: no direct test of label noise yet.", "High-martensite under-prediction is a recall/class-balance effect (plausible, not yet tested): the high tercile bias is -1.34 pp (lr 1e-3) and -2.21 pp here, and the low/mid fields lean the other way. For: the bias follows field martensite fraction. Against: the B0 tercile bias is not reported, so the size of this trend relative to baseline is unknown."], "next_question": "With one try left, does martensite_weight 2 (lr 3e-4, otherwise B0) reduce the high-fraction under-prediction (high tercile, currently -2.2 pp) and raise martensite IoU by at least 0.005, while keeping frac_mae_pp under about 1.8 pp and small_regions_missed from getting worse? If it does not, keep B0 as the final configuration."}

Plan the next try and submit it with submit_card.
