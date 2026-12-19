# Packet hub-B2 try 3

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

Track B2. Tries left: 2.
Current best configuration (the next try changes this): {"arch": "unet", "encoder": "resnet34", "loss": "focal+dice", "martensite_weight": 1, "augment": "flips", "crop": 512, "lr": 0.0003, "postprocess": "none"}
Its validation scores (the reference for the keep rule): {"iou_martensite": 0.8128, "frac_mae_pp": 1.4965, "recall_martensite": 0.9028, "boundary_err_rate": 0.2865, "small_regions_missed": 80}
Seed noise band (2 x B0 std) per score: {"iou_martensite": 0.002, "iou_ferrite": 0.0011, "miou": 0.0015, "precision_martensite": 0.0035, "recall_martensite": 0.0026, "frac_err_pp": 0.184, "frac_mae_pp": 0.403, "boundary_err_rate": 0.0041, "boundary_share_of_errors": 0.0011, "false_regions": 12.8582, "frac_err_pp_ferrite": 0.184, "frac_mae_pp_ferrite": 0.403, "interior_err_rate": 0.0003, "precision_ferrite": 0.001, "recall_ferrite": 0.0017, "small_regions": 0.0, "small_regions_missed": 1.1547}
Logbook so far: [{"try": 1, "change": {"arch": "unetplusplus"}, "hypothesis": "If the decoder is switched from U-Net to U-Net++ (same ResNet-34 encoder), then martensite IoU rises by about 0.006 over 0.803, because the nested, dense skip connections fuse high-resolution encoder features at several decoder depths. That should sharpen the ferrite\u2013martensite boundary, where B0 has a high boundary error rate (0.288), and help find small martensite islands (85.7 missed).", "status": "ok", "iou_martensite": 0.8033103260101873, "frac_mae_pp": 1.2520316486510379, "decision": "revert", "verdict": "inconclusive"}, {"try": 2, "change": {"loss": "focal+dice"}, "hypothesis": "If the loss is changed from ce+dice to focal+dice (U-Net, ResNet-34, everything else as in B0), then boundary_err_rate falls from 0.288 by about 0.008, and martensite IoU rises by about 0.003\u20130.005. The reason is that focal loss down-weights the many easy interior pixels and puts more gradient on the uncertain pixels. Our analysis shows those lie mostly in the 2 px ferrite\u2013martensite boundary band, which holds most of the remaining error. Changing the decoder (try 1) left this band unchanged.", "status": "ok", "iou_martensite": 0.8128201962655939, "frac_mae_pp": 1.4964798141927331, "decision": "keep", "verdict": "inconclusive"}]
Analysis of the last try: {"observations": ["The keep is real, but the reason given for it is wrong. Martensite IoU rose by +0.0095, almost 5x the noise band of 0.002 and about twice the predicted +0.003\u20130.005. Ferrite IoU rose by +0.0035 (band 0.0011) and mIoU by +0.0065 (band 0.0015). All three are outside seed noise.", "The boundary prediction failed. boundary_err_rate fell by only 0.0014, inside the 0.0041 band and well short of the predicted 0.008. The verdict is inconclusive, so the boundary part of the hypothesis is not supported.", "The gain came from the interior. interior_err_rate fell by 0.0031, about 10x its band of 0.0003. boundary_share_of_errors rose by 0.028 (band 0.0011), which follows from interior errors being removed while boundary errors stayed. Focal loss fixed the 'easy-looking' interior mistakes, not the edge band.", "The gain is in recall, not precision. Martensite recall rose by +0.0126 (band 0.0026), while precision changed by \u22120.0009 (inside its 0.0035 band). Ferrite precision rose by +0.0048 and ferrite recall fell by \u22120.001. The model now labels more pixels as martensite, and most of the newly labelled pixels are correct.", "Small islands improved. small_regions_missed fell by 5.7 (band 1.15), the clearest object-level gain so far. false_regions fell by 12.7, just inside its 12.86 band, so there is no measurable increase in spurious blobs.", "Fraction bias shifted upward. Signed frac_err_pp rose by +0.43 pp (band 0.18), from about \u22120.05 to about +0.38 pp, so the model now over-predicts martensite. frac_mae_pp rose by only +0.08 pp (band 0.40), so the absolute error is unchanged. By field group, the signed error is now +0.58 pp (low), +1.22 pp (mid) and \u22120.92 pp (high). Try 1 (U-Net++) gave +0.70 / +0.49 / \u22121.53. The pull towards the mean in high-martensite fields is smaller, but mid fields now over-predict more.", "The worst field changed character. Field 85 reached IoU 0.694, against 0.658 in try 1 (U-Net++). Its fraction is now 0.336 against a true 0.302, which is +3.4 pp too much martensite, where try 1's 0.308 was nearly exact. Fields 76 and 87 still have nearly exact fractions with IoU around 0.72\u20130.77, so their errors are about shape and boundary position, not bias.", "Caveat: this is a single seed compared with the B0 mean over 3 seeds. The IoU gain is about 5x the band, so it is unlikely to be pure chance. The exact size of the effect is still uncertain."], "candidate_causes": ["1. Focal loss reweights hard interior pixels, such as faint or low-contrast martensite islands and small regions, and these are what improved. For: interior_err_rate \u22120.0031 (10x band), small_regions_missed \u22125.7, recall +0.0126 while precision held. Against: we cannot tell this apart from cause 2 without per-region analysis.", "2. Focal+dice shifts the decision threshold towards martensite, the minority class, much like a mild class weight. For: signed fraction error +0.43 pp (outside band), higher recall with flat precision, field 85 over-predicted by 3.4 pp, mid fields at +1.22 pp. Against: a pure shift should lower martensite precision, which did not happen (\u22120.0009, inside noise). False regions also did not rise.", "3. The boundary band is a floor set by the labels or the image. For: neither the decoder change (try 1, +0.0009) nor the loss change (\u22120.0014) moved boundary_err_rate outside noise, although both moved other scores. Against: only two kinds of change have been tested, and input scale or resolution has not been tried.", "4. Seed luck. Against: an effect of about 5x the band on IoU and about 10x on interior error is unlikely to be chance alone. A seed rerun of the final configuration (section 7) will confirm it."], "next_question": "Starting from the kept focal+dice configuration, does a change of input scale (crop 256 with flips+brightness+scale augmentation) move boundary_err_rate outside its 0.0041 band without making the new +0.4 pp over-prediction worse? If the boundary still does not move after decoder, loss and scale changes, should we treat the about 0.29 boundary error as a floor set by the labels and use the last try on the fraction bias instead?"}

Plan the next try and submit it with submit_card.
