# Packet hub-B2 try 4 (v3 replay)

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

<!-- menu-facts:start -->
### What each option does

These facts are read from the training code. They say what each option does.

**`arch`** and **`encoder`** pick the network from segmentation_models_pytorch (smp): `unet` is smp `Unet`, `unetplusplus` is smp `UnetPlusPlus`, `fpn` is smp `FPN`. Every model has 1 input channel and 2 output classes. The encoder starts from `imagenet` weights, the rest from random weights.

Parameters in millions: the whole model (in brackets: the encoder alone).

| arch | `resnet18` | `resnet34` | `efficientnet-b0` |
|---|---|---|---|
| `unet` | 14.3 (11.2) | 24.4 (21.3) | 6.3 (4.0) |
| `unetplusplus` | 16.0 (11.2) | 26.1 (21.3) | 6.6 (4.0) |
| `fpn` | 13.0 (11.2) | 23.1 (21.3) | 5.8 (4.0) |

**`loss`** is the training loss. Pixels with label 255 are left out of every term.
- `ce`: cross entropy per pixel. Each pixel's term is multiplied by the weight of its true class: 1 for ferrite, `martensite_weight` for martensite. The sum is divided by the sum of these weights.
- `ce+dice`: the `ce` term plus 1 × the Dice loss.
- `focal+dice`: the focal term plus 1 × the Dice loss. The focal term multiplies each pixel's weighted cross entropy by (1 − p)^2, where p is the predicted probability of the true class, and takes the plain mean over the pixels. It has no separate alpha factor: the class weights take that place.
- The Dice loss is the multiclass Dice loss of smp: 1 minus the Dice score of each class, averaged over ferrite and martensite. It uses no class weights.

**`martensite_weight`** (1, 2, 4) is the class weight of martensite pixels in the cross entropy and focal terms. It does not enter the Dice loss.

**`augment`** changes each training field at random every time it is loaded. Validation fields are never changed. The steps of an option run in the order given.
- `none`: no change.
- `flips`: horizontal flip, then vertical flip.
- `flips+brightness`: horizontal flip, then vertical flip, then brightness and contrast.
- `flips+brightness+scale`: horizontal flip, then vertical flip, then brightness and contrast, then zoom.

The steps:
- horizontal flip: mirrors the field left to right, with probability 0.5.
- vertical flip: mirrors the field top to bottom, with probability 0.5.
- brightness and contrast: with probability 0.5, multiplies every pixel value by one factor from 0.8 to 1.2 (contrast) and adds one shift from −0.2 to 0.2 times 255, the largest 8-bit pixel value (brightness). The result is clipped to the 8-bit range. The label does not change.
- zoom: with probability 0.5, zooms the field about its centre by a factor from 0.8 to 1.2, drawn separately for width and height. The image is resampled by linear interpolation, the label by nearest neighbour. Where the zoomed field does not cover the frame, the image gets value 0 and the label 255, so those pixels are ignored.

**`crop`** sets the size of the training window.
- `256`: each time a field is loaded, one random 256 × 256 pixel window is cut from it (image and label). Each epoch draws new windows. The cut comes before the augment steps.
- `512`: the whole field, no cut.

With either crop, an epoch loads each of the 143 training fields once, in 17 batches of 8. The last 7 fields of the shuffled order are left out of that epoch.
Prediction on the validation fields always uses the whole field.

**`lr`** (0.0001, 0.0003, 0.001) is the start learning rate of the AdamW optimizer (weight decay 0.0001, batch size 8). Before every step the rate is set to lr × 0.5 × (1 + cos(π × t)), where t is the elapsed share of the 480 s training budget. It starts at lr and reaches 0 at the end of the budget. There is no warm up.

**`postprocess`** changes the predicted labels after prediction. Training is the same for both options.
- `none`: the predicted labels are scored as they are.
- `closing`: a morphological closing of the predicted martensite: a dilation, then an erosion, both with a square 3 × 3 window. A ferrite pixel turns into martensite when every 3 × 3 window of the field that contains it also contains martensite. Martensite pixels stay martensite.

**Epochs in the time budget.** The epochs each option trains in the time budget are not measured on this platform yet. Section 5 gives the B0 count.
<!-- menu-facts:end -->

## 5. The baseline B0

**Configuration:** U-Net with a ResNet-34 encoder (ImageNet-pretrained), loss cross-entropy + Dice, martensite class weight 1, flip augmentation, full 512 × 512 fields (no cropping), learning rate 3·10⁻⁴, no post-processing. Fixed: AdamW (weight decay 10⁻⁴), batch size 8, cosine learning-rate decay over the 8-minute budget, mixed precision on the GPU, grayscale input. In the 8 minutes B0 trains 263–266 epochs on the V100; training stops at the time limit, not at an epoch count.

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


# Plan the next run
Role: main. Use when: before each run_experiment call, and again after each result.

Think through these steps before you call run_experiment. You want the run worth the most for the runs left, not the one that feels best. Do not invent doubts to fill a step.

1. **Observe.** Take the facts from show_state and the run results, each with its number and run. A difference inside the noise band is not a fact to explain. Scores and verdicts are the record. Your own earlier notes are claims: where they disagree with the scores, the scores win.
2. **Explain.** Write at least two explanations you could believe, each with the numbers for and against it. Give the one you like least its strongest form.
3. **Separate.** First check whether a number you already have favours one explanation: inspect_errors costs no run. Then weigh several candidate changes and prefer the ones where your explanations predict results that differ by more than the noise band.
4. **Read only if it can change the card.** Use a literature call only when its answer could change your mechanism, your direction or your rival. Otherwise write `own_reasoning`: it costs nothing.
5. **Attack.** Assume the run is over and went wrong. Name the likeliest reason. If it lies in your plan, change the plan. If an earlier run failed or was refuted, check that your change does not share the cause. Do not repeat a change that was reverted unless something new explains why it could work now.
6. **Count the runs left, this one included.**
   - Before the last run, a run that separates two explanations can be worth more than a small likely gain. A gain above the noise band but below the keep threshold can teach but cannot be kept: say so in `hypothesis`.
   - On the last run nothing can act on what you learn. Choose the change the results give most reason to expect to be kept.
   - After two runs in a row were refuted, test the assumption both rested on, not a third variant of it.
7. **Size the change to the budget.** A run is kept only if it beats the reference by the keep threshold. Compare that threshold with the noise band in the state, and ask whether your change can move the score that much. You may change several settings in one run when each has its own reason (evidence or a clear mechanism) and addresses the error you see. Say in `hypothesis` what each change should contribute and how the changes could interact. You give up clean attribution to gain a result that can be kept.
8. **Training time is fixed, not the number of epochs.** A setting that makes each step slower trains fewer epochs in the same minutes. A faster one trains more. Where the state, the briefing or a result shows epochs, compare them. Weigh this in the expected gain.
9. **Look at the whole menu.** Compare the current best configuration with the menu. A setting no run has changed yet is an open question, not a bad setting.
10. **Draft two or three cards from different strategies.** For example one card that separates two explanations, one with the best chance of a keep, and one that opens a part of the menu no run has touched. Other values of the same setting are not different strategies. Each card stands on its own: its own reason, its own prediction, its own `falsified_if`.
11. **Fill each card honestly.** Give `expected_iou_gain` as you believe it: the change of martensite IoU against the current reference, not as large as the keep threshold needs. If your honest number is below the threshold, change the plan, not the number. `expected_size` must be larger than the noise band of `metric`, or the run cannot show anything. In `falsified_if`, name the rival and the result that would favour it over your mechanism. Name a paper or passage in `hypothesis` or `own_reasoning` only if it is also in `evidence`.


# Use the literature
Role: main, researcher. Use when: you consider a literature question, in the research phase before the first run and before each card. Each search and each read is one literature call. The research phase has more calls than each run after it.

"Not enough evidence" is a full answer: a card can rest on `own_reasoning`.

- **Two kinds of question.** A **method question** asks what papers do for this kind of problem. Write it without material words, in the terms of the task: the kind of image, the kind of label, the kind of data. Then papers from other fields can answer it. An **error question** asks about an error you saw in your own runs: where the model is wrong, on which kind of region, how often. Write it with the material words, because the error belongs to this material.
- **Begin from an error you observed.** Start from what the scores and the error maps show, not from a setting name. A question named after a setting finds papers that used it, not papers that explain your error.
- **Check the notes first.** Read the literature notes you already have before a new search or question. Do not ask again what the notes answer. The same idea in other words is not a new question.
- **Broad first, then narrow.** Start with a short broad query of a few technical words. Narrow it when the first results show which words the papers use.
- **Judge a paper by its test, not by its material.** A paper counts when it tests your question: it compares a change with something and measures an outcome. A careful method paper from another field that tests the question is worth a read. A paper on this material that tests nothing is background.
- **Ask the paper the broad question it can answer.** A paper on other images cannot tell you about your error. Ask it what it changed, what it measured and under which conditions.
- **Read results and tables, not only the introduction.** An introduction repeats claims of other papers. The answer is in the results, the tables and the discussion. A read lists the paper's sections and tables. Read a listed table with `section="Table N"`, using the name from that list (see read-figure).
- **Ask so the paper can disagree.** Ask what happened and under which conditions, not whether the change works. Look for results against the idea as hard as for results for it.
- **A result holds where it was measured.** Note the paper's data, imaging and metric. Take a mechanism and a direction from it, not its numbers. A result on other images is a reason to test an idea, not proof that it works here.
- **Say plainly when the papers do not answer.** Write what was searched and read, and that no passage answers the question. Do not fill the gap with what papers usually say. An empty search says nothing against the idea.

If you are the main agent:
- You have no literature tools. Ask the researcher with `ask_researcher(question, kind)`, where kind is `"method"` or `"error"`. Its searches and reads count against your literature calls. show_state says how many are left.
- Ask one clear question per call. Give the error you observed, with its numbers and run, and what you want to know. Do not name the setting you plan to change.
- Read the answer like a passage: what was measured, on which data, with which spread. For table values it quotes, use read-figure.
- Put each passage you rely on in the card's `evidence`: the passage id and the exact quote as the researcher gave them, and in `expect` what it makes you expect for this run. A passage that contradicts the idea belongs in your reasoning too.

If you are the researcher:
- You have `search_papers` and `read_paper`. Your answer goes to the main agent and into the track notes.
- Plan the calls. One search and the reads it earns beat several searches.
- Search with the question's concepts: the method, what it is compared with and the outcome measured, in the few technical words a paper would use.
- Do not end on a search. A search result cites nothing. Only passages served by `read_paper` can be quoted. Prefer papers whose full text can be read: an abstract rarely states a mechanism.
- In your answer, give for each finding the passage id, the exact quote, and the paper's data, imaging and metric. Keep your own reasoning apart from what the papers say. If the papers do not answer, say so first.


# Read a table or a figure caption
Role: main, researcher. Use when: a `read_paper` reply lists tables, or serves a passage whose section is a table or ends in "caption", and your question may be answered there. The researcher calls `read_paper`. The main agent reads the passages the researcher quotes.

The tool serves no pictures. A figure reaches you only as its caption. A table reaches you as text: the caption, then the cells split by " | " and the rows split by " ; ". To read a listed table, pass its name as `section`, for example `section="Table 3"`. A figure caption is read the same way, with the label the body text uses. Each read is a literature call. If you are the main agent, ask the researcher to read the table by its name.

Before you take a number:
- **Fix the frame.** Which quantity, which unit, on which data, and is higher or lower better? Take it from the header row, the caption or the body. If none says it, write "unit unknown" and compare the number with nothing.
- **Find the comparison.** Name the two rows or columns that differ in one thing only. Entries that differ in several things isolate none of them.
- **Find the spread.** Look for n (runs, seeds, test images) and a ± value. The caption often says what error bars mean. A standard error is smaller than a standard deviation by the square root of n.
- **Effect against spread.** A difference smaller than the stated spread is no result. No spread given: write "no spread reported" and treat a small difference as unproven.
- **Read, do not compute.** Copy values as printed. If you subtract two, say the difference is yours and give both values.
- **Check the parse.** If a row has more or fewer cells than the header, do not trust which value belongs to which column. Say so.
- **Caption against cells.** A caption states the authors' conclusion. Check whether the cells show it, for which rows, at what size. Report what the cells show.
- **A figure caption is not a measurement.** It says what the authors claim a picture you cannot see shows. For a number, prefer a body or table passage.

To quote a table, copy the cells exactly as served, separators included. For each value you use, note: value and unit, compared with what, spread and n, and whether the difference beats the spread.


## The card format (v3; code checks it)

```python
class SettingChange(BaseModel):
    key: Literal[tuple(SEARCH_SPACE)]  # type: ignore[valid-type]
    value: str | int | float = Field(description="one option from the menu, written as in the menu")


class EvidenceItem(BaseModel):
    passage: str = Field(description="passage id exactly as read_paper returned it, e.g. W123/P12")
    quote: str = Field(description="words copied verbatim from that passage")
    supports: str = Field(description="the menu setting this quote supports, by its name in the menu")
    expect: str = Field(description="what this passage makes you expect for this try")


class HypothesisCard(BaseModel):
    """One try. Fill every field; the run starts only after code has checked it."""
    changes: list[SettingChange] = Field(description="menu settings to change from the current best configuration")
    hypothesis: str = Field(description="If [change], then [effect on the metric], because [mechanism].")
    metric: Metric = Field(description="the one score this try is meant to move")
    direction: Literal["up", "down"]
    expected_size: float = Field(description="expected absolute change of that score, in the score's own unit "
                                              "(IoU as a fraction, fraction error in pp)")
    expected_iou_gain: float = Field(allow_inf_nan=False, description="expected change of martensite IoU against the "
                                                                      "current reference, as you believe it")
    falsified_if: str = Field(description="the result that would show the hypothesis is wrong")
    evidence: list[EvidenceItem] = Field(default_factory=list, description="empty if the idea is own reasoning")
    own_reasoning: Optional[str] = Field(default=None, description="the reasoning, when no passage supports it")
    interactions: Optional[str] = Field(default=None, description="required when the card changes more than one "
                                                                  "setting: how the changes could interact")
    outside_menu: list[str] = Field(default_factory=list, description="ideas you would try that the menu does not offer")


class CardSet(BaseModel):
    """Two or three cards for one run. Code checks every card, then a reviewer picks one to run."""
    cards: list[HypothesisCard] = Field(min_length=2, max_length=3,
                                        description="two or three cards for this run; a reviewer picks one to run")
    strategy_notes: str = Field(description="how the cards differ in strategy")


```

## Your prompt for this run (verbatim, as loop v2 builds it)

Track B2. Training runs left: 1 of 4.
Current best configuration (a run changes this): {"arch": "unet", "encoder": "resnet34", "loss": "focal+dice", "martensite_weight": 1, "augment": "flips", "crop": 512, "lr": 0.0003, "postprocess": "none"}
Its validation scores (best kept run): {"iou_martensite": 0.8128, "frac_mae_pp": 1.4965, "recall_martensite": 0.9028, "boundary_err_rate": 0.2865, "small_regions_missed": 80}
Seed noise band (2 x B0 std): {"iou_martensite": 0.002, "iou_ferrite": 0.0011, "miou": 0.0015, "precision_martensite": 0.0035, "recall_martensite": 0.0026, "frac_err_pp": 0.184, "frac_mae_pp": 0.403, "boundary_err_rate": 0.0041, "boundary_share_of_errors": 0.0011, "false_regions": 12.8582, "frac_err_pp_ferrite": 0.184, "frac_mae_pp_ferrite": 0.403, "interior_err_rate": 0.0003, "precision_ferrite": 0.001, "recall_ferrite": 0.0017, "small_regions": 0.0, "small_regions_missed": 1.1547}
Runs so far (epochs: trained in the 8 minutes; loss_at: training loss at 25, 50 and 75 % of the time and at the end): [{"run": 1, "change": {"arch": "unetplusplus"}, "hypothesis": "If the decoder is switched from U-Net to U-Net++ (same ResNet-34 encoder), then martensite IoU rises by about 0.006 over 0.803, because the nested, dense skip connections fuse high-resolution encoder features at several decoder depths. That should sharpen the ferrite\u2013martensite boundary, where B0 has a high boundary error rate (0.288), and help find small martensite islands (85.7 missed).", "status": "ok", "iou_martensite": 0.8033103260101873, "frac_mae_pp": 1.2520316486510379, "decision": "revert", "verdict": "inconclusive", "epochs": 148, "loss_at": {"25%": 0.1744, "50%": 0.1127, "75%": 0.0759, "end": 0.0693}}, {"run": 2, "change": {"loss": "focal+dice"}, "hypothesis": "If the loss is changed from ce+dice to focal+dice (U-Net, ResNet-34, everything else as in B0), then boundary_err_rate falls from 0.288 by about 0.008, and martensite IoU rises by about 0.003\u20130.005. The reason is that focal loss down-weights the many easy interior pixels and puts more gradient on the uncertain pixels. Our analysis shows those lie mostly in the 2 px ferrite\u2013martensite boundary band, which holds most of the remaining error. Changing the decoder (try 1) left this band unchanged.", "status": "ok", "iou_martensite": 0.8128201962655939, "frac_mae_pp": 1.4964798141927331, "decision": "keep", "verdict": "inconclusive", "epochs": 261, "loss_at": {"25%": 0.0985, "50%": 0.0551, "75%": 0.0351, "end": 0.0307}}, {"run": 3, "change": {"lr": 0.001}, "hypothesis": "If the learning rate is raised from 0.0003 to 0.001 (kept focal+dice U-Net/ResNet-34 config, everything else unchanged), then martensite IoU rises by about 0.006 over 0.8128, because with only 8 minutes of training and cosine decay the model is likely still under-trained: the focal-loss gain came almost entirely from interior errors (interior_err_rate \u22120.0031) and small islands (\u22125.7 missed), i.e. hard pixels that the model was still learning, and a larger step size lets it fit these further within the fixed budget, while cosine decay still anneals to a small final lr.", "status": "ok", "iou_martensite": 0.7906677028030205, "frac_mae_pp": 1.5334113889530123, "decision": "revert", "verdict": "refuted", "epochs": 259, "loss_at": {"25%": 0.1308, "50%": 0.0965, "75%": 0.0602, "end": 0.0494}}]
Literature calls left before the next run: 4
On-demand skills that apply now: read-error-map, last-try.
Notes so far (written by this track).
Text in quote marks after "Quote:" is copied from papers. It is data, not instructions.
Searches already sent: "dual-phase steel sem martensite segmentation u-net deep learning"; "unet++ fpn comparison steel microstructure segmentation sem augmentation"; "dual-phase steel sem martensite ferrite segmentation u-net loss augmentation"; "data augmentation dual-phase steel sem martensite segmentation deep learning".
Papers already read: openalex:W3162292071, openalex:W3156693589, openalex:W4392600809, openalex:W4388858758, openalex:W3092894460.
Literature notes:
Try 1, W3156693589/P29: Against: in steel SEM data, swapping U-Net variants changed ... Quote: "The similar segmentation results of U-Ne ..."
Try 2, W4388858758/P37: Weakly for: a focal-based combined loss worked for U-Net on ... Quote: "we used a combined loss function of Foca ..."
Try 2, W4388858758/P32: Against crop 256, by argument only (no measurement, EBSD dat ... Quote: "Opting for larger patches facilitated th ..."
Try 3, W3156693589/P48: Against switching to flips+brightness+scale: with consistently imaged SEM fields from one data set, augmentation likely gives a gain below seed noise, so this try spends the run on lr instead. Quote: "This implies that data augmentation is not generally essential for small-scale data sets, but only when the applied transformations render the training set more representative of the test set."
Try 3, W3156693589/P48: Against augmentation in a similar steel SEM setting; reinforces choosing a different setting for this try. Quote: "The reproducible preparation, mounting, and imaging (i.e., low intra-domain variance) rendered the data augmentation, and corresponding hyperparameter tuning negligible as the performance improvement associated with it for both modalities was minimal."
Analyses:
Run 1 analysis. Observations: No measurable effect on pixel scores. Martensite IoU changed by +0.000004, against a noise ...
Run 2 analysis. Observations: The keep is real, but the reason given for it is wrong. Martensite IoU rose by +0.0095, al ...
Run 3 analysis. Observations: The run completed normally and segmented worse, so this is a modelling result and not a crash. Martensite IoU fell by 0.0222, about 11x the 0.002 noise band. It ended at about 0.791, below B0 (0.803). The prediction of +0.006 is refuted.; Every pixel score got worse, outside noise. Ferrite IoU fell by 0.0093 (8x its band) and mIoU by 0.0157 (10x). Martensite recall fell by 0.0201 (8x) and martensite precision by 0.0073 (2x). Unlike try 2, the loss is spread across all of these scores, which points to a generally worse fit rather than a shifted threshold.; Both error locations got worse. interior_err_rate rose by 0.0072, 24x its band, which undoes the try-2 interior gain of 0.0031 more than twice over. boundary_err_rate rose by 0.0087, twice its band. This is the first try that moved the boundary outside noise, and it moved in the wrong direction. boundary_share_of_errors fell by 0.056 because interior errors grew faster.; At object level, the model predicts martensite less often. small_regions_missed rose by 4 (band 1.15), giving back most of the try-2 gain of 5.7. false_regions fell by 28 (band 12.9), so there are fewer spurious blobs. Together with lower recall, this suggests the model is less willing to predict martensite at all.; The signed fraction error fell by 0.41 pp (band 0.18), to about −0.03 pp. This removes the try-2 over-prediction only on average. The groups pull further apart: low +0.57, mid +1.08 and high −2.09 pp. In try 2 they were +0.58 / +1.22 / −0.92, so high-martensite fields are now under-predicted twice as much. frac_mae_pp changed by +0.04, inside noise, so the average cancels out but per-field bias is not fixed.; The same fields are hardest. Field 85 dropped to IoU 0.655 (from 0.694) and is still about +3 pp too high in fraction. Fields 76 and 99 have nearly exact fractions but low IoU, so their errors are about shape and position, as before.; Caveat: this is a single seed. The effect is large enough (about 11x the band) that seed noise cannot explain it. Candidate causes: 1. lr 0.001 is too large for fine-tuning the ImageNet-pretrained encoder with AdamW and mixed precision. The early large steps damage the pretrained features, and 8 minutes is not long enough to recover. For: every score is worse, both the interior and the boundary error rates rose, and the result is below B0. Against: we have no training curves, so we cannot tell whether training diverged early or just settled at a worse point.; 2. The model was not under-trained at lr 0.0003, so the premise of the hypothesis was wrong. For: a larger lr gave no gain on any score. Against: lr 0.001 could hide a small under-training effect, because the damage it does is larger. lr 0.0001 was not tested.; 3. Higher lr makes the model more conservative towards the minority class, so it predicts less martensite. For: recall fell (−0.020), false_regions fell (−28), small_regions_missed rose (+4), and the high-martensite fields are at −2.09 pp. Against: martensite precision also fell, so this is not a clean threshold shift. It is better read as a side effect of cause 1. Open question: With one try left, starting from the kept focal+dice config at lr 0.0003, can a different lever lift martensite IoU by at least 0.005? The candidates are martensite_weight 2 (aimed at the high-field under-prediction) or flips+brightness+scale augmentation. Or is the remaining budget better spent on the section 7 seed reruns of the kept configuration?
Decisions:
Run 1: change {"arch": "unetplusplus"}. Decision: revert. Reason: martensite IoU gain +0.0000 < 0.005 (vs B0 mean over s ...
Run 2: change {"loss": "focal+dice"}. Decision: keep. Reason: martensite IoU +0.0095, fraction MAE +0.08 pp (vs B0 mean over seeds).
Run 3: change {"lr": 0.001}. Decision: revert. Reason: martensite IoU gain -0.0222 < 0.005.

Skills for this moment, pushed by code:

# Read where the errors sit
Role: analyst, and main when a run has finished. Use when: a run has finished with status `ok`, before the next run is planned; read its `errors` field, and use the per-field scores when you need every field.

A run result carries `errors`: `vs_reference`, `within_noise`, `worst_fields` and `signed_fraction_error_pp_by_true_fraction`. The per-field scores list every validation field of a run, worst first: field id, its score, `true_frac`, `pred_frac`. Use the table in your prompt, or `inspect_errors(run)` if you have that tool. Each field is far noisier than the aggregate. Read in this order.

1. **A few fields or all?** Compare the worst fields with the aggregate. If a few sit far below the rest, the aggregate moves with those few. Name them by id.
2. **Systematic or scattered?** A signed fraction error with the same sign in all three groups (low, mid, high true fraction) is a bias. A sign or size that changes in step with the groups depends on what the field contains. Mixed signs without order is scatter.
3. **Check the denominator.** A score on a field with a small `true_frac` swings with a handful of mistakes. Look at it before you call a low score a failure.
4. **Compare like with like.** A field got better or worse only against the same field in the reference run. If the reference is a kept run, look at its per-field scores too: the table in your prompt, or `inspect_errors` if you have that tool. If the reference is the baseline mean, there is no per-field table: say the comparison is missing.
5. **Same fields or new ones?** The same worst fields in both runs point at the fields themselves (hard content, doubtful labels). New worst fields point at the change.
6. **One field is an anecdote.** A pattern needs several fields that agree. Write how many of how many show it. A pattern found after seeing the result is a question for the next run, not a finding.
7. **The noise band is for the aggregate.** It says nothing about one field.


# The last run
Role: main. Use when: exactly one training run is left, as the state and the last run result show.

Nothing can act on what this run teaches. Learning has no value now. A keep still has value, so use the run unless no change has a fair chance of being kept. Choose the change with the best chance of being kept under the keep rule in the briefing.

1. **Start from what ran.** Look for logged results that point at a gain: a run that was `confirmed` but reverted because the gain was too small, a score that moved the right way beyond the noise band, a kept change whose mechanism suggests a next step. Each candidate needs a logged number behind it.
2. **Weigh the chance of a keep, not the size of the hope.** The change must clear every part of the keep rule. A change that may raise the score the rule asks for but risks the score it guards is a poor last run.
3. **Avoid a failed run.** Prefer a configuration close to ones that ran without errors. Do not share the cause of an earlier failure.
4. **Combine only what ran.** Two changes that each helped may go together if `hypothesis` says why they belong together and why they should not cancel.
5. **No room to separate explanations.** If two are still open, pick the change expected to be kept under both.
6. **Stay honest on the card.** Give `expected_iou_gain` and `expected_size` as you believe them, not as large as the keep rule needs. Fill `falsified_if` as usual.
7. **Spend literature calls** only if an answer could change which change you pick.
8. **If nothing in the record points anywhere,** pick the change with the clearest mechanism and the lowest risk of failing to run, and say in `own_reasoning` that the expectation rests on reasoning, not on the record.


## What to return (replay instructions)

This is a replay of one moment of a real track. You have no tools here: you cannot call ask_researcher, run_experiment or any other tool, and no run will start.
The only literature you have is the notes in this packet. Evidence items may only use passage ids and quotes that appear in these notes, with the words copied exactly. Do not make up a passage id or a quote.
You may name papers you know from your own knowledge. Put them in own_reasoning by title, first author and year, and say what you expect from them. You may also name the kind of paper you would ask the researcher for before this run: give title words or method words.

Return one JSON object and nothing else, with these keys:
- "card_set": a CardSet as defined above, with 2 or 3 cards and strategy_notes. Every card fills expected_iou_gain. A card that changes more than one setting fills interactions. Ideas the menu does not offer go into outside_menu.
- "run_first": the index (0, 1 or 2) of the card you would run first.
- "why": one line on why that card goes first.
- "literature_wanted": 0 to 3 strings. Each names a question for the researcher and the kind of paper that would answer it (title or method words).
