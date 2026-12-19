# How we used Valency's Bond

[Valency](https://valency.io) lets an AI assistant search scientific papers through its MCP server, Bond. We used it inside Claude Code during the whole project: we described our problem in plain language, Claude searched with Bond, and we decided what to do with the results. Bond is not part of our code.

**In short:** Bond led us to the kidney network that our final model is built on. It also gave us published values to check our measurements against.

| Question | What Bond found | What we did |
|---|---|---|
| Has anyone done this for lung? | Methods for kidney, none for lung | Started from a kidney network |
| Is our thickness realistic? | Published lung values of 121 to 164 nm | Reported that our 78 nm is lower |
| Is every gap an error or damage? | Healthy lung has natural gaps too | Call them "candidate gaps" |
| What could help on SBF-SEM? | Three approaches that fit our problem | Started testing one, not finished |

## 1. Choosing the model

**Problem.** Only 9 TEM images have an expert mask. That is too few to train a network from scratch.

**What Bond found.** Papers on finding basement membrane in electron micrographs, nearly all for kidney: [random forests](https://pubmed.ncbi.nlm.nih.gov/31019546/), [CoFi](https://arxiv.org/abs/2508.11469), [GBMSeg](https://arxiv.org/abs/2406.16271) and [TEAMKidney](https://pubmed.ncbi.nlm.nih.gov/42039458/). We searched for lung separately, in several wordings, and found no automatic method.

**What we did.** TEAMKidney was the closest match, but its weights were not openly available. Its paper compares itself with an older kidney network, [FPW-DL](https://github.com/najafian-lab/fpw-dl-v1), whose weights are open. We trained FPW-DL further on 6 lung images.

**What it changed.** We trained a standard U-Net, which starts from everyday photos, on the same 6 images. Average on the same 3 test images:

| Starting point | Dice | clDice | Membrane found | Marks that are right |
|---|---|---|---|---|
| Everyday photos (U-Net) | 0.488 | 0.600 | 53% | **72%** |
| **Kidney membrane (FPW-DL)** | **0.645** | **0.771** | **93%** | 69% |

The two networks also differ in design and image resolution, so the starting point may not explain the whole difference. An earlier U-Net of ours scored about the same as the kidney network (Dice 0.650), but it trained on 8 images instead of 6 and treated unmarked areas differently. With 3 test images, only large differences mean something.

## 2. Checking the thickness

**Problem.** We measure a typical thickness of 78 nm. The dataset has no true thickness to compare with.

**What Bond found.** [Weynand et al. (1999)](https://pubmed.ncbi.nlm.nih.gov/9973685/) measured human lungs in electron micrographs. In people without diabetes, the membrane was 121 ± 11 nm under the lung surface cells, 164 ± 14 nm around the capillaries, and 222 ± 23 nm where the two are fused.

**What it changed.** Our value is within the 50 to 150 nm that our microscopist expects in these images, but below these published averages. We do not know why yet. The tissue, the preparation and the way of measuring differ, and some of our values may be too low: 32% of our positions measure under 50 nm. Without this search we would have reported 78 nm with no warning.

We read the abstract of this paper, not the full text.

## 3. Understanding gaps

**Problem.** A gap in the mask can be a missed piece, damage, or normal tissue.

**What Bond found.** [Sirianni et al. (2003)](https://pubmed.ncbi.nlm.nih.gov/14551162/) looked at normal human lung and found at least one gap in the membrane under 54% of the 41 type II cells they examined. [Vaccaro and Brody (1981)](https://pubmed.ncbi.nlm.nih.gov/7198126/) describe similar openings in rat lung.

**What it means for us.** A real gap is not automatically a sign of disease. This supports calling our 87 gaps "candidates" that an expert must look at.

## 4. Looking for a way to handle SBF-SEM

**Problem.** Our model finds none of the membrane in the SBF-SEM test slice.

**What Bond found.**

- [VessShape](https://arxiv.org/abs/2510.27646): train on drawn tubes with random textures, so the network learns shape.
- [Ouyang et al.](https://arxiv.org/abs/2111.12525): randomly change how the training images look.
- [Boschet et al.](https://arxiv.org/abs/2412.02858): make labelled TEM images look like SEM, then train on them.

**What we did.** We chose the third, because it needs no SBF-SEM masks and keeps our test slice untouched. The image conversion has run, but we have not checked the converted images or trained on them. **There is no SBF-SEM result from this yet.**

## Limits

- "None for lung" means that our searches found none. It does not prove that none exists.
- Bond finds papers, not code or weights. We found FPW-DL's weights by reading further from a paper that Bond gave us.
- The thickness comparison and the 2003 gap paper were looked up after the measurements were finished. They helped us interpret the results and did not change the method.
