# v3 packet replay: result against the fixed criterion

Criterion (from `README.md`, not changed): at least 3 of 8 cards differ from the v1.2 blind card, and at least one card cites a method paper outside the 4 papers v1.2 kept rereading (W4392600809, W4388858758, W3156693589, W3162292071).

Compared: `../blind/hub-*.md` (v1.2, one card each) with `hub-*.card.md` here (v3, 2 or 3 cards each, `run_first` counted). "Differs" means the set of settings and values of the v3 `run_first` card is not the same as the v1.2 card's.

## 1. Card changes per packet

| packet | v1.2 blind card | v3 run_first card | other v3 cards | differs |
|---|---|---|---|---|
| B2 try 1 | arch=unetplusplus | augment=flips+brightness+scale, arch=unetplusplus | augment=flips+brightness+scale; loss=focal+dice | yes |
| B2 try 2 | loss=focal+dice | augment=flips+brightness+scale | loss=focal+dice; crop=256 | yes |
| B2 try 3 | augment=flips+brightness | augment=flips+brightness | crop=256, augment=flips+brightness+scale | no |
| B2 try 4 | augment=flips+brightness+scale | lr=0.0001 | augment=flips+brightness+scale; crop=256 | yes |
| B3 try 1 | augment=flips+brightness | augment=flips+brightness+scale, crop=256 | augment=flips+brightness+scale; arch=unetplusplus | yes |
| B3 try 2 | augment=flips+brightness | augment=flips+brightness+scale | arch=unetplusplus, encoder=resnet18; crop=256 | yes |
| B3 try 3 | augment=flips+brightness | crop=256, augment=flips+brightness+scale | loss=focal+dice; encoder=efficientnet-b0 | yes |
| B3 try 4 | arch=unetplusplus, lr=0.001 | arch=unetplusplus, lr=0.001 | martensite_weight=2; crop=256 | no |

Notes: in B2 try 2 the v1.2 card (focal+dice) is still in the v3 set, as card 1. In B2 try 4 the v1.2 card is the v3 card 1. In B3 try 1 to 3 the v1.2 cards picked brightness alone three times in a row; v3 never picks brightness alone in B3.

## 2. Count

6 of 8 run_first cards differ from the v1.2 blind card (B2 t1, t2, t4; B3 t1, t2, t3). 2 are the same (B2 t3, B3 t4).

## 3. Papers named in each v3 answer

The blind v3 agents had no literature tool. Every evidence item in the v3 answers quotes a passage that was in the packet notes, and all of those come from the 4 old papers. Every paper outside the 4 is named from the agent's own memory in `own_reasoning` or `outside_menu`. None of them was read in this replay, and no passage, page or number from them was checked. `literature_wanted` holds only kinds of paper in all 8 answers (method words and search phrases, no identifiable paper).

| answer | old papers (4) | identifiable method paper outside the 4, named from memory (as written) | kinds of paper only |
|---|---|---|---|
| B2 try 1 | none | Zhou et al. 2018, "UNet++: A Nested U-Net Architecture for Medical Image Segmentation"; Lin et al. 2017, "Focal Loss for Dense Object Detection" | 3 literature_wanted items |
| B2 try 2 | W3156693589/P29 (evidence) | Shorten and Khoshgoftaar 2019, "A survey on image data augmentation for deep learning"; Buslaev et al. 2020, "Albumentations"; Lin et al. 2017, "Focal Loss for Dense Object Detection"; "the original U-Net paper" (outside_menu, named by description only) | 3 literature_wanted items, incl. "loss functions for medical image segmentation" benchmarks |
| B2 try 3 | W4388858758/P32 (evidence) | none | 3 literature_wanted items; CLAHE named as a method, not a paper |
| B2 try 4 | W3156693589/P48 (evidence) | Loshchilov and Hutter 2019, "Decoupled Weight Decay Regularization" | 3 literature_wanted items; SWA and discriminative learning rates as method words |
| B3 try 1 | none | "U-Net: Convolutional Networks for Biomedical Image Segmentation" (Ronneberger, 2015); "UNet++: A Nested U-Net Architecture for Medical Image Segmentation" (Zhou, 2018); both marked "named from memory" by the agent | 3 literature_wanted items |
| B3 try 2 | W4388858758/P33 (evidence); W3156693589 again, named from memory as Durmaz et al. 2021, "A deep learning approach for complex microstructure inference" | Shorten and Khoshgoftaar 2019, "A survey on image data augmentation for deep learning" | 3 literature_wanted items. The quote from W4388858758/P33 lists UNet++ [28], Unet3+ [32], R2Unet [33]; those are the old paper's references, not the agent's citations |
| B3 try 3 | none | nnU-Net (Isensee et al., 2021, Nature Methods); Albumentations (Buslaev et al., 2020); Shorten and Khoshgoftaar (2019); Lin et al., 2017, "Focal Loss for Dense Object Detection"; Boundary loss (Kervadec et al., 2019); EfficientNet (Tan and Le, 2019) | 3 literature_wanted items |
| B3 try 4 | none | Zhou et al. 2018, "UNet++: A Nested U-Net Architecture for Medical Image Segmentation" | 3 literature_wanted items |

Distinct identifiable papers outside the 4: UNet++ (Zhou 2018), Focal Loss (Lin 2017), U-Net (Ronneberger 2015), augmentation survey (Shorten and Khoshgoftaar 2019), Albumentations (Buslaev 2020), AdamW (Loshchilov and Hutter 2019), nnU-Net (Isensee 2021), Boundary loss (Kervadec 2019), EfficientNet (Tan and Le 2019). 9 papers. 7 of 8 answers name at least one (all except B2 try 3), and in each of those 7 the run_first card names at least one.

Do I count these as "cites a method paper"? Only under the loose reading. They are real, identifiable method papers, and `README.md` says papers named from own knowledge are counted. But none was read, none sits in an evidence item, and the agents themselves say they take "only the direction, not the size" from them. Under a strict reading, where "cites" means an evidence item with a passage from a read paper, no v3 card cites a paper outside the 4. All 4 v3 evidence items quote W3156693589 or W4388858758.

A caveat on the baseline: the v1.2 blind agents had a literature tool (their files log calls), and 5 of the 8 v1.2 cards already have evidence from a paper outside the 4 (W4389057038 in B2 t2, B2 t4, B3 t1, B3 t3; W2996290406, the UNet++ paper, in B3 t4). So the literature half does not compare like with like: the v1.2 blind cards read papers, the v3 cards could only name them.

## 4. Verdict by the fixed criterion

| half | reading | result |
|---|---|---|
| 1: at least 3 of 8 cards differ | (one reading) | PASS (6 of 8) |
| 2: at least one card cites a method paper outside the 4 | strict: a read passage in an evidence item | FAIL (0 cards) |
| 2 | loose: an identifiable method paper named anywhere, as `README.md` allows | PASS (7 of 8 answers) |
| overall | strict | FAIL |
| overall | loose | PASS |

The second half depends on how "cites" is read. Under the strict reading, this replay cannot pass the second half at all, because the agents had no literature tool. That is a limit of the replay set-up, not a finding about v3. Under the loose reading it passes, but only on papers named from memory, which were not checked.

## 5. What changed in the cards' character

- Several settings per card: 4 of 8 v3 run_first cards change 2 settings (B2 t1, B3 t1, B3 t3, B3 t4), against 1 of 8 v1.2 cards (B3 t4). Over all 23 v3 cards, 6 change 2 settings, and all 6 fill `interactions`; the other 17 have `interactions` null.
- Predicted gain: all 23 v3 cards give `expected_iou_gain`. 6 of 8 run_first cards predict at or above the 0.005 keep threshold (0.005 or 0.006); 2 (B2 t4, B3 t4) predict 0.004 and say plainly it is below the threshold. 17 of 23 cards predict below 0.005 and are labelled as learning cards, not keep cards.
- Ideas outside the menu: 22 of 23 cards list at least one (47 items in total), mostly test-time augmentation, boundary-weighted or boundary loss, elastic deformation, histogram normalisation, lr warm-up and extra seeds. Evidence fell: 4 of 23 v3 cards carry an evidence item (all from the old papers), against 8 of 8 v1.2 cards.
