# The 40 methods we reviewed, and where each fits

_The review was written on 15 Dec 2026, before our experiments (sources opened that day, mostly abstracts). Fit is our judgement at that time._

Forty published ways to score a segmentation without the true answer, in eight families. For each: the paper, how well it fits our three datasets (lamella, 2D FIB-SEM; vesicles, 3D cryo-ET; placenta, 3D X-ray), and the assumption that can break it. The survey was built with web search on 15 Dec; the papers the judge rests on were then checked with Valency MCP. Which of these went into the judge of Grounded was decided by testing: the judge uses image fit on lamellae (it builds on Zhang et al. 2008, below), STAPLE on vesicles, and a vote weighted by image fit on placenta.

## Agreement between candidates

Judge candidates by how they agree. Each method assumes something about how their mistakes relate.

| Method | Paper | Lamella | Vesicles | Placenta | What can break it |
|---|---|---|---|---|---|
| **Rank by agreement with the other candidates.** The candidate that overlaps the others most is assumed best. | [Bouix et al](https://doi.org/10.1016/j.neuroimage.2007.04.031); [Lampert, Stumpf and Gancarski 2016, IEEE Transactions on Image Processing 25(6)](https://arxiv.org/abs/1307.0426); [Giebeler et al](https://arxiv.org/abs/2512.15921) | poor fit | partly | partly | Assumes candidates err independently, so the majority is right. Models trained on similar data share mistakes. |
| **STAPLE.** Guess the true mask and each candidate's reliability together, from agreement. | [Warfield, Zou and Wells 2004, IEEE Transactions on Medical Imaging 23(7)](https://doi.org/10.1109/TMI.2004.828354); [Commowick and Warfield 2010, MICCAI](https://doi.org/10.1007/978-3-642-15711-0_4); [Lampert, Stumpf and Gancarski 2016, IEEE Transactions on Image Processing 25(6)](https://arxiv.org/abs/1307.0426) | poor fit | partly | partly | Assumes raters err independently, each with one error rate per image. Similar models look like independent witnesses. |
| **Dawid-Skene (latent class analysis).** Work out which classes each candidate mixes up, using agreement alone. | [Dawid and Skene 1979, Applied Statistics 28(1)](https://doi.org/10.2307/2346806); [Hui and Walter 1980, Biometrics 36(1)](https://pubmed.ncbi.nlm.nih.gov/7370371/); [Albert and Dodd 2004, Biometrics 60(2)](https://doi.org/10.1111/j.0006-341X.2004.00187.x); [Pepe and Janes 2007, Biostatistics 8(2)](https://doi.org/10.1093/biostatistics/kxl038) | poor fit | partly | partly | Assumes raters are independent given the truth. If not, estimates are biased and few raters cannot reveal it. |
| **Judge raters only where the image is hard (COLLATE).** Compare candidates only where they differ; easy pixels say nothing. | [Asman and Landman 2011, IEEE Transactions on Medical Imaging 30(10)](https://doi.org/10.1109/TMI.2011.2147795) | partly | partly | partly | Assumes errors sit where candidates differ. Mistakes every candidate shares stay invisible. |
| **Spectral meta-learner.** Rank candidates from the pattern of how their answers vary together. | [Parisi, Strino, Nadler and Kluger 2014, PNAS 111](https://arxiv.org/abs/1303.3257) | poor fit | partly | partly | Right only if raters are independent. Proven robust to a small colluding group, not a majority sharing errors. |
| **Agreement models that allow dependent raters.** Spot candidates that copy each other and count them as one voice. | [Jaffe, Fetaya, Nadler, Jiang and Kluger 2015, arXiv 1510.05830](https://arxiv.org/abs/1510.05830); [Varma et al](https://arxiv.org/abs/1903.05844); [Ratner et al](https://arxiv.org/abs/1605.07723); [Albert and Dodd 2004, Biometrics 60(2)](https://doi.org/10.1111/j.0006-341X.2004.00187.x) | partly | partly | partly | Needs enough raters and a few clear groups. A bias shared by all leaves no independent voice. |
| **Triple collocation.** Three error-prone measurements of one thing reveal each one's error size. | [Stoffelen 1998, Journal of Geophysical Research: Oceans](https://doi.org/10.1029/97JC03180); [McColl et al](https://doi.org/10.1002/2014GL061322); [Yilmaz and Crow 2014, Journal of Hydrometeorology](https://doi.org/10.1175/JHM-D-13-0158.1) | poor fit | partly | partly | Needs three sources with mutually independent errors. Two sources sharing an error look better than they are. |
| **Triple collocation for categories.** The three-measurements trick, for class labels. Paper not read. | [McColl et al](https://doi.org/10.1016/j.rse.2016.01.010) | poor fit | partly | partly | Still needs three sources with independent errors, as far as we can tell from secondary descriptions. |
| **Collocation with more than three sources.** With four or more sources, measure how related two sources' errors are. | [Gruber et al](https://doi.org/10.1002/2015JD024027) | partly | fits | fits | Some pairs must still be declared independent. If they are not, answers are wrong with no warning. |

## Learned quality predictors

Train on cases with the true answer to predict quality on cases without it.

| Method | Paper | Lamella | Vesicles | Placenta | What can break it |
|---|---|---|---|---|---|
| **Train a predictor of the quality score.** Train a model on cases with answers to predict each candidate's score. | [Kohlberger et al](https://doi.org/10.1007/978-3-642-33415-3_65); [Robinson et al](https://arxiv.org/abs/1806.06244); [Fournel et al](https://doi.org/10.1016/j.media.2021.102213) | fits | partly | poor fit | Assumes new cases resemble training cases and training covers the quality range. Masks all near 0.95 teach little. |
| **Reverse classification accuracy.** Treat a candidate as the answer, train on it, test on known cases. | [Valindria et al](https://arxiv.org/abs/1702.03407); [Robinson et al](https://arxiv.org/abs/1901.09351) | partly | partly | poor fit | Assumes some reference image resembles the new one. Validated on failed versus successful, a coarser distinction than ours. |
| **Train on deliberately damaged truth.** Damage true answers on purpose to make training examples with known scores. | [Chen, Zhou and Yuille 2024, arXiv 2406.00327](https://arxiv.org/abs/2406.00327); [Chen, Zhou, Li and Yuille 2026, arXiv 2601.14406](https://arxiv.org/abs/2601.14406); [Deng and Zheng 2020, arXiv 2007.02915](https://arxiv.org/abs/2007.02915) | partly | fits | partly | Assumes our invented damage resembles real model mistakes. It may miss a failure we did not simulate. |
| **Learn the space of plausible masks.** Learn what true masks look like, then flag candidates that look different. | [Liu et al](https://arxiv.org/abs/1903.10645); [Galati and Zuluaga 2021, arXiv 2104.05533](https://arxiv.org/abs/2104.05533); [Painchaud et al](https://arxiv.org/abs/2006.08825) | partly | partly | poor fit | Ignores the picture: a plausible mask in the wrong place passes. Near-perfect candidates may not look implausible. |
| **Deep generative check of image and mask together.** A neural network paints the image a mask implies; compare with the real one. | [Wang et al](https://arxiv.org/abs/2006.13379); [Xia et al](https://arxiv.org/abs/2003.08440) | poor fit | poor fit | poor fit | Needs a well-trained generative network: a GPU and more truth than we have. |
| **Per-object error detection from connectomics.** Check objects one by one for wrong merges and wrong splits. | [Zung, Tartavull, Lee and Seung 2017, arXiv 1708.02599](https://arxiv.org/abs/1708.02599); [Haehn et al](https://arxiv.org/abs/1704.00848); [Rolnick et al](https://arxiv.org/abs/1705.10882) | poor fit | partly | partly | Published detectors are 3D networks needing large truth sets. With no GPU we can only copy the framing. |
| **Train our own pixel classifier and treat candidates as noisy labels.** Train our own classifier; see which candidate labels it finds unlikely. | [Lad and Mueller 2023, arXiv 2307.05080](https://arxiv.org/abs/2307.05080); [Northcutt, Jiang and Chuang 2021, Journal of Artificial Intelligence Research](https://arxiv.org/abs/1911.00068) | fits | partly | partly | Our classifier is a new rater with its own blind spots; it may fail where the models do. |

## Consistency with the raw image

Does the mask explain the picture? Uses no other candidates, so shared mistakes cannot fool it.

| Method | Paper | Lamella | Vesicles | Placenta | What can break it |
|---|---|---|---|---|---|
| **Rebuild the image from the mask and map the mismatch.** Paint the image the mask predicts, subtract the real one, see what is left. | [Culley et al](https://doi.org/10.1038/nmeth.4605); [Xia et al](https://arxiv.org/abs/2003.08440) | fits | partly | partly | Assumes each class looks distinct and roughly uniform. Noise, charging, curtaining stripes or brightness drift break it. |
| **Classic region uniformity and contrast scores.** Old formulas: regions should be even inside and different from their neighbours. | [Zhang, Fritts and Goldman 2008, Computer Vision and Image Understanding 110](https://doi.org/10.1016/j.cviu.2007.08.003); [Chabrier, Emile, Rosenberger and Laurent 2006, EURASIP Journal on Advances in Signal Processing](https://doi.org/10.1155/ASP/2006/96306); [Zhang 1996, Pattern Recognition 29(8)](https://doi.org/10.1016/0031-3203%2895%2900169-7) | partly | poor fit | partly | Assumes a good region is uniform. Textured or noisy regions are penalised, and too few regions are favoured. |
| **Check that mask borders sit on image edges.** A mask border with no visible edge under it is suspect. | [Zhang, Fritts and Goldman 2008, Computer Vision and Image Understanding 110](https://doi.org/10.1016/j.cviu.2007.08.003) | fits | partly | partly | Assumes true borders show as brightness changes. A border a human draws from context has no edge. |
| **Many label-free metrics combined into one score.** Compute many small quality numbers and merge them into one score. | [Chen and Murphy 2023, Molecular Biology of the Cell 34(6)](https://doi.org/10.1091/mbc.E22-08-0364) | partly | partly | partly | Assumes candidates differ mainly in quality. If they differ most in style, the score measures style. |

## Shape and topology rules

Check each mask against how the object must look. Needs no truth, no other candidates.

| Method | Paper | Lamella | Vesicles | Placenta | What can break it |
|---|---|---|---|---|---|
| **Per-vesicle outlier detection.** Measure every object; ones unlike the rest are probably mistakes. | [Khosrozadeh et al](https://doi.org/10.1083/jcb.202402169) | poor fit | fits | poor fit | Only checks segmented objects. Missed vesicles need a separate check, such as against the union of all candidates. |
| **Count pieces, loops and cavities.** A tree should be one piece; extra pieces or holes point to errors. | [Clough et al](https://arxiv.org/abs/1910.01877); [Hu, Li, Samaras and Chen 2019, arXiv 1906.05404](https://arxiv.org/abs/1906.05404); [Stucki et al](https://arxiv.org/abs/2211.15272) | partly | partly | fits | Assumes known counts. Crops can split a tree, tissue may have real loops, specks inflate counts. |
| **Skeleton and connectivity measures (clDice).** Thin a branching shape to its centre lines and look for breaks. | [Shit et al](https://arxiv.org/abs/2003.07311); [Tun et al](https://doi.org/10.1098/rsif.2021.0140) | poor fit | poor fit | fits | Assumes healthy trees have few loose ends and smooth thickness; needs a domain check. clDice is still agreement. |
| **Hand-written layout rules.** Write down what must be true of a correct result and count violations. | [Painchaud et al](https://arxiv.org/abs/2006.08825); [Platanios, Poon, Mitchell and Horvitz 2017, arXiv 1705.07086](https://arxiv.org/abs/1705.07086) | fits | partly | partly | Non-specialists' rules can be wrong, real samples break tidy rules, and a rule-abiding mask can still be misplaced. |

## Uncertainty and confidence

Read a model's own confidence. Mostly blocked: we have only final masks, not the models.

| Method | Paper | Lamella | Vesicles | Placenta | What can break it |
|---|---|---|---|---|---|
| **Treat the candidates as an ensemble.** Where candidates disagree, mark the pixel as uncertain. | [Roy, Conjeti, Navab and Wachinger 2018, arXiv 1811.09800](https://arxiv.org/abs/1811.09800); [Lakshminarayanan, Pritzel and Blundell 2016, arXiv 1612.01474](https://arxiv.org/abs/1612.01474) | partly | partly | partly | Theory assumes members trained the same way with random differences. Ours are different models, possibly sharing training data. |
| **Test-time augmentation consistency.** Rerun the model on flipped and noisy copies; unstable areas are unsure. | [Wang et al](https://arxiv.org/abs/1807.07356) | poor fit | poor fit | poor fit | Needs the model that made each candidate. We have only the masks. |
| **Predict accuracy from confidence (ATC and relatives).** Use how confident a model is to predict how accurate it is. | [Garg et al](https://arxiv.org/abs/2201.04234); [Guillory et al](https://arxiv.org/abs/2107.03315); [Li et al](https://arxiv.org/abs/2207.09957) | poor fit | poor fit | poor fit | Needs each model's confidence per pixel. Our candidates are hard masks. |
| **Disagreement as an estimate of error.** Read a model's error rate off how often two models disagree. | [Baek, Jiang, Raghunathan and Kolter 2022, arXiv 2206.13089](https://arxiv.org/abs/2206.13089); [Jiang, Nagarajan, Baek and Kolter 2021, arXiv 2106.13799](https://arxiv.org/abs/2106.13799); [Kirsch and Gal 2022, arXiv 2202.01851](https://arxiv.org/abs/2202.01851) | poor fit | poor fit | poor fit | Needs a well-calibrated pair, or many models plus labels. A critique: the theory breaks when disagreement is high. |

## Outside judges

Hand image and mask to a separate model, or judge as text fields do without answers.

| Method | Paper | Lamella | Vesicles | Placenta | What can break it |
|---|---|---|---|---|---|
| **Segment Anything as a second opinion.** Ask a general outlining model to redraw each object and compare. | [Kirillov et al](https://arxiv.org/abs/2304.02643); [Zhang et al](https://arxiv.org/abs/2312.09899); [Archit et al](https://doi.org/10.1038/s41592-024-02580-4) | partly | poor fit | poor fit | Assumes SAM's objects match our classes. Hints come from the candidate, so a bad candidate steers it wrong. |
| **Ready-made segmentation judges.** Models already trained to score any image and outline pair. | [Senbi et al](https://arxiv.org/abs/2409.14874); [Chen, Zhou, Li and Yuille 2026, arXiv 2601.14406](https://arxiv.org/abs/2601.14406); [Yang et al](https://arxiv.org/abs/2509.01183) | poor fit | poor fit | poor fit | Published judges were trained on medical CT and MRI. We found none for microscopy; nothing suggests they transfer. |
| **A vision language model as judge.** Show an AI chat model the outlined image and ask for a score. | [Sheng et al](https://arxiv.org/abs/2506.01841); [Hossain et al](https://arxiv.org/abs/2604.05371); [Zheng et al](https://arxiv.org/abs/2306.05685); [Panickssery, Bowman and Feng 2024, arXiv 2404.13076](https://arxiv.org/abs/2404.13076); [Liu et al](https://arxiv.org/abs/2303.16634) | partly | partly | partly | Published tests cover gross quality; 0.93 versus 0.96 is much harder. Known biases: option order, self-preference. |
| **Quality estimation from machine translation.** How translation judges with no right answer: learn from past human ratings. | [Rei et al](https://arxiv.org/abs/2209.06243) | partly | poor fit | poor fit | Works because large stores of human ratings exist to train on. The lesson transfers; the models do not. |
| **Pick the candidate closest to the others (minimum Bayes risk).** The same agreement rule, as used in machine translation. | [Freitag, Grangier, Tan and Liang 2021, arXiv 2111.09388](https://arxiv.org/abs/2111.09388) | poor fit | partly | partly | Needs unbiased samples from one good model. Ours share habits, so their centre is the shared habit. |

## Guarantees and expert budget

Honest error bars for a quality score, and spending little expert time where it tells most.

| Method | Paper | Lamella | Vesicles | Placenta | What can break it |
|---|---|---|---|---|---|
| **Conformal ranges around a predicted score.** Add an honest error bar to any predicted score, using cases with answers. | [Wundram et al](https://arxiv.org/abs/2407.13307) | fits | poor fit | poor fit | New cases must come from the same pool as calibration cases; at least 9 of those for 90%. |
| **Conformal risk control for the review map.** Choose how much to flag for review so most real errors get caught. | [Angelopoulos, Bates, Fisch, Lei and Schuster 2022, arXiv 2208.02814](https://arxiv.org/abs/2208.02814) | fits | poor fit | poor fit | Same assumption: new cases come from the calibration pool. Guaranteed on average over images, not per image. |
| **Spend a few expert labels where they tell us most.** Have an expert check a few well-chosen spots, mostly where candidates disagree. | [Kossen, Farquhar, Gal and Rainforth 2021, arXiv 2103.05331](https://arxiv.org/abs/2103.05331) | fits | fits | fits | Needs an expert on hand and quick, reliable patch labels. Some samples must come from agreed regions. |
| **Honest averages from few truths and many predictions.** Combine a few true answers with many predictions to get an honest average. | [Angelopoulos, Bates, Fannjiang, Jordan and Zrnic 2023, arXiv 2301.09633](https://arxiv.org/abs/2301.09633) | partly | partly | poor fit | Assumes truth cases are a random sample. With 5 or 2 of them the interval will be wide. |

## Self-consistency in microscopy

How microscopy measures quality with no right answer: split the data and compare the halves.

| Method | Paper | Lamella | Vesicles | Placenta | What can break it |
|---|---|---|---|---|---|
| **Split the data in two and compare (Fourier shell correlation).** Two separately processed halves of the data can only agree on what is real. | [Scheres and Chen 2012, Nature Methods 9(9)](https://doi.org/10.1038/nmeth.2115); [Scheres 2012, Journal of Structural Biology 180(3)](https://doi.org/10.1016/j.jsb.2012.09.006); [Nieuwenhuizen et al](https://doi.org/10.1038/nmeth.2448) | poor fit | poor fit | poor fit | Halves must stay independent: sharing one reference inflated a simulated resolution from a true 7.8 to 4.6 angstrom. |
| **Slice-to-slice consistency in 3D masks.** In a 3D outline, neighbouring slices should change smoothly; flag sudden jumps. | [Scheres and Chen 2012, Nature Methods 9(9)](https://doi.org/10.1038/nmeth.2115) | poor fit | partly | partly | Assumes slow change between slices. Tomogram blur can fake smoothness; a 3D model is smooth by design. |
| **Noise2Noise.** Learn to remove noise from two noisy copies, with no clean example. | [Lehtinen et al](https://arxiv.org/abs/1803.04189); [Buchholz, Jordan, Pigino and Jug 2018, arXiv 1810.05420](https://arxiv.org/abs/1810.05420) | poor fit | poor fit | poor fit | Needs two independent noisy copies of each volume plus training. We likely have neither copies nor GPU. |
