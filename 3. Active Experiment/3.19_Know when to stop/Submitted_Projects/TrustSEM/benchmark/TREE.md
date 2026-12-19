# Common tree: what has already been explored (internal bench, lower is better; controls: mean 15.36 · always high 14.41)
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers and statuses are unchanged.

Maintained by the coordinator. Any node can be revisited, but with a DIFFERENT change.

```
root: measure the carbide fraction and know when not to trust it
├── A. measure better
│   ├── A1 thresholds (Otsu and tuned) ................. closed: does not beat the mean
│   ├── A2 per-pixel random forest, rank features ...... ALIVE: 13.96 (best base; IoU within 0.69, between specimens 0.59)
│   │   ├── A2.1 more data from other microscopes ...... 15.01 and 14.53: gets worse
│   │   ├── A2.2 SE + BSE as features .................. 14.81
│   │   ├── A2.3 correcting the proportion (EM) ........ 17.46
│   │   ├── A2.4 blending with the mean ................ 14.66
│   │   ├── A2.5 expensive view ........................ 13.20 (25x)
│   │   ├── A2.6 fixed learned probability cut-off ..... 22.14 (the best cut-off depends on the specimen; ceiling 6.0)
│   │   ├── A2.7 without rank normalization ............ 19.06: the predictions move (spread 1.14) but wrongly
│   │   ├── A2.8 affine centred on the mode, no rank ... 28.95
│   │   ├── A2.9 rank computed on training ............. 18.86
│   │   ├── A2.10 3x3 median before the features ....... 13.71 (correlation by region drops to +0.09)
│   │   ├── A2.11 rank + 8 global histogram features ... ALIVE: 13.34-13.99 (4 seeds); spread 0.40; corr +0.60; AsCast 20
│   │   └── A2.12 rank + local features without rank ... ALIVE: 12.54-13.19 (4 seeds); spread 0.39; corr +0.55; AsCast 19-21
│   │   └── A2.13 A2.11 + A2.12 together ............... 12.74 (4 seeds); AsCast 19.8: not adopted. See PROTOCOL-UNION.md
│   ├── A3 clustering pixels without labels (GMM) ...... 12.01, fragile: it hardly follows the regions within each specimen
│   └── A4 regression from the histogram ............... 15.29 in its best variant
├── B. knowing when to doubt
│   ├── B1 stability / disagreement of thresholds, noise, contrast, ridge ... closed: does not rank the error
│   ├── B2 ambiguity of the random forest .............. with expensive view P2 passes, P5 does not (p 0.25): it recognises the specimen
│   ├── B3 cheap / expensive view disagreement ......... at 50 %: 13.88 (chance 13.19)
│   ├── B4 perturbing the image (noise and 1 px) ....... P2 p 0.009 / 0.014 / 0.573 / 0.017: not stable
│   ├── B5 predicted edges versus gradient ............. at 50 %: 18.06 (chance 13.96)
│   ├── B6 correlation length of the image ............. at 50 %: 16.92
│   └── B7 shape and size of predicted blobs ........... P2 p 0.15; P5 p 0.48
│   B8 disagreement between the base and the model with features without rank ... P5 p 0.31: no
│   B9 ambiguity of the union A2.13 on new images (5 and 20 kV) ... gain 0.90, p 0.22: NOT confirmed
└── C. when to request
    ├── C1 gate by ambiguity ........................... 13.44 versus 13.51 by chance: no
    ├── C2 gate by stability ........................... does not beat chance
    └── C3 SE as disagreement signal with thresholds ... no (SE alone: 23-31 pp)
```

Unexplored (examples, not mandatory): joining A2.11 and A2.12; what happens to AsCast in them; separating the effect of the dwell (Nital 0.3 µs, Vilella 0.5 µs: etch and dwell go together; accepting only Vilella gives 11.73); edge signal between phases (width of the doubtful zone, small islands);
agreement between cheap and expensive view with the same model; stability under perturbing the image; shape of the predicted
carbides (size, elongation) versus that of training; treating Nital and Vilella separately; error of false
positives versus false negatives in the training specimens.

## Complete tree (round 4, 16 Dec ~18:25): the 3 branches closed by their rule, with no finding
- A: mimo Otsu blend 50/50 13.27 (it falls short) · gpt without class_weight 15.42 · gpt mean of probabilities 15.53.
- B: deepseek disagreement p=0.31 · nvidia histogram separation p=0.54 · nvidia dwell p=0.14.
- C: deepseek noise 13.11 and valley 13.18 (they only recognise the specimen) · sonnet noise line 13.97 · dwell class 13.74.
- Untested (came out of `patterns.py`): removing black grooves before the threshold; using smoothness in addition to the grey level.
