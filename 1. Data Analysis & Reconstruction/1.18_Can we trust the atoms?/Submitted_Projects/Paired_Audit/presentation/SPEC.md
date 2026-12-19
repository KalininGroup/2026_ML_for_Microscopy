# Scientific documentary · 1.18

The opening asks how a microscopist chooses measurements from noisy images. The viewer first sees one crystal, then a batch of simulated images, then the small square behind a decision. A separate smoothing experiment returns to the same crystal. A demonstration and repeatability check conclude the argument.

Two native 1920 × 1080 graphic masters at 30 fps. Each has 4,090 frames. Localized narration, figures, labels and two-line captions share the same scene boundaries. Screens of the published English application retain their original labels.

A registered physical scale and reference mark move with the magnified field. Quantitative overlays use fixed positions and opacity reveals. The white plus is the detection and a gold ring is the reference. The image ranking plot uses a mint dot and a gold diamond to distinguish the two classes by shape and colour. Captions occupy the band below the data at y = 911. The byline and source sit below the time line at y = 975. Source Serif 4, Source Sans 3 and IBM Plex Mono are used with a dark field, warm ivory type, mint results and gold annotations.

|Frames inclusive|Shot|Source and action|
|---|---|---|
|0–345|crystal|Raw strontium titanate, image wei-0009. A registered ring locates reference 342. The scale moves with the specimen.|
|346–692|selection|The first held-out scene at each of its 12 noise levels. The result uses the entire set of 383 scenes.|
|693–1084|result|Each mark is one of 2,298 views selected by the labeled ranker. A dot means F1 ≥ 0.80 and a diamond means F1 < 0.80. Positions within each panel run in that model’s rank order. Plain patches and PixelFlow share a count, with different retained sets.|
|1085–1464|neighbours|Scene 30, view 03, detection 29. The crop is centred on the rounded prediction. Concentric regions describe the local signal.|
|1465–1840|process|The actual one-step outputs for thresholds 0.25, 0.50 and 0.75. The readout uses four regions of the inner 7 × 7. These produce 12 features.|
|1841–2343|review|Counts out of 34,673 flags in the simulations. Precision here means the fraction of these alerts that had no reference match at the challenge radius.|
|2344–2717|focus|The same 15 × 15 pixels on the same display grid. The gold ring is the annotation. The white cross marks each measured position. This illustration was selected to show an improvement.|
|2718–3225|evidence|A separate filter comparison. Position error uses the common reference set. The pooled F1 score uses all predictions and annotations in the 94 fields. Each pictured crop has its own scale.|
|3226–3552|viewer|Screens from the public viewer. The left crop shows experimental reference 342. The right comparison shows the simulated cohort at 50% and 75% coverage.|
|3553–3810|replay|Number of matching CSV files in each group. They are the five raw rankings in four cohorts and three separate filtering runs.|
|3811–4089|outro|The filtered crystal appears again, with the original scale, reference mark and viewer address.|

