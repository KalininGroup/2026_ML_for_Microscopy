// TrustSEM — 2-page summary (Typst source). Build: typst compile trustsem.typ TrustSEM-summary.pdf
// All numbers come from submission/FROZEN_NUMBERS.md (frozen table, in Spanish).
#let ink = rgb("#171717")
#let graphite = rgb("#333333")
#let grey = rgb("#737373")
#let rust = rgb("#A33D2D")
#let repo = "https://github.com/IEQ369/TrustSEM"

#set document(title: "TrustSEM: Is Another Image Worth Taking?", author: ("Erika Chino", "Isai Espinoza", "Saul Cordova", "Willy Menacho"))
#set page(paper: "a4", margin: (x: 1.5cm, top: 1.35cm, bottom: 1.45cm),
  footer: context [#set text(6.8pt, fill: grey, font: "Liberation Sans")
    #grid(columns: (1fr, auto), [TrustSEM · Microscopy Hackathon 3 · challenge 3.19 · code and full research trail: #link(repo)[github.com/IEQ369/TrustSEM]], counter(page).display("1 / 1", both: true))])
#set text(font: "Libertinus Serif", size: 9pt, fill: ink, lang: "en", hyphenate: true)
#set par(justify: true, leading: 0.5em, spacing: 0.6em)
#show heading.where(level: 2): it => block(above: 0.7em, below: 0.25em, breakable: false)[
  #set text(font: "Liberation Sans", size: 8.4pt, weight: "bold", fill: ink)
  #it.body]
#show figure.caption: it => [#set text(font: "Liberation Sans", size: 6.6pt, fill: graphite); #set par(justify: false)
  *#it.supplement #context it.counter.display().* #it.body]
#set figure(gap: 0.35em)
#let tbl(..a) = { set par(justify: false); set text(font: "Liberation Sans", size: 7pt)
  table(..a, stroke: none, inset: (x: 3.2pt, y: 1.7pt), table.hline(stroke: 0.8pt + ink), table.hline(y: 1, stroke: 0.4pt + ink)) }
#let tag(t) = box(text(font: "Liberation Sans", size: 6.4pt, fill: rust, weight: "bold", hyphenate: false)[#t])
#show link: set text(fill: rgb("#7A2D21"))

#block(width: 100%)[
  #align(center)[
    #text(font: "Liberation Sans", size: 16pt, weight: "bold", hyphenate: false)[TrustSEM: Is Another Image Worth Taking?]
    #v(-0.15em)
    #text(size: 10.5pt)[Erika Chino#super[1], Isai Espinoza#super[1], Saul Cordova#super[1], Willy Menacho#super[2]]
    #v(-0.2em)
    #set par(justify: false, leading: 0.45em)
    #text(size: 7.8pt, style: "italic", fill: graphite)[#super[1] Universidad Mayor de San Simón (UMSS), Cochabamba, Bolivia. \
    #super[2] Institut de Ciència de Materials de Barcelona (ICMAB-CSIC), Campus UAB, 08193 Bellaterra, Spain. \
    Challenge 3.19 “Know when to stop”, Machine Learning for Microscopy Hackathon 3, UMSS site, 17 December 2026.]
  ]
  #v(-0.1em)
  #line(length: 100%, stroke: 0.6pt + ink)
  #v(-0.4em)
  #text(size: 8.8pt)[*Answer.* In this dataset, not on average, and we could not tell in advance when. A random-forest pixel classifier on the cheap (short-dwell) back-scattered-electron (BSE) image estimates the carbide area fraction with a held-out mean absolute error of *11.82 percentage points (pp)*, against 14.26 pp for a constant (the training mean); 12 fields from 3 specimens, not independent. The expensive (long-dwell) image costs ≈25× more (20–33× by region) and lowers the mean error by only 0.69 pp; even an oracle that always picked the better image would gain only 1.0–1.3 pp. More than 50 candidate stop signals, an interval and a disagreement rule were examined; none was confirmed. The forest’s predictions stay close to the mean fraction of its training specimens. A two-mode grey-level threshold rule with no trained classifier (N1; _exploratory_, same 12 fields, not the delivered method) has lower error at 10–20 kV and on unseen tiles of the same fields (7.79 vs 15.31 pp; AsCast 12.37) but fails at 5 kV.]
]
#v(0.35em)
#figure(image("fig1_error_cost_coverage.png", width: 100%), caption: [#tag("CONFIRMATORY (A), EXPLORATORY (B, C)") (A) Held-out error against cost with the starter controls. (B, C) Internal bench: error and wrong stops of the accepted answers when abstaining on the riskiest; black = two-tone signal, red = forest ambiguity, grey band and dashed line = random abstention (5–95 % and median). Neither of the two signals shown leaves the band.])
#v(-0.2em)
#columns(2, gutter: 0.5cm)[
== 1  Question and data
Twelve fields (3 specimens × 2 magnifications, Overview and Detail, × 2 etchants, Nital and Vilella), SE and BSE views at a cheap dwell (0.3–0.5 µs) and an expensive one (10 µs), expert reference masks (approximate). In BSE images the Cr-rich eutectic carbides are on average darker than the Fe-rich matrix because their mean atomic number is lower (C and Cr against Fe); on etched surfaces relief adds to this compositional contrast, and grey levels shift between fields, etchants and voltages. Success is an error–cost–coverage trade-off against five controls, and an account of what the evidence shows. The challenge’s 5 pp is a tolerance for a correct answer, not a target error; “wrong” below means off by more than 5 pp. Evidence levels: #tag("CONFIRMATORY") held-out run, leave-one-specimen-out, fixed in writing and run *once* (all three specimens had already been used in development: the protocol was new, not the specimens); #tag("EXPLORATORY") everything else: the internal bench (train on one specimen, test on the other two), other conditions of the same 12 fields and unseen tiles, all designed or inspected with the data in view.

== 2  The delivered measurement
Our reported system is the forest on the cheap view: `fraction` = forest, `accept` = always true, `risk` = forest ambiguity, *not validated as confidence*. Held-out, its error is lower than the training mean’s in all three specimens (Table 1), but it follows the training specimens more than the image: predictions vary 0.2× as much as the truth within a specimen on the internal bench (0.51× held-out), and any constant between 23.5 % and 40 % would have matched or beaten it (seen afterwards). Only 3 of 12 fields are within 5 pp (all three in Q980 0h), so 9 of the 12 accepted answers are wrong stops. Pixel IoU with the reference mask (internal diagnostic): 0.69 within a specimen, 0.59 across specimens.

#figure(tbl(columns: (1.85fr, 1fr, 1fr, 1fr, 1fr, 1fr), align: (left, right, right, right, right, right),
  [Held-out], [AsCast], [Q980 0h], [Q980 9h], [Mean], [Cost],
  [Training mean], [17.91], [8.33], [16.53], [14.26], [0.42 M],
  [*Forest, cheap*], [14.85], [4.53], [16.07], [*11.82*], [0.42 M],
  [Forest, expensive], [17.04], [3.74], [12.61], [11.13], [10.49 M#super[a]],
  [Clustering (unsup.)], [19.38], [10.42], [6.21], [12.01], [0.42 M],
  table.hline(stroke: 0.8pt + ink)), caption: [#tag("CONFIRMATORY") Mean absolute error in pp; cost = dwell × pixels (proxy, M = 10#super[6]), mean per field. Starter controls (Otsu): always cheap 15.67, always expensive 14.41, random upgrade 14.43, quality gate 15.09; gate with abstention 35.33 (accepts 4 of 12). #super[a] That view alone (≈25× the cheap one, 20–33× by field); the starter also charges the cheap one first (10.91 M).], kind: table)

== 3  Is a second view worth buying?
Buying the expensive view helps 6 fields and hurts 6 (mean gain 0.69 pp). On the 277 BSE images of the same fields (136 low/high-dwell pairs) a perfect oracle that picks the better of the two views would gain only *1.03 pp* (forest) and *1.33 pp* (N1, §6), a ceiling for these two BSE views and these two estimators only; the high-dwell image is on average slightly worse (forest 12.39 vs 11.88 pp; N1 10.11 vs 9.50), which we do not explain. Table 2 counts the answers within 5 pp: that is oracle headroom, not a policy; nothing we tried could pick.

#figure(tbl(columns: (2.6fr, 1fr), align: (left, right),
  [Within 5 pp, 136 pairs (retrospective)], [answers],
  [Forest, cheap view], [29],
  [N1, cheap view], [59],
  [N1, choosing the view with the labels], [69],
  [Forest or N1 on the cheap view, with the labels], [76],
  [Best of all four outputs, with the labels], [90],
  table.hline(stroke: 0.8pt + ink)), caption: [#tag("EXPLORATORY") Oracle headroom: counts that use the labels to choose; not a policy.], kind: table)

== 4  Can it know when to stop? Not with what we tested
More than 50 candidate signals (ambiguity, disagreement of views, models and trees, perturbations, edges, shape, image statistics…) were examined, some only as agent reports we did not reproduce and some never run. The few that reached new images were not confirmed: +0.9 pp (p = 0.22) and −0.02 pp (p = 0.53); the object-level entropy of a U-Net reached p = 0.058 on 24 new images and is inconclusive. The disagreement between forest and N1 and an interval from moving N1’s boundaries by ±3 px failed their written tests. The three-decision policy (accept, buy the expensive view, or abstain) runs but has no edge over random acceptance on the internal bench (pooled error 14.34 against 13.77 pp at random, p = 0.67); by the official per-specimen mean its accepted answers err by 13.46 pp and 75 % of them are wrong. We do not claim a stopping rule.

== 5  When the extra view helps, and a confident error
*Helpful* (cheap → expensive view): Q980 9h, Overview, Vilella, 14.3 → 9.2 pp. *Harmful*: AsCast, Overview, Nital, 10.0 → 14.5 pp. *Confident error*: AsCast, Detail, Nital, predicted 27.6 %, true 62.0 %, risk no higher than the median. Two failure modes recur: etch grooves around carbides (AsCast) and a rough dark matrix in the two heat-treated specimens (Q980).
]
#pagebreak()
#figure(image("figA_micrographs.png", width: 50%), caption: [One field, three views (Q980 9h, Detail, Vilella; BSE low and high dwell registered to within 1 px). The mask marks only the large, smooth grey eutectic carbides (19.3 %); the etched matrix around them contains pixels darker than the carbide. The forest predicted 41.2 % from the cheap view (error ≈21.8 pp) and 37.9 % from the expensive one (≈18.5 pp).])
#v(0.2em)
#figure(image("fig_n1.svg", width: 100%), caption: [#tag("EXPLORATORY") N1 (not the delivered method) against the delivered forest: lower error at 10–20 kV, fails at 5 kV. (a) Mean error by voltage on 277 BSE images (same 12 fields; the share of images where N1 finds no second mode is printed in each bar). (b) Training mean, forest and N1 on 114 tiles outside the central crop. Dashed line: the ≤ 8 pp criterion set for the tile test, met by N1’s macro mean (7.79), not by every specimen (AsCast 12.37).])
#v(0.15em)
#columns(2, gutter: 0.5cm)[
== 6  A two-mode threshold rule: better at 10–20 kV, fails at 5 kV #tag("EXPLORATORY")
The forest’s predictions stay close to the mean fraction of its training specimens and follow the image only weakly (§2). N1 (proposed by an independent AI agent and reproduced by us) smooths the image, takes the midpoint between the two grey modes of the image itself as threshold and drops objects under 1 000 px. It fits no classifier: from the training specimens it takes only the polarity (carbides darker than the matrix) and a fallback mean. It reaches *4.85 pp* on the internal bench (12 measurements, designed with those images in view) and *9.80 pp* on the 277 images against 12.13 for the forest. On 114 tiles outside the central crop, never used before, it reaches *7.79 pp* (AsCast 12.37) against *15.31 pp* for the delivered forest, which stays close to the training mean (17.84); N1 is lower in all three specimens and in all 11 fields (protocol written before the run by our account, committed together with the result; run once; same fields, no p-values; the delivered method is unchanged). Table 3 lists the protocols. N1 is best at 10–20 kV (6.5, 5.5 pp), *fails at 5 kV* (17.8 pp) and falls back to the training mean when it finds no second mode (20 % of the images; 44 % at 5 kV): the fallback only records that no second mode was found; it is not an error detector. With abstention instead of the fallback (Table 4) it accepts 100 of the 136 cheap images. A fine-tuned MicroNet U-Net reaches 8.12 pp on the internal bench only. N1’s estimate also depends on voltage: from 10 to 20 kV it falls in 85 % of 78 same-field pairs (4.4 pp). _A physical reading, not tested:_ a longer dwell mainly lowers pixel noise and should leave the mean grey level of each phase nearly unchanged, so it would not by itself correct an error of level; at 5 kV the BSE signal is weaker and more surface-sensitive, so etch relief may compete with compositional contrast, which would be consistent with the frequent single-mode histograms.

#figure(tbl(columns: (2.5fr, 0.75fr, 1.35fr, 1.2fr), align: (left, right, right, right),
  [Test set], [n], [Forest], [N1],
  [Internal bench (12 images × 2)], [24 rows], [13.96], [4.85],
  [277 BSE images, same fields], [277], [12.13], [9.80],
  [  at 5 / 10 / 20 kV], [90/95/92], [12.1/11.5/12.7], [17.8/6.5/5.5],
  [114 unseen tiles#super[b]], [114], [15.31], [7.79],
  table.hline(stroke: 0.8pt + ink)), caption: [#tag("EXPLORATORY") Mean error in pp, macro over specimens, with two exceptions: the kV row is pooled, and N1’s 4.85 is pooled over 24 rows including 2 fallback rows (without them 4.20 pooled, 4.26 macro). Forest: trained on one specimen in the internal bench and on the other two specimens in the remaining rows; N1 fits no classifier. #super[b] Training mean there: 17.84.], kind: table)

#colbreak()
#figure(tbl(columns: (2.6fr, 1fr), align: (left, right),
  [N1 abstaining when it finds no second mode], [cheap view],
  [Images (the cheap view of each of the 136 pairs)], [136],
  [Accepted (coverage)], [100 (73.5 %)],
  [Mean error of the accepted answers], [7.49 pp],
  [Accepted answers off by more than 5 pp], [41 of 100],
  table.hline(stroke: 0.8pt + ink)), caption: [#tag("EXPLORATORY") Descriptive and retrospective, same 12 fields. Abstaining keeps the 59 cheap answers within 5 pp; it is not evidence that the flag recognises segmentation errors: 41 % of the accepted answers are still wrong.], kind: table)

== 7  Limitations
Three specimens, 12 fields: every difference is descriptive, and the 277 images and 114 tiles are *not* independent samples. N1 was designed while looking at the 12 images. The official crop over-represents carbide in AsCast (45.4 % against 32.4 % over the full frame) and a pixel is 74 nm in Overview but 13.5 nm in Detail, so filters defined in pixels (such as the 1 000 px limit) span different physical sizes. Most written rules entered git together with their results; only the held-out rule is verifiably prior. The final held-out run was used once and *not repeated*.

== 8  Reproduce, credits
Code, written protocols, CSVs and the full trail, negative results included: #link(repo)[`github.com/IEQ369/TrustSEM`], #link(repo + "/blob/main/RESEARCH.md")[`RESEARCH.md`]. The notebook rebuilds Tables and Figures from the saved results. Built with AI assistants (Claude Code, Claude Fable; reviews and candidates from OpenAI, Xiaomi MiMo, DeepSeek, NVIDIA and Google models), declared in the README. W. Menacho supervised the team and reviewed the repository (issue 1). Data: HCCI SEM dataset, Bachmann, Stiefel, Müller, Mücklich, Zenodo #link("https://doi.org/10.5281/zenodo.21931379")[10.5281/zenodo.21931379], CC BY 4.0; starter code MIT.

#v(0.4em)
#block(width: 100%, stroke: (left: 2pt + rust), inset: (left: 7pt, y: 3pt))[
  #set par(justify: false)
  #text(font: "Liberation Sans", size: 8.4pt, weight: "bold")[What the evidence supports, and what it does not]
  #v(-0.2em)
  #stack(spacing: 0.55em,
    [*Supports.* #tag("CONFIRMATORY") On the cheap view the forest has lower held-out error than the training mean, 11.82 against 14.26 pp, with only 3 specimens; the expensive view buys 0.69 pp for ≈25× the cost (20–33× by field). #tag("EXPLORATORY") With these BSE views and estimators, even a perfect choice of view is worth only 1.0–1.3 pp on average; a two-mode threshold rule with no trained classifier (N1) has lower error than the forest on 277 images of the same 12 fields and on 114 unseen tiles from 11 of them (7.79 vs 15.31 pp; AsCast 12.37); it fails at 5 kV and is not the delivered method.],
    [*Does not support.* A stopping rule: none of the signals we tried was confirmed. Reading `risk` as confidence. Using N1 at 5 kV, or on specimens other than these three. Treating the 277 images or the 114 tiles as independent samples. A causal explanation of the forest’s bias.])
]
]
