# Literature grounding with Valency: method, results and impact on the project

*Project 1.11, LaminaCaliper (basement membrane in lung TEM). Searches run on 2026-12-16 with the Valency MCP server.*

## Abstract

We used Valency, a semantic literature-search tool connected to our assistant through the Model Context Protocol (MCP), to answer four questions that our own data could not answer: where the published "about 200 nm" for the human lung basement membrane comes from, how large method-to-method spread is in the field, who has already automated basement-membrane measurement, and which measurement convention applies. Asked the same question in the same words, Valency returned the single paper that carries the number we needed (Weynand 1999), whereas PubMed keyword search and a second semantic tool did not. The first finding took 5 Valency calls and about 10 minutes. In total the searches changed four statements in our report, led us to correct one overstatement of our own, and raised the number of report claims backed by a linked source from 4 to 16. They also showed that all nine published automated or semi-automated pipelines we found target the kidney, none the lung.

## 1. Aim and questions

| # | Question | Why it mattered to the project |
|---|---|---|
| Q1 | Where does the "about 200 nm" for the human alveolar basement membrane come from, and why is our value lower (117 and 135 nm)? | A review we relied on gives the number with no citation; our report could not explain a 1.5x gap |
| Q2 | Is our spread between two pixel-size groups (117 vs 135 nm) large or small? | We had asserted "small" without a reference |
| Q3 | Who has already automated basement-membrane segmentation or thickness measurement, and is lung covered? | Needed to state honestly what is new |
| Q4 | Which measurement convention and which corrections does the field use? | Needed to compare our number with published ones fairly |

## 2. Method

**Tool.** Valency MCP server (https://mcp.valency.io/): semantic search over nine sources, about 41.5 million PubMed records plus arXiv, bioRxiv and medRxiv, index current to the search date. Queries were written in plain language, as questions.

**Verification protocol.**
1. Every claim in this file was read from a published abstract; the file states where only the abstract was read.
2. For the two papers that carried the decisive numbers, full text was obtained and the Methods read (Weynand 1999, from a PDF supplied by the team after Europe PMC and the publisher site blocked access; Viana 2022, from PubMed Central).
3. Every source is given with PMID or DOI so that it can be checked.
4. For Q1 the same question, in the same words, was also put to PubMed (`search_articles`) and to Consensus (free plan), to measure what Valency added.

**Quality control.** When the team's working notes were re-read against the abstracts, errors of transcription were found and corrected (a publication year, the species of one study, and a ratio). The corrected versions are the ones in this file.

## 3. Results

### Q1. Origin of "about 200 nm"

The review we had (Thuringer, Zent, Lennon, Plosa, *Matrix Biol* 140 (2025) 123-132, PMCID PMC12490876) states that the adult human alveolar basement membrane is "about 200 nm" and cites nothing. Our own values are 117.4 nm at 3.38 nm/px and 134.7 nm at 5.51 nm/px.

Valency returned **Weynand B, Jonckheere A, Frans A, Rahier J, *Diabetes mellitus induces a thickening of the pulmonary basal lamina*, Respiration 1999, PMID 9973685** (230 citations). Human lung, TEM, autopsy material, 6 controls and 6 diabetics.

| Structure (human lung, controls) | Thickness |
|---|---|
| Alveolar epithelial basal lamina | **121 ± 11 nm** |
| Capillary endothelial basal lamina | **164 ± 14 nm** |
| The two fused together | **222 ± 23 nm** |
| Glomerular capillary endothelial basal lamina (kidney, same patients) | 374 ± 44 nm |
| Renal tubule basal lamina (kidney, same patients) | 602 ± 94 nm |

In diabetics the first three values were 176 ± 27, 223 ± 27 and 316 ± 62 nm.

**Interpretation.** The uncited "about 200 nm" is most plausibly the **fused** double basal lamina (222 ± 23 nm). Our 117 nm is close to the published value for a **single** epithelial lamina (121 ± 11 nm) and our 135 nm lies between the epithelial and the endothelial one. The "1.5x gap" is therefore most likely a difference in the structure measured, not an error. Working hypothesis, not proven: our two dark lines bound one basal lamina, not the fused pair. Structural support for two distinguishable laminae in this location: Huang TW, *Composite epithelial and endothelial basal laminas in human lungs*, PMID 362944 (1979); Vaccaro & Brody, PMID 7198126 (1981, **rat** lung).

**Full-text check (Weynand 1999 Methods).** Autopsy within 9 h; 2.5% glutaraldehyde, 1% osmium tetroxide, Epon 812; Zeiss 109 TEM at 7,000x; 60 capillaries from 12 subjects, chosen as "cut perpendicularly to their long axis"; thickness "selected at random in six places" on a semi-automatic analyser, averaged per capillary; coefficient of variation below 5%. Three consequences:

1. "Both fused" is a separate measured category, not a sum: 121 + 164 = 285, not 222.
2. Their measurement is not corrected for oblique sectioning. Selecting capillaries perpendicular to their long axis controls the vessel's orientation, not the local orientation of the membrane. Our separation is measured along the normal to the straightened centreline, which fixes the **in-plane** geometry only; it does not correct out-of-plane tilt. On that axis both studies are uncorrected, so the agreement of 117 with 121 nm is a consistency check and not evidence that one method is closer to a stereological ideal.
3. Their own per-subject scatter (SD 16-60 nm on means of 120-220 nm) is as wide as ours: basement-membrane thickness is a distribution, not one number. This is direct literature support for reporting the distribution along the membrane, as our tool does.

Two human-lung electron-microscopy studies also disagree with each other: Vracko, Thorning & Huang (1979, PMID 507532) found renal tubular basal lamina 5-6 times thicker than lung, Weynand's numbers give 602 / 222 = 2.7 times. Method, not only tissue, sets the spread.

*Note on the record.* PubMed tags Weynand 1999 as "Comment" as well as "Journal Article". The full text shows it is an original research article received 11 June 1998 and accepted 11 September 1998; the tag is misleading.

### Q2. Is our pixel-size spread large?

Measurement convention dominates published basement-membrane numbers:

- Das AK, Pickett TM, Tungekar MF (1996), PMID 8672019: two methods on the **same ultrathin sections**, 202 ± 51 vs 282 ± 52 nm; limits of agreement -131 to -30 nm.
- Viana DL et al. (2022), PMID 35012461, DOI 10.1186/s12882-021-02634-1: direct measurement reads higher than orthogonal intercepts until a non-perpendicularity correction is applied; after correction 289 ± 44 vs 287 ± 48 nm.
- Edwards K et al. (2009), PMID 18765458, DOI 10.1093/ndt/gfn504: choice of solvent and resin changes the measured thickness.
- Jensen EB, Gundersen HJ, Osterby R (1979), PMID 423237 (363 citations): the theory of the orthogonal-intercept convention, which reconstructs the thickness distribution.

Our 18 nm spread between pixel-size groups is small beside an 80 nm spread between two methods on identical sections. We can now say this with sources.

### Q3. Who has automated this, and is lung covered?

Nine works were found (eight automated, one semi-automated); every one targets the **kidney**.

| Work | Approach | Reported |
|---|---|---|
| GBMSeg, arXiv 2406.16271 (2024) | One-shot, training-free; foundation-model feature matching generates prompts for a class-agnostic segmenter | Dice 87.27% from one labelled reference, 2538 TEM images; thickness measurement stated as future work |
| CoFi, arXiv 2508.11469 (2025) | Few-shot (3 images), coarse mask, morphology-aware point prompts, SAM refinement | Dice 74.54%, 1.9 FPS |
| TEAMKidney, DOI 10.1101/2025.11.05.686793 | Self-training semantic segmentation plus a TEM-tailored panoptic model | 12,991 TEM images, human and animal; agreement with expert clinical measurements |
| Curti N et al., PMID 40233733, DOI 10.1159/000542658 (2025) | Active semi-supervised CNN, pixel distance matrix for thickness | R² 0.85 vs manual; 3-class accuracy 0.76, 42 biopsies |
| Yamashita M et al., PMID 40354728, DOI 10.1016/j.cmpb.2025.108842 (2025) | DeepLabV3+ vs U-Net, corrected harmonic-mean thickness and podocyte effacement | DeepLabV3+ ICC 0.991 vs consensus; U-Net ICC 0.881 |
| SSPNet, PMID 40292949, DOI 10.3390/s25061829 (2025) | Strip pooling and edge attention; thickness by skeleton extraction | Ablation per module |
| GCLR, PMID 38042604, DOI 10.1016/j.artmed.2023.102720 (2023) | Self-supervised pretext task on 18,928 unlabelled images | Dice 86.56 / 75.56 / 79.41% on three substructures |
| Cao L et al., PMID 31019546, DOI 10.1155/2019/1684218 (2019) | Random-forest stacks over grey-level ranges | Same family as our random-forest detector |
| Wu HS, Dikman S, Gil J, PMID 19646774 / 20675608 (2009, 2010) | Semi-automatic: points along the centre line, mapping that **straightens** the line, distance functions to the edges | Closest published relative of our straightening-and-profile method |

**What this changes.** Our straightening-and-profile approach and our random-forest detector both have a published predecessor, which we now state. In this search we found **no pipeline for lung**. The gap is documented, not assumed. Yamashita 2025 and Viana 2022 report ICC and Bland-Altman limits against experts rather than overlap alone, the same direction we took when we replaced raw overlap with a tolerance metric.

### Q4. Which measurement convention applies? (Viana 2022 full text, PMC8750857)

The boundary convention is the distance between the basal aspect of the endothelial cell membrane and the basal aspect of the podocyte membrane, taken as the shortest distance (Das 1996), the first explicit membrane-to-membrane definition we found. Protocol for comparison: Jeol 1230 at 80 kV, about 70 nm sections, 10,000x; 16 direct measurements per glomerulus at least 3 µm apart; the orthogonal method used a 150 x 150 mm grid, median 165 measurements per patient.

Corrections: T = (π/4)·L₀ for direct measurements and T = 8/(3π)·L_harmonic for orthogonal intercepts. Uncorrected direct readings were 30% above orthogonal ones, 10% after correction; coefficients of variation were similar (12% and 16%).

**For our number.** The π/4 factor corrects for the section cutting the membrane obliquely in three dimensions; our in-plane normal does not. Both we and Weynand are uncorrected direct measurements, so the same factor would apply to each: 117.4 × 0.785 = 92 nm against 121 × 0.785 = 95 nm. Applying π/4 to our data would have to be justified, because it assumes isotropic membrane orientation, which selected, traced membranes do not obviously satisfy.

**A deduction.** If our two dark lines were the two cell membranes bounding the fused barrier, separation should read about 222 nm. It reads 117-135 nm, so our lines are not that pair.

## 4. Did Valency add anything? Baseline comparison

The same first question was put to the tools already connected, in the same words, on the same day.

| Tool | Returned | Weynand 1999 found? |
|---|---|---|
| **Valency** (`semantic_search_papers`) | Six results; Weynand 1999 among them, with the nanometre table in its abstract | **yes** |
| **PubMed** (`search_articles`, "alveolar basement membrane thickness electron microscopy human lung") | Eight records (stress failure in capillaries, idiopathic pulmonary haemosiderosis, type II pneumocyte culture, a glomerular case report, ageing alveolar connective tissue, mitral stenosis, neonatal respiratory distress in pigs, interstitial pneumonia). **None gives a nanometre value for the human alveolar basement membrane.** | no |
| **Consensus** (free plan, 3 results) | Gehr 1978 (whole air-blood barrier, not the membrane) and two asthma basement-membrane-zone studies at micrometre scale | no |

**Reading.** PubMed's boolean translation requires every term, and a differently worded query might surface Weynand 1999. The claim is deliberately narrow and checkable: asked the same question in the same words, only Valency returned the paper with the number the project needed. Semantic matching found a 1999 diabetes paper whose title contains neither "alveolar" nor "thickness"; keyword search had no reason to rank it. Cost: 5 Valency calls, about 10 minutes.

## 5. Impact on the project

| Question | Before the search | After the search | Where it appears |
|---|---|---|---|
| Source of "about 200 nm" | "No citation; we cannot explain a 1.5x gap" | Traced to the fused double basal lamina (222 ± 23 nm); our value matches a single lamina (121 ± 11 nm) | Report, discussion |
| Is our pixel-size spread large? | Asserted small, no reference | 18 nm against an 80 nm method-to-method spread on identical sections (Das 1996); processing alone shifts the number (Edwards 2009) | Report, discussion |
| Is the approach novel? | GBMSeg and CoFi known | Nine kidney works found, two of them direct predecessors of our methods; lung not covered in this search | Related work |
| Which convention? | None found | Das/Viana shortest membrane-to-membrane distance, plus π/4 and 8/(3π) corrections | Methods, discussion |
| Does our measurement follow the orthogonal convention? | Stated that it was "closer to the orthogonal convention" | Corrected: true for the in-plane geometry only; out-of-plane tilt is uncorrected, as in Weynand | Discussion (an overstatement removed) |

**Quantitative effect.** Claims in the final report resting on a linked source: **4 before, 16 after**, one of the earlier four being a number with no citation behind it.

## 6. Limitations of this evidence

- The baseline comparison covers **one** question (Q1); Q2-Q4 were not repeated on the other tools, so we cannot claim Valency is better in general.
- Most sources were judged from abstracts; only two papers were read in full.
- Valency retrieves records; it does not read or verify them. The verification above was done by us.
- A differently phrased PubMed query could find Weynand 1999; we did not search for the best possible phrasing.
- We have no estimate of recall: other relevant papers may exist that none of the tools returned.
- No lung-specific automated pipeline was found to compare against, so our numbers have no external benchmark.

## 7. Open questions

- Which electron-dense boundaries Weynand's operator traced when "delineating" the lamina is not stated, so whether their span and our dark-line-to-dark-line separation cover the same structure remains unproven.
- Whether our two dark lines are the two cell membranes bounding one basal lamina, or two laminae densae: the literature allows both readings; Q4 excludes the pair spanning the fused barrier.
- Whether the π/4 correction may legitimately be applied to our data.
- Practical note: published electron micrographs with a burned-in scale bar sit at 14-20 nm/px, because a figure is scaled to fit a page. Our images are 3.38-5.51 nm/px, so a third-party figure cannot serve as a measurement demonstration.

## 8. Reproducibility

Tool: Valency MCP server, 2026-12-16, `semantic_search_papers`. Shared question for the baseline: "alveolar basement membrane thickness electron microscopy human lung". Every cited work is identified by PMID or DOI above, so each claim can be checked against the primary source.
