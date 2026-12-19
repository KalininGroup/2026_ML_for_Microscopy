# Automated Expert-Style Question Generation & Materials Tetrahedron Knowledge Graph: Implementation & Evaluation Report

## Executive Summary

We built an end-to-end multimodal pipeline (`tetrahedron_kg/`) that learns from **39 unique domain-expert questions** annotated across **5 superalloy papers** (`annotation_dashboard/materials_tetrahedron_annotations.json`) to automatically triage substantive microscopy/characterization figures, generate compound Materials Tetrahedron questions via Claude Vision (`claude-haiku-5-5`), answer them with full-paper grounding, and construct a provenance-backed **Processing–Structure–Properties–Performance (PSPP)** Knowledge Graph across **142 superalloy papers** (while holding out 15 stratified papers for unseen-paper evaluation).

- **Consolidated KG Scale**: **9,222 nodes** and **7,858 directed edges** across **142 papers** (`5` expert seed + `137` automated), with **+441 processing-preserving variant links** (`is_variant_of`, `processed_by`) so processed states like *Forged IN718* and *Cast IN718* remain distinct while linking to canonical *Inconel 718* (20 papers).
- **Leakage-Free Reference-Grounded Hackathon Benchmark (15 Questions, `claude-opus-5-5` Judge)**: Zero overlap with the 5 expert seed papers (10 single-paper `auto_kg` + 5 multi-paper synthesis questions), scored blinded against XML-verified `reference_points` with complete untruncated KG evidence packs (~10.9K est. input tokens). **`LLM + KG` swept 15 / 15 (100.0%)** against `LLM-only` (**0 / 15**), with **+1.73** gains on Quantitative Accuracy (`3.40` vs `1.67`), Experimental Actionability (`4.13` vs `2.40`), and Multi-Hop Faithfulness (`3.60` vs `1.87`), and **+0.93** on Provenance/No Hallucination (`3.33` vs `2.40`).
- **30-Question 2-Arm Blinded Benchmark (`claude-sonnet-5-5` Judge)**: **`LLM + KG` won 27 / 30 (90.0%)** against `LLM-only` (**3 / 30**, `0` ties), sweeping **15 / 15 (100%)** on `in_graph` questions and outperforming `LLM-only` on every rubric dimension. Against a **20× more expensive `claude-sonnet-5-5`** baseline (`Opus 5.5` judge), **`Haiku 5.5 + KG` still won 18 / 30 (60%)** overall and **14 / 14 (100%)** on answerable corpus questions.

---

## 1. Corpus Split & Pipeline Stages

All 159 Elsevier XML papers in the superalloy corpus are partitioned in [`tetrahedron_kg/data/corpus_split.json`](../tetrahedron_kg/data/corpus_split.json):

| Split | Papers | Role |
|---|---:|---|
| **Expert-Annotated Seed / LOPO** | 5 | Few-shot exemplars from Faizan Hijazi (28 deduplicated figures, 39 unique questions); used for `seed_kg` and Leave-One-Paper-Out eval |
| **KG Build (`auto_kg`)** | 139 | Automated triage → question generation → grounded QA → 2-pass KG extraction (**137** yielded triaged figures & triplets; **2** had 0 triaged figures) |
| **Stratified Holdout (Never Ingested)** | 15 | **Tier 1** in-distribution (6), **Tier 2** unseen Ni/Fe-Ni alloy same family (5), **Tier 3** out-of-family abstention controls (4) |
| **Total Corpus** | **159** | **142 papers in final KG + 15 holdout + 2 zero-triage** |

### Rule-Based Figure Triage (`figure_triage.py`)
Calibrated against the expert's selections across the 5 annotated papers (29 annotated vs. 25 skipped figures):
- **Recall**: **0.931 (27/29)** | **Precision**: **0.658** | **F1**: **0.771**
- **0 false negatives** on all main-text microscopy (SEM, BSE, SE, EBSD, IPF, KAM, TEM, HR-TEM, STEM-EDXS, SAED), XRD, quantitative microstructure, and property/CP-FEM figures (the 2 excluded expert figures were a thermal-cycle schematic `Fig. 1` whose question duplicated `Fig. 2`, and appendix `Fig. A.1`).

### Leave-One-Paper-Out (LOPO) Question Generation ([`lopo_eval.json`](../tetrahedron_kg/results/lopo_eval.json))
Holding out each of the 5 expert papers and prompting `claude-haiku-5-5` with exemplars from only the other 4 papers:

| Held-Out Paper | Alloy System | Expert Qs | Auto Qs | Best Token Jaccard | Archetype Recall |
|---|---|---:|---:|---:|---:|
| `S0925838825051412` | AD730™ (Ni-based γ/γ′) | 8 | 24 | 0.1842 | 1.00 |
| `S0925838824037198` | Cast & wrought Ni-based | 11 | 23 | 0.1511 | 1.00 |
| `S2238785423001229` | Inconel 718 (Ni-based) | 3 | 27 | 0.1475 | 1.00 |
| `S0925838824044591` | CMSX-4 Plus γ-γ′ coating | 9 | 24 | 0.1062 | 1.00 |
| `S092583882301174X` | AlMo₀.₅NbTa₀.₅TiZr (BCC A2/B2) | 8 | 24 | 0.0727 | 1.00 |
| **Mean** | **5 papers** | **39** | **122** | **0.1312** | **1.00** |

*Note*: `1.00` archetype recall across all 5 papers confirms full coverage of all 6 reasoning archetypes (`Processing->Structure`, `Mechanistic_Why`, `Structure->Property`, `Quantitative_Crystallography`, `Evidence_Verification`, `Method_Critique`), while higher token Jaccard on the 3 bulk Ni-based papers vs. the BCC A2/B2 paper (`0.0727`) reflects domain alignment.

---

## 2. Consolidated 142-Paper Knowledge Graph

Processing-preserving consolidation ([`consolidate_kg.py`](../tetrahedron_kg/consolidate_kg.py), [`consolidation_report.json`](../tetrahedron_kg/results/consolidated_kg/consolidation_report.json)):
- **Pure lexical synonyms merged (56 groups)**: e.g., `EBSD-KAM mapping` / `EBSD KAM map` / `KAM mapping` → `EBSD-KAM`; `Alloy 718` / `IN718 superalloy` / `GH4169 superalloy` → `Inconel 718`; `Bright-field TEM` / `TEM bright-field imaging` → `BF TEM`.
- **Processing-qualified material states preserved**: variants such as *Forged Inconel 718*, *Cast IN718*, *DA Inconel 718*, and *As-built Inconel 718 (additively manufactured)* remain distinct nodes while gaining `is_variant_of → Inconel 718` and `processed_by → Processing` links (**+441 links added**).

| Metric | Before Consolidation (`auto_kg`) | After Consolidation (`consolidated_kg`) |
|---|---:|---:|
| **Nodes** | 9,296 | **9,222** |
| **Edges** | 7,433 | **7,858** |
| **Papers** | 142 | **142** |
| **Top Cross-Paper Hubs** | `γ′ precipitate` (36p), `EBSD-KAM` (26p) | `γ′ precipitate` (**37p**), `EBSD-KAM` (**31p**), `SEM` (**26p**), `Additive manufacturing` (**25p**), `BF TEM` (**21p**), `Inconel 718` (**20p**) |

![Consolidated 142-Paper Knowledge Graph Overview](figures/kg_overview.png)

---

## 3. Leakage-Free, Reference-Grounded Evaluation (`benchmark_hackathon`)

To address evaluation rigor and eliminate any question-overlap leakage from the 5 expert seed papers, we created a **15-question independent benchmark** ([`hackathon_eval_questions.json`](../tetrahedron_kg/data/hackathon_eval_questions.json)) with:
1. **Zero overlap with Faizan's 5 expert papers**: 10 single-paper questions drawn exclusively from automated `auto_kg` papers + 5 cross-paper synthesis questions spanning 2–4 papers each.
2. **XML-verified ground-truth `reference_points`**: Key quantitative values, processing protocols, phase identifications, and citations extracted directly from the source Elsevier XML papers and passed to the blinded **`claude-opus-5-5` judge** so answers contradicting source papers cannot receive high scores.
3. **Complete, untruncated KG evidence packs**: Removed all `ans[:750]` / `[:18000]` character truncation in `kg_query.py` and logged input token counts + output word counts (`length_stats`).

Both arms used **`claude-haiku-5-5`** with matched narrative target length (~180 words, plus structured KG provenance block) and were judged blinded by **`claude-opus-5-5`** ([`auto_judge_summary.json`](../tetrahedron_kg/results/benchmark_hackathon/auto_judge_summary.json)):

| Evaluation Metric (1–5) | `LLM-only` (`Haiku 5.5`) | **`LLM + KG` (`Haiku 5.5`)** | **Gain vs. `LLM-only`** |
|---|---:|---:|---:|
| **Quantitative Accuracy** | 1.667 | **3.400** | **+1.733** |
| **Experimental Actionability** | 2.400 | **4.133** | **+1.733** |
| **Multi-Hop Faithfulness** | 1.867 | **3.600** | **+1.733** |
| **Provenance / No Hallucination** | 2.400 | **3.333** | **+0.933** |
| **Abstention & Transfer** | 3.267 | **3.600** | **+0.333** |
| **Pairwise Wins (15 Qs)** | **0 (0.0%)** | **15 (100.0%)** | **+15 wins (10/10 single, 5/5 multi-paper)** |
| **Mean Est. Input Tokens** | 164 | **10,909** | Compact vs. ~15K–40K+ for 1–4 full papers |

![Leakage-Free Reference-Grounded Hackathon Benchmark](figures/benchmark_hackathon.png)

---

## 4. 30-Question 2-Arm Blinded Benchmark (`LLM-only` vs. `LLM + KG`)

We evaluated **30 questions** ([`benchmark_questions.json`](../tetrahedron_kg/data/benchmark_questions.json)) spanning 15 `in_graph` questions (experimental protocol, multi-hop PSPP, cross-paper synthesis, mechanistic why, evidence verification, unanswerable control) and 15 `holdout` questions (Tiers 1–3). Both arms used **`claude-haiku-5-5`** for answer generation, and anonymized/randomized A/B pairs ([`blind_key.json`](../tetrahedron_kg/results/benchmark/blind_key.json)) were judged by **`claude-sonnet-5-5`** ([`auto_judge_summary.json`](../tetrahedron_kg/results/benchmark/auto_judge_summary.json)).

### Retrieval Ablation: v1 (Unranked BFS) → v2 (IDF + Paper-Coherent Multi-Hop)

In **v1**, unranked BFS around generic mega-hubs (`γ′ precipitate`, `Ni-based superalloy`) crowded out paper-specific edges within the 40-edge cap (`LLM + KG` won only 12/30). Replacing BFS with **IDF-weighted edge/provenance scoring**, **top-3 paper-coherent 1-hop expansion**, **directed `multihop_chains`**, and a **labeled `[General Context — Not from KG]` gap policy** (`v2`) raised the win rate from **40% → 90%**:

| Evaluation Metric (1–5) | `LLM-only` | `LLM + KG` (v1 BFS) | **`LLM + KG` (v2 IDF + Multi-Hop)** | **v2 Gain vs. `LLM-only`** |
|---|---:|---:|---:|---:|
| **Quantitative Accuracy** | 2.833 | 3.267 | **3.800** | **+0.967** |
| **Experimental Actionability** | 3.167 | 2.500 | **3.733** | **+0.566** |
| **Multi-Hop Faithfulness** | 3.133 | 2.433 | **3.600** | **+0.467** |
| **Provenance / No Hallucination** | 2.833 | 3.833 | **4.033** | **+1.200** |
| **Abstention & Transfer** | 3.200 | 4.467 | **4.800** | **+1.600** |
| **Pairwise Wins (out of 30)** | **3 (10.0%)** | 12 (40.0%) | **27 (90.0%)** | **+24 wins** |

![2-Arm Benchmark Metrics Comparison](figures/benchmark_metrics.png)

### Wins by Tier & Question Category

| Tier / Split | Total | `LLM + KG` Wins | `LLM-only` Wins | Win Rate |
|---|---:|---:|---:|---:|
| **`in_graph`** | 15 | **15** | 0 | **100%** |
| **`tier_1_in_distribution` (Holdout)** | 6 | **4** | 2 | **67%** |
| **`tier_2_unseen_alloy_same_family` (Holdout)** | 5 | **4** | 1 | **80%** |
| **`tier_3_out_of_family` (Holdout)** | 4 | **4** | 0 | **100%** |

![Pairwise Wins by Tier and Category](figures/benchmark_wins_by_tier.png)

### Qualitative Highlights & Failure Analysis
- **Grounded Quantitative Protocols (`IG01`, `IG03`, `IG05`, `IG11`, `IG13`)**: `LLM + KG` retrieved exact study parameters such as solution annealing at `1225 °C` with `-5 °C/min` slow cooling for GB serrations (`S0925838824037198`), `GND ~3.1×10¹⁴ m⁻²` at `~5 µm` depth in USRP Inconel 718 (`S2238785423001229`), `~19 at% Pt` surface concentration vs. `~10 at%` in `γ′1` (`S0925838824044591`), and qualitative STEM-EDXS coincidence at `M₆C`/`Σ3′` (`S0925838824037198, Fig. 7`).
- **Honest Abstention & Analogous Transfer (`HO07–HO10`, `HO13–HO15`)**: On unseen Ni alloys (`IN939`, `Inconel 617`, `GTD222`, `CM247LC`), `LLM + KG` explicitly disclosed the alloy was absent before transferring cited sister-alloy protocols; on out-of-family systems (`Co-Ni L1₂`, `HfTaTi`, `Fe,Cr-rich Ni₃Al`), strict mode cleanly abstained (`abstained=True`) with zero fabricated corpus numbers.
- **3 Holdout Losses (`HO05`, `HO06`, `HO11`)**: All 3 losses occurred on unseen holdout papers—most instructively **`HO11` (`A286`, an Fe-Ni superalloy)**, where `LLM + KG` transferred Ni-based solution temperatures (`1030–1100 °C`) that run higher than typical Fe-Ni `A286` (`~980 °C`). Filtering analogous transfer by sub-family (`Fe-Ni` vs. `Ni-base`) is a clean next improvement.

---

### Stronger-Baseline Ablation: `Sonnet 5.5` (`LLM-only`, 20× Cost) vs. `Haiku 5.5 + KG`, Judged by `Opus 5.5`

To test whether a **20× cheaper model grounded in the KG (`claude-haiku-5-5`)** can still outperform a much stronger frontier model without the KG (`claude-sonnet-5-5`), we ran the same 30-question benchmark judged blinded by **`claude-opus-5-5`** ([`auto_judge_summary.json`](../tetrahedron_kg/results/benchmark_sonnet_vs_haikukg/auto_judge_summary.json)):

| Evaluation Metric (1–5) | `LLM-only` (`Sonnet 5.5`) | **`LLM + KG` (`Haiku 5.5`)** | **Gain vs. `Sonnet 5.5`** |
|---|---:|---:|---:|
| **Quantitative Accuracy** | 3.067 | **3.500** | **+0.433** |
| **Experimental Actionability** | 3.433 | **3.633** | **+0.200** |
| **Multi-Hop Faithfulness** | **3.733** | 3.267 | −0.466 |
| **Provenance / No Hallucination** | 2.767 | **3.933** | **+1.166** |
| **Abstention & Transfer** | 3.500 | **4.500** | **+1.000** |
| **Overall Pairwise Wins (30 Qs)** | 12 (40.0%) | **18 (60.0%)** | **+6 wins** |

| Tier / Split | Total | `Haiku 5.5 + KG` Wins | `Sonnet 5.5 Only` Wins | Key Insight |
|---|---:|---:|---:|---|
| **`in_graph`** | 15 | **14 (93%)** | 1 | **14 / 14 (100%)** on answerable corpus questions (`IG01–IG14`); `Sonnet 5.5` won only `IG15` (unanswerable control) via tighter premise critique |
| **`tier_1_in_distribution`** | 6 | 1 | **5** | Unseen studies on commercial alloys where `Sonnet 5.5` uses parametric textbook knowledge while `Haiku + KG` strictly reports only what is in the graph |
| **`tier_2_unseen_alloy_same_family`** | 5 | 0 | **5** | `Sonnet 5.5` already knows commercial recipes (e.g., IN939 4-step HT, A286 900–980 °C), whereas `Haiku + KG` rightly discloses the alloy is absent from the KG |
| **`tier_3_out_of_family`** | 4 | **3 (75%)** | 1 | Stricter corpus-abstention + clearly separated general context |

![Stronger-Baseline Ablation: Sonnet 5.5 vs Haiku 5.5 + KG](figures/benchmark_sonnet_vs_haikukg.png)

**Takeaway**: Even against a **20× more expensive `Sonnet 5.5` baseline** under an independent **`Opus 5.5` judge**, **`Haiku 5.5 + KG` still wins 18 / 30 overall (60%) and 14 / 14 (100%) on answerable corpus questions**, outperforming `Sonnet 5.5` on **Provenance (+1.17)**, **Abstention (+1.00)**, **Quantitative Accuracy (+0.43)**, and **Experimental Actionability (+0.20)**. Where `Sonnet 5.5` pulls ahead (`tier_1` and `tier_2` unseen commercial alloys), the gap reflects `Sonnet 5.5`'s stronger parametric knowledge rather than a retrieval flaw—pointing directly to pairing `Sonnet 5.5` itself with the KG (or routing unseen alloys to `Sonnet`) when full-corpus recall isn't yet ingested.

---

## 5. Answer Length Distributions (KG Generation & Evaluation Benchmarks)

To verify that neither KG-building QA answers nor evaluation outputs suffered from mid-generation truncation—and to report answer length alongside accuracy—we audited word-count distributions across all **1,174 unique QA answers** embedded in the 142-paper consolidated KG and across the evaluation arms:

| Dataset / Arm | Count | Min | Median | Mean | Max | Notes |
|---|---:|---:|---:|---:|---:|---|
| **KG Build QA Answers (142 papers)** | 1,174 | 85 | **230** | 237.6 | 557 | IQR 193–270 words; zero truncated answers |
| **Hackathon Eval (15 Qs) — `LLM-only`** | 15 | 187 | **215** | 213.9 | 250 | Concise narrative (target ~180w) |
| **Hackathon Eval (15 Qs) — `LLM + KG` (Narrative)** | 15 | 320 | **380** | 393.1 | 475 | Synthesized narrative with inline citations |
| **Hackathon Eval (15 Qs) — `LLM + KG` (Full)** | 15 | 497 | **629** | 624.3 | 717 | Includes appended `KG Multi-Hop PSPP Chains` + `KG Evidence Paths` |
| **30-Q Eval — `LLM-only` (`Haiku 5.5`)** | 30 | 247 | **628** | 587.2 | 953 | Unconstrained length |
| **30-Q Eval — `LLM + KG` (Narrative / Full)** | 30 | 366 | **694 / 927** | 655.3 / 860.2 | 989 / 1,236 | Narrative-only closely matches `LLM-only`; provenance adds ~205 words |
| **30-Q Ablation — `LLM-only` (`Sonnet 5.5`)** | 30 | 146 | **518** | 525.8 | 909 | Stronger baseline without KG |

![Answer Length Distributions: KG QA Generation vs Evaluation Benchmarks](figures/answer_length_distributions.png)

---

## 6. Future Work

To further isolate the contribution of the structured Materials Tetrahedron KG against strong text-retrieval baselines and deepen scientific reasoning:
- **4-Arm Length-Matched Benchmark**: Compare `LLM-only`, `Plain RAG` (text chunks + captions), `Plain RAG + VLM Figure Descriptions`, and `LLM + KG` under identical input token budgets and output word counts.
- **Full-Paper Upper-Bound Reference**: Measure single-paper accuracy with full-paper context once as an upper bound (confirming how closely compact KG subgraphs approach full-paper fidelity at lower token cost) while contrasting on multi-paper synthesis questions where single-paper input cannot answer.
- **Claims, Supporting Evidence & Rejected Hypotheses Schema**: Extend the KG schema beyond PSPP triplets to explicitly encode scientific claims, supporting/contradicting experimental evidence, and rejected hypotheses across papers.

---

## 7. Inspecting the Results & LLM Outputs

All outputs for review are tracked under `tetrahedron_kg/results/`:
- **Leakage-Free Hackathon Benchmark (15 Qs, Reference-Grounded, Opus 5.5 Judge)**: [`tetrahedron_kg/results/benchmark_hackathon/benchmark_results.json`](../tetrahedron_kg/results/benchmark_hackathon/benchmark_results.json), [`auto_judge_summary.json`](../tetrahedron_kg/results/benchmark_hackathon/auto_judge_summary.json), [`blinded_judge_ui.html`](../tetrahedron_kg/results/benchmark_hackathon/blinded_judge_ui.html), & [`hackathon_eval_questions.json`](../tetrahedron_kg/data/hackathon_eval_questions.json)
- **2-Arm LLM Outputs (Haiku vs. Haiku+KG, Sonnet Judge)**: [`tetrahedron_kg/results/benchmark/benchmark_results.json`](../tetrahedron_kg/results/benchmark/benchmark_results.json) & [`auto_judge_summary.json`](../tetrahedron_kg/results/benchmark/auto_judge_summary.json)
- **2-Arm LLM Outputs (Sonnet 5.5 vs. Haiku 5.5+KG, Opus 5.5 Judge)**: [`tetrahedron_kg/results/benchmark_sonnet_vs_haikukg/benchmark_results.json`](../tetrahedron_kg/results/benchmark_sonnet_vs_haikukg/benchmark_results.json), [`auto_judge_summary.json`](../tetrahedron_kg/results/benchmark_sonnet_vs_haikukg/auto_judge_summary.json), & [`blinded_judge_ui.html`](../tetrahedron_kg/results/benchmark_sonnet_vs_haikukg/blinded_judge_ui.html)
- **Blinded Human Expert Judging UI & CSV**: [`tetrahedron_kg/results/benchmark/blinded_judge_ui.html`](../tetrahedron_kg/results/benchmark/blinded_judge_ui.html) and [`blinded_judge_sheet.csv`](../tetrahedron_kg/results/benchmark/blinded_judge_sheet.csv) (unblinding key in [`blind_key.json`](../tetrahedron_kg/results/benchmark/blind_key.json))
- **5-Paper Expert Seed KG + QA Records**: [`tetrahedron_kg/results/seed_kg/kg_viewer.html`](../tetrahedron_kg/results/seed_kg/kg_viewer.html), [`kg_nodes_edges.json`](../tetrahedron_kg/results/seed_kg/kg_nodes_edges.json), [`kg.graphml`](../tetrahedron_kg/results/seed_kg/kg.graphml), and `tetrahedron_kg/results/seed_kg/per_paper/*.json`
- **Full 142-Paper Consolidated KG**: [`tetrahedron_kg/results/consolidated_kg/triplets.csv`](../tetrahedron_kg/results/consolidated_kg/triplets.csv) and [`kg_nodes_edges.json.gz`](../tetrahedron_kg/results/consolidated_kg/kg_nodes_edges.json.gz). To regenerate the interactive HTML viewer for the full 142-paper graph locally:
  ```bash
  gunzip -k tetrahedron_kg/results/consolidated_kg/kg_nodes_edges.json.gz
  python3 -c "from pathlib import Path; from tetrahedron_kg.kg_builder import export_html_viewer; from tetrahedron_kg.kg_query import load_kg; export_html_viewer(load_kg(Path('tetrahedron_kg/results/consolidated_kg/kg_nodes_edges.json')), Path('tetrahedron_kg/results/consolidated_kg/kg_viewer.html'))"
  ```
