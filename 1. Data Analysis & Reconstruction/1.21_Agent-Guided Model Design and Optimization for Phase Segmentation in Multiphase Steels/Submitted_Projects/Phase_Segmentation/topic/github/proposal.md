# Challenge proposal (text of the .docx)

The text of `Hackathon_Proposal_Multiphase_Steel_Research_Agents.docx` from the KalininGroup repo, converted to Markdown. The wording is the authors'. The original also has one figure, which is not reproduced here.

---

**MICROSCOPY HACKATHON 3 · CHALLENGE PROPOSAL**

# Agent-Guided Model Design and Optimization for Phase Segmentation in Multiphase Steels

*Method design and iterative improvement compared with researcher-led development*

We propose a modular research workflow in which an agent receives a research objective and labeled microscopy images, searches the literature, designs deep-learning experiments, and improves the method using validation results. The application is phase segmentation in SEM images of multiphase steels, starting with a public ferrite–martensite benchmark. We will compare segmentation accuracy, phase-area fraction errors, researcher effort, and computational and LLM resource use against development without an agent.

## 01 Research overview

| Item | Proposed scope |
|---|---|
| Research objective | Connect literature and image characteristics to segmentation-method design, architecture changes and hyperparameter tuning; compare researcher-led and agent-guided development. |
| Initial data | 170 prepared SEM image–mask pairs derived from Zenodo record 11224127. This DP800 ferrite–martensite dataset is a two-phase starting benchmark within the broader multiphase-steel objective. |
| Research structure | A main research agent coordinates priorities and LLM selection. A replaceable CNN research module designs, executes and evaluates phase-segmentation experiments. |
| Tools | Literature-search and full-text-access APIs, image and mask inspection, training and inference code, numerical evaluation, visualization, and task-dependent LLM calls. |
| Outputs | Phase and error maps, phase-fraction analysis, trained weights and configurations, literature-linked experiment records, and comparisons of performance and research effort. |
| Research value | Test which design decisions address observed microstructural errors, and assess whether automation improves the result or reduces the work needed to obtain it. |

The architecture is not restricted to a prescribed model or fixed shortlist. Method choices and subsequent changes should follow the data, accessible literature and validation evidence.

## 02 Background and research questions

**Why phase segmentation matters.** Phase segmentation identifies the spatial distribution of constituent phases and supports quantitative microstructure analysis. In the initial ferrite–martensite benchmark, missed small martensite regions or expanded boundaries can bias the estimated phase-area fraction even when an aggregate segmentation score appears acceptable. We will therefore examine image-level errors and microstructural features alongside overall accuracy.

SEM contrast, resolution, feature size and annotation practice can affect which preprocessing and learning methods are suitable. The starting package comes from one public source; it supports an initial benchmark, not a claim of generalization across all steels or imaging conditions. Extension to additional phases and sources will require appropriate labels and separate evaluation.

**Connecting literature to experimental decisions.** A researcher normally inspects the images, reviews relevant methods, chooses a model and training settings, and then revises those decisions after examining learning curves and predictions. The proposed agent will connect this reasoning to recorded literature evidence and experimental history. Validation errors can prompt a different hypothesis, a training change or a new architecture.

| Example observation | Design questions to investigate |
|---|---|
| Small phase regions are missed | Would preserving input resolution, representing multiple feature scales, or changing the loss and class weighting improve recovery? |
| Boundaries expand or fragment | How do the architecture, reconstruction method, training objective, preprocessing and label boundaries contribute? |
| Performance varies across images | Are contrast, feature scale, augmentation, pretraining or model capacity relevant? Compare sources separately when additional data become available. |
| Training is unstable or overfits | Investigate the learning rate, optimizer, schedule, regularization, data composition and model capacity. |

These are hypotheses to test, not diagnoses inferred from an error pattern alone. Candidate interventions must be supported by applicable literature and checked experimentally.

**Research questions.** How does literature-guided agent development compare with researcher-led development in phase segmentation and area-fraction error? How does it change the human work and execution time needed to select and revise architectures and training settings? Does task-dependent LLM selection change the quality and resource use of the same research workflow compared with a single LLM?

## 03 Agent structure and staged tasks

The main agent coordinates the research objective, improvement priorities, specialist module and LLM selection. The CNN research module interprets the images, literature and validation results to design experiments. Executable tools train the segmentation model, produce pixel-level predictions and calculate metrics against the masks.

| Stage | Tasks and evidence |
|---|---|
| Data and literature | Check phase definitions, image–mask correspondence, feature scales and class balance. Retrieve methods and public code, and examine their applicable conditions. |
| Model and training design | Choose an architecture, preprocessing and learning strategy. Record the rationale and expected effect, then express the design as executable code and settings. |
| Training and validation | Inspect learning curves, per-phase metrics, phase-area fraction errors and prediction/error maps. Distinguish execution failures from segmentation errors. |
| Improvement and selection | Tune hyperparameters, redesign the architecture or revisit the literature. Select the final configuration using validation evidence, then evaluate it on held-out test data. |

Feedback can return to training settings, model design or literature search. Architecture selection is therefore revisited throughout the improvement process.

## 04 Data and literature guided design

| Component | Use and interpretation |
|---|---|
| Images and masks | Use 170 prepared DP800 SEM image–mask pairs from Zenodo 11224127. Labels are 0 for ferrite, 1 for martensite and 255 for ignored pixels. Exclude 255 from losses and evaluation. The package contains no additional phase classes. |
| Data separation | The prepared split contains 143 training, 20 validation and 7 internal-test pairs. Audit original-field identities and derived crops for leakage. Mask variants are not additional independent samples. |
| Selection and evaluation | Training fits weights; validation guides designs, settings and candidate selection; test data evaluate the selected configuration. Record prior test exposure and distinguish an internal test from a new blind evaluation. |
| Provenance and labels | Retain source attribution and preprocessing records. Inspect mask alignment and phase definitions. These are image pairs from one dataset, not 170 independent specimens. |

Source: https://zenodo.org/records/11224127 (CC BY 4.0). Associated paper: https://doi.org/10.1016/j.matdes.2024.113031. The prepared challenge subset is distributed separately from the original Zenodo archive.

**Literature search and full-text access.** Connect literature-search APIs with publisher or public-repository full-text access. Use bibliographic records and abstracts to establish relevance, then examine accessible methods, supplementary material and code. Refine queries when validation identifies a new error or hypothesis. Record what was actually read and link each experimental decision to its references, applicability and testable expectation.

**Autonomous architecture and training choices.** The researcher need not prescribe an architecture or a shortlist. The module should propose architectures, encoders, pretraining, preprocessing, augmentation, loss functions and training strategies based on the task and evidence. Learning rates, loss and class weights, optimizers and schedules can also change. Choose the next modification and its search range from the current error analysis and literature, and retain the exact configuration used.

For example, low recall for small phase regions may motivate a comparison of resolution, representation or loss choices. Use validation outcomes to retain or revise the hypothesis. Architecture changes and hyperparameter tuning share the same experimental history.

**Task-dependent LLM selection.** The main agent selects or changes LLMs using task requirements, observed response quality, failure history, latency and resource use. Relevant tasks include literature interpretation, code and experiment design, and visual or numerical result analysis. Invoke an LLM when reasoning is needed; executable tools handle routine monitoring and metric calculation. Log the model, selection rationale, calls, tokens and time.

## 05 Comparative experiments and evaluation

Start from a common initial experiment B0. Compare development without an agent with agent-guided development, and examine LLM selection within the agent workflow.

| Condition | Research process |
|---|---|
| **B0** Common baseline | Establish the initial model, training configuration and reference result shared by the comparison conditions. |
| **B1** Researcher led | The researcher reviews literature, chooses architectures and hyperparameters, runs code, interprets results and selects the next experiment without a research agent. |
| **B2** Single LLM agent | The agent performs literature-guided design, execution, validation and improvement, using one LLM for language-model tasks. |
| **B3** Task dependent LLM agent | Use the same workflow and tools while the main agent selects or changes LLMs according to task requirements and execution history. |

**Comparable conditions and independent evaluation.** Use the same data split, B0 information, evaluation rules, compute conditions and literature access. Each condition develops with its own experimental history. B1 may also investigate new architectures and methods. B2 and B3 share the workflow and tools while differing in LLM allocation. Record the references and methods selected in each condition.

Compare performance and improvement at comparable resource-use levels, recording actual compute and elapsed time. Select the final model and settings using validation data, then evaluate on test data without using test results for further tuning. Record split identities, random seeds and software configurations for reproducibility.

| Evaluation target | Measures and interpretation |
|---|---|
| Phase segmentation | Per-phase IoU, mean IoU, precision and recall; inspect missed small regions, false positives and boundary errors. Report ferrite and martensite separately on the initial benchmark. |
| Microstructure quantification | Signed error and mean absolute error in image-level phase-area fractions, in percentage points. Include martensite fraction error; interpret these as two-dimensional area fractions. |
| Visual error analysis | Compare the same field as SEM input, ground truth, B0 prediction, improved prediction and error map. Relate score changes to actual microstructural features. |
| Research efficiency | Researcher time and interventions, training and total runtime, LLM calls, tokens, latency, retries and measurable cost. Record setup effort separately from recurring work. |

Report segmentation performance and automation efficiency as separate outcomes. A useful result may be better accuracy, similar accuracy with less human work, or a clear cost–quality tradeoff. Retain unsuccessful experiments and report the best observed configuration without claiming a global optimum.

## 06 Responsibilities and future research

| Role | Main responsibilities | Recorded outputs |
|---|---|---|
| Data and microstructure interpretation | Review labels, image–mask correspondence, source characteristics and representative errors. | Data description, provenance and interpreted error cases. |
| Training and evaluation | Connect training, inference and common metric calculations; verify B0 and comparison results. | Models, weights, predictions, metrics and comparison figures. |
| Agents and literature integration | Connect the main agent, specialist module, literature APIs, LLM selection and experimental history. | Design rationale, execution and call logs, and selection history. |
| Comparison and reporting | Analyze segmentation outcomes and researcher effort across conditions. | Comparison tables, key observations and follow-up questions. |

**Expected deliverables.** Present aligned input, ground-truth, prediction and error maps, together with per-phase performance and image-level phase-area fraction errors. Show the changes from B0 to each selected result and examine how architecture or training choices affected the microstructural regions of interest.

Provide the selected architecture, settings, code and trained weights, plus an experiment log connecting references, hypotheses, validation results and subsequent decisions. Compare human work, execution time and LLM use so that segmentation improvements and automation benefits can be assessed separately and the experiments can be reproduced.

**Future directions.** The main agent will pass the objective, previous results and improvement requests to the specialist module. The module will return a proposed method, supporting evidence, execution results and the next recommendation. Separating these responsibilities and interfaces provides a basis for testing other specialist modules later.

Possible extensions include STEM atom or particle detection with coordinate or object annotations, EBSD grain analysis with orientation data and grain statistics, and AFM morphology analysis with height maps. Each extension requires suitable executable tools and evaluation criteria; transferability must be demonstrated in follow-up work.

For the materials task, extend evaluation to steels containing additional labeled phases and to different imaging conditions. The present package supports ferrite–martensite segmentation only. Accumulated experiment histories can help investigate which decisions work for particular image characteristics and errors, and improve method and LLM selection.

**Overall research flow:** Inspect the objective and data → establish B0 → iterate literature search, design, training and validation in each condition → select and evaluate final models → compare phase segmentation and research efficiency → identify follow-up research.
