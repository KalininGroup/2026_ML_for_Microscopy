# 1.21 · Compare agent designs for steel segmentation

[All tasks](../README.md) · [Organizer brief](https://github.com/pitfa19/mic-hackathon-3/blob/ac4cb489bc9821a829febac1a54ca8b8f413fc85/_brief/problems.md#L353-L366) · [Evidence and code](RESULTS.md) · [Handoff](../../TEAM.md) · [Worker brief](RESTART.md)

**Done** · [Fabijan](../../team/FABIJAN.md) · P2 · high effort · Preliminary

Compare researcher-led and agent-led development of steel phase segmentation models.

[Baseline](../../tasks/1.21/baseline) · [Research](../../tasks/1.21/research) · [llm-ml notes](../../shared/llm-ml/BASELINE.md)

**Local evidence** · On the 20-field validation proxy, the selected B2 model raised mean overlap from 0.7509 to 0.7927 and reduced phase-fraction error from 4.884 to 3.690 percentage points. Error fell from 5.564 to 4.060 points on seven exposed public fields.

Continued training accounted for most of the overlap gain. The foreground Dice term added 0.0025 mean IoU over the compute-matched continuation. One training field and one validation field share microstructure. The seven public fields had prior aggregate exposure. The earlier proxy-only and execution caps were team choices.

No independent review in this snapshot.

## Scoring

Compare overlap, phase fraction error, time, human effort and model usage on common inputs and a common starting model. Label any unavailable comparison arm or official split.

## Data and access

The SKKU brief asks for reproducible phase maps and ferrite and martensite area fractions from SEM. Its prepared DP800 benchmark has 143 training, 20 validation and seven internal-test pairs. The public Zenodo ZIP has 164 training pairs and seven testing pairs. Its own list splits the 164 into 131 and 33. The task-channel history supplied no official prepared membership. A participant’s results link cannot establish that membership.

## Reproduction

[Checkout requirements](../../REPRODUCIBILITY.md#task-1-21) · [Submission checklist](../../SUBMISSION.md)

From the repository root run `python3 -B tools/reproduce.py 1.21 --details`. [Replay files and scope](reproduction/)

**Original run notes**

On Slavica verify steel-1.21-slavica.tar.gz with its SHA-256 file in steel-phase-segmentation. A clean extraction reproduced all 54 frozen B0 and B2 maps. Follow wave1/slavica/REPORT.md and the bundled replay commands.

Older commands use the original folder layout. [Prepare a local copy](../../SOURCES.md#reproduction) with `python3 tools/prepare.py 1.21 /absolute/new/folder`. External inputs are separate.

## Next decision

1. Retain official split membership, a genuine researcher-led B1 history and a task-dependent second-model B3 history as outstanding.

## Delivery requirements

Private proxy deliverable complete for B0 and B2. The official-split and four-arm comparisons remain unresolved.

[Open result history](RESULTS.md) · [Edit task record](task.json)

<!-- Built by tools/board.py. Edit task.json and regenerate. -->
