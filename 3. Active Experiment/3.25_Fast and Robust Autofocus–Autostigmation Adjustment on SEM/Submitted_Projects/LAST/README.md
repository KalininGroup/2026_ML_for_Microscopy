<h1>
  <img src="presentation/assets/last-banner.png" width="1120" alt="LAST: Learned Autofocus and Stigmation Tuning. Two recorded SEM images from the same start. Learned + Reserve stops at scan 5. LAST stops at the expert setting at scan 24.">
</h1>

[![Python 3.14](https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white)](https://github.com/henrylatt/last/blob/a28160b4ff3a438a5fb5e73c58d7adc08a33665d/pyproject.toml#L12)
[![Offline checks](https://github.com/henrylatt/last/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/henrylatt/last/actions/workflows/check.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-555)](LICENSE)

LAST (Learned Autofocus and Stigmation Tuning) adjusts focus and two stigmators on a simulated scanning electron microscope. We tested it in [SEM-FASTGym](https://doi.org/10.5281/zenodo.25042491). LAST delays stopping and reserves a scan to return to the sharpest setting it found.

Open the [Digital Twin](https://henrylatt.com/projects/last/twin/) in Compare mode at start 231 to see the two stops shown above. It runs five controllers in your browser on recorded and simulator-rendered SEM images from one volume. The [video](https://drive.google.com/file/d/1UFBDfG2O_1BD1HSa-jAKj0SMd0ytODR0/view?usp=drive_link) and [two-page summary](https://docs.google.com/document/d/1Lz3_f7OVzX_WuwjgnM3vA-9GFytlX0vLOsmTUqbwChE/edit?usp=drive_link) explain the setup and what we measured.

With a 25-scan cap, LAST stopped exactly at the expert setting **55.61%** of the time versus **41.19%** for Learned + Reserve, averaged over eight held-out volumes in fold 0. LAST used **5.49 more scans per start** across 4,288 matched starts. The [figure gallery](presentation/figures/README.md) and [saved results](https://github.com/henrylatt/last/blob/a28160b4ff3a438a5fb5e73c58d7adc08a33665d/src/last/assets/results.json) show the comparison. The held-out volumes share acquisition dates with the training set.

The [Wiki](https://github.com/henrylatt/last/wiki) is our development log. It covers the classical baseline, the image-pair experiments we set aside, and the early stops that led us to change the controller. To work with the saved evidence, open the [Colab notebook](https://colab.research.google.com/github/henrylatt/last/blob/main/notebooks/LAST.ipynb) or use the [reproduction guide](REPRODUCE.md) for local checks and simulator replay.

We used [Valency MCP Bond](https://blog.valency.io/posts/bond-ga/) to search the literature. It surfaced MAPFoSt and DeepFocus, which led to the two image-pair experiments. Claude agents ran the research that produced the learned search and the stopping rule, and built the Digital Twin, the video and the paper. ChatGPT, Codex and OpenCode Go worker agents helped with planning, the classical baseline and independent checks, and Henry made the decisions. [Research Workflow and Agents](https://github.com/henrylatt/last/wiki/Research-workflow-and-agents) on the Wiki explains who did what.

Henry Latt, University of Connecticut. [Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/), challenge 3.25. ChatGPT, Codex and Claude contributed to the research and implementation. See [attribution](ATTRIBUTION.md) for data and software credits.
