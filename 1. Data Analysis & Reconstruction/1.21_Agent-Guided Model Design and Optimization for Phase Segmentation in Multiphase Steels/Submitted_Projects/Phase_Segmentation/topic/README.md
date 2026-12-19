# Challenge 1.21: everything we know, by source

Challenge 1.21, *Agent-Guided Model Design and Optimization for Phase Segmentation in Multiphase Steels* (Heeju Ahn, SKKU). Collected Dec 15, 2026.

| Folder | Source | What is in it |
|---|---|---|
| [miro/](miro/) | Miro problems board (`Microscopy Hackathon 3.csv`) | The official challenge text |
| [github/](github/) | KalininGroup hackathon repo, folder `1.21_...` | README and the **challenge proposal** (the detailed spec: B0–B3, metrics, split rules) |
| [zenodo/](zenodo/) | Zenodo record 11224127 | The original dataset (3.7 GB, CC BY 4.0) |
| [paper/](paper/) | Medghalchi et al. 2024, Materials & Design | Where the data and labels come from, and the published baseline numbers |
| [contact/](contact/) | Our own web search | Who the challenge owner is, and the questions to ask them |

## The key points

1. **The proposal .docx is the real spec**, not the one-line README. Read [github/proposal.md](github/proposal.md) first.
2. **The prepared 170-pair subset is not the Zenodo zip.** The proposal says it "is distributed separately". We don't have it yet. See [contact/](contact/).
3. **Labels:** 0 = ferrite, 1 = martensite, 255 = ignore. Exclude 255 from loss and metrics. The paper also had a *damage* class. Our guess is that damage became 255 in the challenge subset; confirm this once we have the data.
4. **The baseline to beat:** the paper's nnU-Net reached a test Dice of 95.8% for ferrite and 90.3% for martensite. These numbers are on the paper's own split, not on ours. See [paper/](paper/).
5. **The main physics error:** martensite predicted as ferrite (12–20% of martensite pixels). Small martensite islands and boundaries bias the martensite area fraction, which is the number materials scientists care about.
6. **Required comparisons:** B0 baseline → B1 researcher-led → B2 single-LLM agent → B3 task-dependent LLM agent. Report accuracy *and* effort/cost as separate outcomes.
