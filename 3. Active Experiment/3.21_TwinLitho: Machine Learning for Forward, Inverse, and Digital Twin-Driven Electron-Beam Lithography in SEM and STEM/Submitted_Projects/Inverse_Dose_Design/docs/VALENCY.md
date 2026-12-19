# How the Valency research corpus was used

Valency (arXiv + PubMed corpus, through its MCP connector in Claude) was used on
the last day of the hackathon to check the project's claims against published
work. About 15 searches, mostly semantic search plus author search.

| Question we asked | What we found | Effect on the project |
|---|---|---|
| Is a threshold-aware inverse loss new? | Resist-image costs are standard in optical ILT (Yu & Yu 2010) | README and summary now credit the idea; we claim the application, not the idea |
| Has anyone trained an inverse-lithography network with no labels? | Yes, LF-NNILT (Chen et al. 2022) and model-driven CNNs (Chen et al. 2025) | Credited in docs/RELATED_WORK.md |
| Is shot-count reduction known? | Sparse ILT for VSB shot count (Wu et al. 2015) | Credited; our fast-write planner framed as the per-pixel analogue |
| Is the benchmark's double-Gaussian PSF realistic? | No: measured PSFs follow a power law, off by up to 10^4 from a double Gaussian (Hougs et al. 2026) | **New experiment**: `scripts/powerlaw_tail.py`, power-law-tail stress test |
| Does write order matter physically? | Charging depends on exposure timing and proximity; randomised orders reduce it (Mun et al. 2004) | **Changed recommendation**: the short beam path is no longer suggested |
| Did the host publish the twin's dwell and settle defaults? | Searched K. Elibol's papers (27 records); no abstract gives them | Host defaults kept unchanged everywhere |
| Is our Monte Carlo backscatter physics in line with the literature? | STEM-EBL PSF set by secondary electrons and plasmons at nm scale (Manfrinato et al. 2013, 2014); recent empirical η fits (Rau & Zaitsev 2025) | Claim kept; references added |

Limits: Valency returned abstracts, not full texts, so every statement in
docs/RELATED_WORK.md rests on an abstract.
