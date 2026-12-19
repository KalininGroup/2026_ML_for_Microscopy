# Source summary: Mic-hackathon 2024 organisers' paper (arXiv:2506.08423)

- Original: Pratiush, Houston, Barakati, ... Vasudevan, Duscher, Kalinin (73 authors), "Mic-hackathon 2024:
  Hackathon on Machine Learning for Electron and Scanning Probe Microscopy", arXiv:2506.08423 v2 (2025-06-27);
  Mach. Learn.: Sci. Technol. 6 (2025) 040701, DOI 10.1088/2632-2153/ae1f5d. CC BY 4.0.
  https://arxiv.org/abs/2506.08423. Not stored in `raw/` (19 MB PDF; link is stable).
- Coverage: main text (pp. 1-16) read in full 2026-12-14; appendix of 19 project write-ups indexed by title only.
- Caveat: the PDF is titled "MIC-Hackathon-2024-draft" and mixes proposal tense ("will include") with
  report tense. Small inconsistencies: "~20" vs 19 listed projects; section numbering is out of order.

## Event (2024)
- Hybrid: in person at IAMM, Univ. of Tennessee Knoxville, 16-17 Dec 2024, plus Zoom; Slack per dataset and
  per suggested problem; Miro board for ideas before the event (s. III.B, III.C).
- 20 teams, about 80 active participants submitted complete projects (s. III.C.3.a).
- Website launched six months ahead; Google Form registration; two Zoom training sessions and tutorial
  videos (GitHub basics, STEM) (s. III.C.1.a).
- Teams formed on site in a one-hour teaming session; two organisers on standby for support (s. III.C.2).

## Rules and resources
- Provided: DTMicroscope digital twin (same scripting interface as the real microscope, with starter
  challenges) and curated datasets: STEM, AFM, STM (CoAg, MoS2, SnSe, nanoparticles, abTEM simulations,
  graphene), each with a Jupyter notebook. Built on PyCroscopy (s. III.C.1.b).
- Code and data developed are published on GitHub under the MIT license (s. III.A).
- Deliverables: GitHub repository + 3-minute video, emailed by midnight (s. III.C.3.a). (2026 asks for
  about 2 minutes plus a 1-2 page summary; see [2026 rules](2026-12-11-research-prior-hackathons.md).)
- Silent on: team size, eligibility, own data, pre-existing code, real-instrument use, AI-assistant policy.

## Topics (s. IV)
No fixed tracks reported. The organisers grouped the submissions after the event:
- Image segmentation and shape analysis.
- Optimising image analysis workflows (sub-image window and step size).
- **Artefacts in SPM:** two tip-artefact removal projects (U-Net, ResNet-UNet autoencoder, PSF). Neither
  handled double tips or extreme bluntness well.
- Physics-based analytics: inelastic TEM scattering from elastic patterns; AFM topography -> PFM via GAN;
  high-speed AFM protein dynamics.
- Automated experiment and LLM integration.

## Judging (s. III.C.3.a)
- **General prize:** a panel of organisers graded each project 0-5 on five dimensions: **innovation,
  technical execution, difficulty, teamwork, presentation**. No weights stated. Scoring took two days.
  Prizes were announced on day three.
- s. III.A also lists industry silver sponsors and partners and colleagues worldwide in the jury.
- **Student prize** ($500 plus PMCx60 registration): judged separately by the MSA Student Council. The team
  must be student-led and fit the PMCx60 themes.
- The organisers note that collecting submissions individually by email "was likely not optimal".

## Winners
1. **GANder:** pix2pix GAN, PFM height -> PFM amplitude in PbTiO3 films. Its overfitting is openly reported.
2. **AutoScriptCopilot:** state-machine TEM control (Thermo Fisher AutoScript + Nodeology) with AI feedback
   loops for image quality, parameters and errors.
3. **Image-to-graph structure discovery:** Relationformer predicts molecular graphs from nc-AFM images,
   trained on simulated PPAFM data.
- **Student award:** reward-driven NMF / sparse-unmixing phase mapping of Pd-Se in STEM.
- **Honourable mentions:** high-speed AFM spike-protein dynamics (DMD + VampNets); CellSAM grain detection in
  AFM; MicroscopyLLM-Bench.
- 3 of 4 podium/student projects and 2 of 3 mentions involve AFM/SPM data. Limitations were reported
  openly in the winning projects and not penalised.

## Sponsors and Nanosurf
- 2024 general prize funded by the AI Tennessee Initiative; student prize by MSA StC (s. III.C.3.a).
- Nanosurf appears only as a reference: its Python API "offers direct communication to Python codes,
  but still doesn't provide full control and data access" (s. I, ref. 107). It was not a 2024 sponsor in the text.

## Organisers' stated direction (Summary, s. III.C.3.c)
The goal is to move ML "from a post-acquisition data-analysis tool to an active participant in the research
process": digital twins, ML in instrument hardware, autonomous real-time decision-making. 2025 was planned
as the next edition.

## Implications for us (inference, proposal only)
- **Judging:** if 2026 reuses the 2024 rubric, aim at innovation, technical execution, difficulty, and
  presentation (video quality matters). Teamwork counts too, so show who did what. The 2026 "domain
  understanding, physical significance, robustness" wording adds physics depth.
- **SPM topics:** tip artefacts and sim-to-real were open problems in 2024.
- **Licensing:** our deliverables should carry an open license (MIT was the 2024 default).
