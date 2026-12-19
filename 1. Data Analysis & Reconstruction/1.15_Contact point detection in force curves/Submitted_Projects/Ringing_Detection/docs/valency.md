# How we used the Valency MCP

Before writing any claim we searched the literature through Valency's MCP server (PubMed,
arXiv and other preprint servers), and it changed what we claim.

- **It found the WaveMode methods paper** (Gunstheimer et al., arXiv 2506.16226, from
  Nanosurf). It gives the force as static sensitivity x spring constant x (measured minus
  free deflection), and says ringing limits the method to about 10% of the cantilever
  resonance. Our ringing removal adds the cantilever's own motion to that formula, so we
  present it as an extension of their work. We also added their photothermal position
  calibration to our list of limits.
- **It showed that parts of our idea are old.** Inverting cantilever dynamics to get forces
  goes back to Stark et al. 2002 and Sahin 2007. A neural network has located contact points
  before (Sotres et al. 2022). Simulation-trained models have been used on dynamic AFM of a
  PS-LDPE blend (Chandrashekar et al. 2022). We claim none of these as new.
- **It led us to the closest paper of all.** A citation lookup returned only the title of
  Morozov (2026, doi 10.21122/2220-9506-2026-17-1-77-86). We read the abstract on the
  journal's site: models trained on a simulated oscillating tip predict the deflection at
  contact in ramped force curves. So training on simulation is not our contribution.
- **What we did not find:** an off-resonance contact point detector with calibrated error
  intervals, or a test of how far a tap cycle can be subsampled while peak force, adhesion
  and contact point hold. A search that returns nothing does not prove nothing exists, and
  Valency does not index every journal.

## Closest prior work

| Work | ID | Relation to ours |
|---|---|---|
| Gunstheimer et al. 2025, WaveMode nanomechanics | arXiv 2506.16226 | the mode we analyse; we read the full text |
| Santos and Proksch 2026, transient cantilever dynamics | arXiv 2601.04419 | models ringing as a signal |
| Stark et al. 2002, inverting dynamic force microscopy | PMID 12070341 | cantilever inversion (title only) |
| Sahin 2007, time-varying forces in tapping mode | arXiv 0709.0533 | force from dynamics (title only) |
| Sotres et al. 2022, CNN for events in force curves | 10.1038/s41598-022-17124-z | learned contact point, no simulation or intervals |
| Chandrashekar et al. 2022, ML forces in dynamic AFM | 10.1039/d2na00011c | simulation-trained, predicts force |
| Chang et al. 2023, model reduction for PeakForce data | 10.3390/s23104730 | PCA-type compression of force curves |

Apart from the first, we read abstracts or titles only.

## The calls

1. `list_sources()`
2. `semantic_search_papers(query="contact point detection in AFM force curves using machine learning", limit=15, include_abstract=false)`
3. `semantic_search_papers(query="neural network trained on simulated force-distance curves for atomic force microscopy", limit=15, include_abstract=false)`
4. `semantic_search_papers(query="reconstructing tip-sample force from cantilever deflection by inverting the transfer function, torsional harmonic cantilever", limit=15, include_abstract=false)`
5. `semantic_search_papers(query="photothermal off-resonance tapping AFM, removal of cantilever ringing and parasitic oscillations in force curves", limit=15, include_abstract=false)`
6. `search_by_abstract(query="WaveMode AFM", limit=15, include_abstract=false)`
7. `semantic_search_papers(query="compressed sensing or subsampling of AFM force spectroscopy and force volume data", limit=15, include_abstract=false)`
8. `semantic_search_papers(query="conformal prediction or calibrated uncertainty intervals for neural network on AFM force curves", limit=10, include_abstract=false)`
9. `semantic_search_papers(query="PeakForce Tapping force curve analysis, hydrodynamic background and cantilever ringing correction", limit=12, include_abstract=false)`
10. `semantic_search_papers(query="principal component analysis of force-distance curves, dimensionality reduction of AFM force volume data", limit=12, include_abstract=false)`
11. `semantic_search_papers(query="Ringing mode AFM, nonresonant tapping with transient cantilever oscillations after tip-sample contact, force reconstruction", limit=12, include_abstract=false)`
12. `semantic_search_papers(query="pulsed force mode or jumping mode AFM quantitative nanomechanical mapping of polymer blends", limit=12, include_abstract=false)`
13. `semantic_search_papers(query="deconvolution of cantilever dynamics from time-resolved force curves, damped harmonic oscillator model, inverse problem", limit=12, include_abstract=false)`
14. `get_paper_by_id(paper_id="2506.16226")`
15. `get_paper_by_id(paper_id="2601.04419")`
16. `get_paper_by_id(paper_id="2611.35974")`
17. `get_paper_by_id(paper_id="35906466")`
18. `get_paper_by_id(paper_id="25876817")`
19. `get_paper_by_id(paper_id="37430644")`
20. `get_paper_by_id(paper_id="35601812")`
21. `get_paper_by_id(paper_id="36131753")`
22. `find_similar_papers(paper_id="2506.16226", limit=12, include_abstract=false)`
23. `get_citing_papers(paper_id="2506.16226", limit=20)`
24. `get_citing_papers(paper_id="35906466", limit=20, sort_by="year")`
25. `get_citing_papers(paper_id="35601812", limit=20, sort_by="year")`
26. `get_paper_by_id(paper_id="42547289")`
27. `get_paper_by_id(paper_id="36881947")`
28. `semantic_search_papers(query="Fourier interpolation or spectral reconstruction of undersampled force curves, fewer points per force-distance curve without changing extracted adhesion or modulus", limit=12, include_abstract=false)`
29. `semantic_search_papers(query="automatic contact point determination in force-indentation curves, comparison of methods, error in Young's modulus", limit=12, include_abstract=false)`
30. `semantic_search_papers(query="simulation of tapping cantilever tip-sample contact used to generate synthetic training data for deep learning in AFM", limit=12, include_abstract=false)`
