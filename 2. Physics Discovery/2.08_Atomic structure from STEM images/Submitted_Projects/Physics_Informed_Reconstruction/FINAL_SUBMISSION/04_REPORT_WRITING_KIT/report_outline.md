# Report outline (1–2 pages, about 900–1100 words + 2 figures)

1. **Title + team** (title: *PhysSTEM-Recon: Physics-Guided Atomic Structure Reconstruction from Single-Projection STEM Images*). Authors: 待补充.
2. **Problem** (~120 words): single image + reduced formula → full periodic crystal; it is an inverse problem; the projection removes z.
3. **Method** (~350 words): B3 physics candidates (lattice, columns, elements, Wyckoff templates, physics score) → H3 heights → LightGBM 2209 ranking over the Top-10 with 55 features. Figure 1.
4. **Physics and identifiability** (~150 words): the simulator ignores z; same-element stacking is invisible. Figure 2.
5. **Results** (~250 words): Validation ablation (Figure 6) and test aggregate (Figure 8 or 10), with all caveats.
6. **Failure analysis** (~120 words): 31 selected failures; 26 are generation failures; 14 empirically projection-degenerate.
7. **Limitations and integrity** (~100 words): formula permission, Validation reuse, test access not authorised, historical contamination.
8. **Code link**: https://github.com/zhaoxiaoyu00001/stem-2-8-reconstruction/tree/final-submission
