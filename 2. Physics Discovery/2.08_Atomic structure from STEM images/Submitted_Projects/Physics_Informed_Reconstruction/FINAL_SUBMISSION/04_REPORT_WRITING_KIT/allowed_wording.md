# Sensitive points: wording to use

- **Test access:** "The frozen predictions were scored once, locally, with a pre-registered script. The organisers have not yet confirmed permission to access the test answers, so this evaluation is not formally authorised. Earlier development on a teammate branch had received official-test feedback; we disclose this historical contamination."
- **Metric units:** "normalised StructureMatcher RMS 0.0389 (dimensionless)"; "Cartesian RMSD in Å over registered structures".
- **Headline:** "45.5 % of test structures (160/352) are reconstructed with Cartesian RMSD below 0.1 Å."
- **Identifiability:** "In the official simplified simulator the image intensity does not depend on atomic height, so out-of-plane structure must come from crystallographic priors. Real STEM can carry partial depth information."
- **Failures:** "Of 31 selected worst cases, 14 were empirically projection-degenerate, 12 contained image information the model did not exploit, and 26 were generation (not ranking) failures."
- **Formula:** "We use the reduced formula given in the question text; whether this is permitted is not yet confirmed by the organisers."
- **Comparison with baselines:** "A like-for-like comparison with the public baseline is not possible (different metric definition and matched set)."
- **Credit:** "The LightGBM ranker was designed and trained by chuhui; independent re-implementation and audit by …" (待补充 names).

Forbidden statements and their replacements: `../CLAUDE_READ_FIRST.md` section 4.
