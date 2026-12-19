# Can we trust the atoms?
**Challenge 1.18, Microscopy Hackathon 3.** Diego Hernan Loza Fernandez, Félix Ugarte Cejas, José Omar Arzabe Maure, José Luis Fernández Miranda, Laura Andrea Nina Peñaloza, Nancy Ninoska Tapias Pozo, Oscar Contreras Carrasco, Sergio Cespedes Montaño. Affiliations: TBD.

## The problem
HAADF-STEM shows projected columns of atoms as bright spots. Their positions reveal strain, interfaces and defects, for example in platinum nanoparticles on cerium oxide, the main material of this challenge. Electrons can damage the sample, so images are often taken with few of them and come out noisy. Programs can clean them, but cleaning can also lose a column, move it, or draw one that was never there. **Does cleaning improve the measurement, and can we tell when it fails?**

## What we did
1. **Looked at the real noise first.** In the authors' unlabelled real series, each noisy pixel resembles the one beside it (correlation 0.34 to 0.53) but hardly the one below (0.00 to 0.11). This fits a probe that scans line by line. The challenge's synthetic images lack this trace (0.03).
2. **Trained with that noise, and compared six networks with one recipe.** Same data, same simulated noise, same loss (penalising lost, invented and moved columns, plus a lacunarity term from our team's scientists). On synthetic images they almost tie; on noisy real series Restormer leads. **The recipe mattered more than the network.**
3. **Built AtomDuo.** Two small Restormers see the same raw image: one cleans it, the other draws one spot per column. We average them. Both were then fine-tuned on **unlabelled real frames** where we erased columns by hand, penalising any column drawn back.
4. **Kept the official atom finder unchanged**, so any difference comes from the image it receives.
5. **Doubted every atom.** Is it in the raw image? Do simpler filters see it? Does it survive a little extra noise, or using half of the rows? 20 such signals feed small decision trees. Green means it passes; red means look again. We never delete an atom.

## Results
F1 goes from 0 to 1 and falls with lost or invented columns. Everything was chosen without the final test sets.

| F1 | Gaussian blur | Published U-Net* | **AtomDuo** |
|---|---:|---:|---:|
| Synthetic, challenge noise (`ladder` validation) | 0.960 | **0.992** | **0.992** |
| Synthetic, noise like the real one | 0.709 | 0.754 | **0.975** |
| Real series, noisiest (`in_situ`) | 0.310 | 0.320 | **0.687** |
| Real series, cleanest (`grain_boundary`) | **0.976** | 0.943 | 0.957 |
| Erased columns drawn back (real series `particle_1`) | 18 % | — | **12 %** |
| **Final test:** synthetic, 4848 images | 0.956 | 0.993 | 0.992 |
| **Final test:** 10 experimental images (raw image: 0.944) | 0.927 | 0.963 | 0.964 |
| **Final test:** Wei, 94 images | 0.583 | not measured | 0.858 |

<sub>*With its own finder. The real series have no labels: the reference is the average of neighbouring frames. The second row uses our own noise, similar to our training, which favours us. AtomDuo saw other frames of the real series, without labels.</sub>

**Final test, run once with the method frozen.** On the ten experimental images AtomDuo is the only input that improves both detection and position over the raw image and the blur (F1 0.964 and 0.210 px; blur 0.927 and 0.261 px; raw 0.944 and 0.410 px): missed columns fall from 51 to 6 and invented ones do not rise. On the synthetic test it repeats its validation score (0.992), and on Wei's 94 images of other materials it lifts F1 from 0.583 to 0.858, in every space group.

**Cleaning helps, and the gain grows with noise.** With the same finder, AtomDuo improves detection and position at once on validation (F1 0.960 → 0.992, error 0.459 → 0.273 px; +0.032, 95 % interval 0.026 to 0.039). At the noisiest level the error falls from 0.84 to 0.46 px. On the cleanest real series a simple blur still wins.

**Can we tell when it fails?** On synthetic scenes left out of training, our per-atom confidence separates invented from real columns with AUC 0.991 (official confidence: 0.780), and 91 % of invented columns turn red. Keeping the 75 % of images it trusts most leaves no failure (F1 < 0.8). **On real images it is much weaker**: AUC 0.72 to 0.96, not clearly better than the official one, and the flags catch only 24 % to 58 % of suspicious columns.

![One success and one failure](figures/validation_figure.png)
<sub>Validation images: original, cleaned, reference against prediction, what to trust. Top: all 26 columns found, all green. Bottom, our worst case: about two lit pixels per column, 41 invented. Here noise cannot even be measured, so every atom is red by default.</sub>

## What it means physically
- **Electrons set a limit.** With strong noise the cleaning network's position error falls **below** an approximate Cramér–Rao bound for an unbiased fit (0.56 against 0.84 px). That does not break physics: the network adds what it learned about how crystals are arranged, so **part of the position comes from habit, not from electrons**. That is exactly where a defect deserves the most doubt.
- **A spot is a projected column, not one atom.** Our erased-column test removes a whole column: it checks whether a method invents columns. A single vacancy inside a column changes the intensity by only about 1/*n*; we do not claim to detect it.
- **Very faint columns are our weak point**: with added noise, AtomDuo finds only 7 % to 40 % of the faint iron columns in BiFeO3.

## How far to trust this
- **Tested beyond the easy case:** 12 noise levels, realistic noise, erased and moved columns, three real series and another material. Intervals resample whole scenes.
- **Final test run once**, with the method frozen. Baselines and some exploratory models had been run on those sets before; AtomDuo had not.
- **Not shown:** true atomic positions, other microscopes, or a probability valid on real images. The synthetic images are drawn, not physically simulated, and AtomDuo was trained once.

**Clean is not the same as true.** Code: `README.md`. Full report, data, licenses and references: `WRITEUP.md`.
