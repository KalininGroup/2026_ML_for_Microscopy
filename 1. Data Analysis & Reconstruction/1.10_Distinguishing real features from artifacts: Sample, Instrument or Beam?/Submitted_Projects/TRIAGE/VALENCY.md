# How Valency shaped the work

We used Valency (through its MCP in Claude) as our literature tool, and it changed the project in three ways. First, it replaced our generic image-statistics features with measurements microscopists already trust. Second, it gave us physical grounds for using kV and dose. Third, the two features that lifted the model from 23/30 to 28/30 on the dev cases during development (Thon-ring ratio and lattice phase residual) both came out of Valency searches. All but one of the report's references (Hÿtch et al. 1998) were found through it.

*NF1, NF2 and NF3 below are our own simulated sets (TEM-view): NF1 + NF2 (300 cases) for training, NF3 (300 cases) never fitted, used only as an internal check. Dev = the organizers' 30 labelled cases.*

## The searches we directed, and what came of them

1. **Literature map.** We asked for papers that use *different features* to detect each of our three causes. The search returned about 30 papers, which we grouped by feature family into a [literature map](https://claude.ai/artifact/NcgxCBfVumHXbj8QTYxod8). It changed our plan in two concrete ways:
   - Shigematsu and Sigworth showed that fixed hot pixels pull drift estimates towards zero, and McLeod et al. find hot pixels per stack. Together these backed our rule that a defect must persist across frames. **Adopted:** the hot-pixel input.
   - Meyer et al. (2012) measured graphene's knock-on cross section and found it near zero at 80 kV. That showed the 80 kV versus 200 kV split in the data is physics, not a shortcut. **Adopted:** the knock-on flag. Adding it with dose took the model from 18/30 to 23/30 on dev.

2. **Better ways to detect each cause.** We then had the papers checked against our own contrast-ratio notes, looking for methods that fix its weak spot: contrast drops for a focus step, astigmatism and beam damage alike. Each idea was tested quickly on the dev cases ([write-up](https://claude.ai/artifact/6g5brq9yTK8F5Uxrwt8KYz)).

   | Idea (source) | Outcome |
   |---|---|
   | Divide one frame's power spectrum by another's; a focus change makes the ratio ripple (Meyer, Kirkland and Saxton 2002; Rohou and Grigorieff 2015) | **Adopted.** It became the Thon-ring ratio. It raised NF3 from 263 to 271/300. |
   | Poisson-normalised change per frame pair, read as a step or a sustained rise (Mulvey et al. 2023; Cao et al. 2017) | **Not adopted.** It separated the 7 graphene dev cases cleanly, but in the rule list it cut beam recall to 0.4, and the stage-move pair needs cropping on other specimens. |
   | Sector test of the spectrum ratio for astigmatism (Fernando and Fuller 2007) | **Not adopted.** Our 4-sector version did not separate astigmatism on simulated data. |
   | Sub-pixel drift with hot pixels masked (Isakozawa et al. 2014) | **Not adopted.** A finer drift window scored worse than the simple check. |
   | Mean-brightness trend from mass loss (Karuppasamy et al. 2011) | **Dropped later.** It entered an early model as the mean intensity ratio; it turned out to be a weak two-sided signal and was removed in the final version. |
   | Step-versus-rate fit for the onset frame (Maidstone et al. 2017) | **Adopted.** The step-position fit is the onset rule for optics faults. |
   | Image-kick feature from beam-tilt image displacement (Ming et al. 2018; Steinecker and Mader 2000) | **Not adopted.** |
   | Astigmatism features from diffractogram recognition and automatic stigmation (Barthel and Thust 2010; Isakozawa et al. 2018) | **Not adopted.** |

3. **Real datasets.** We asked which public datasets these papers share: EMPIAR cryo-EM movies, the Vienna graphene knock-on series, TEMImageNet. **Not used.** None has a stage log, and the matching series are tens of GB to TB, so they could not be scored the same way within the time.

4. **Beam-damage physics, to rely less on metadata.** We first checked that metadata is allowed (it is: `cases.csv` gives kV and dose for every case). Four Valency searches covered graphene knock-on, critical exposure in cryo-EM, MOF Bragg-spot fading and radiolysis mass loss; 17 of the 18 papers in the [beam-damage write-up](https://claude.ai/artifact/55HcYnsZVWAJKGG24viqEP) came from them. From these we built four image-only damage features: brightening rate, change coherence, high-to-low frequency rate and one-directional pixels, following per-frame spectral SNR decay in cryo-EM movies (Heymann 2022). On protein they matched dose (AUC 0.98 on simulated data, 7/7 on dev). We questioned the results step by step, and asked whether the held-out run had dose in or out. That led to the no-dose comparison: with the four features, dose can be removed at a cost of about 2 points (NF3 257 against 263/300). **Not adopted** into the submitted model: with dose kept, they lowered cross-validation by about 2 points and NF3 from 263 to 256. They are our evidence that the image itself shows the damage.

5. **Protein features.** We asked for protein-specific literature because the model was shaky on protein. It found that the protein Thon rings fall at 0.35–0.5 cycles/px, outside our ratio band, and that the simulator adds a fixed jump to every protein series ([protein write-up](https://claude.ai/artifact/HLTr88BdegaU4ztVX6ayVb)). An astigmatism measure that skips the jump fixed dev case 055 (29/30, 98.3) with NF3 unchanged. **Not adopted:** it rests on one dev case and came too late to test further.
