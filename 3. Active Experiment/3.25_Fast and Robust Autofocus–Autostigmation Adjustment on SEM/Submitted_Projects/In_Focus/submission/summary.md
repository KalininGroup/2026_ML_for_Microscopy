# What is "in focus"? A physics-guided controller for SEM autofocus and autostigmation

<p class="by">Lakshmi Nivas Reddy R, IISc Bengaluru site. Microscopy Hackathon 3, challenge 3.25 (SEM-FASTGym), December 2026.</p>

SEM-FASTGym has 40 volumes. Each is a patch of specimen imaged at every combination of focus and two stigmator settings, with the setting an expert judged best marked as the label. The task is to reach that label from anywhere in the volume in as few images as possible. Before building a controller I wanted to know what the label is in terms of the image, because "sharpest" can mean several things. In 38 of the 40 volumes it is the setting with the most power at middle spatial frequencies. I built a controller around that. On volumes it was not trained on, I cannot separate its success rate from that of a PPO agent retrained without those volumes, and it uses 31% fewer images.

| Held-out volumes, started from every recorded setting (25,346 runs per method) | Stops exactly on the label within 50 images (95% CI) | Images per run | Stops on the label within 20 images |
|---|---|---|---|
| My controller | 76.9% (64.0 to 88.5) | 15.8 | 68.7% |
| PPO retrained per fold, mean of 3 seeds (77.1%, 74.3%, 77.0%) | 76.1% (67.3 to 84.1) | 23.0 | 45.8% |
| Difference on the same starts (95% CI, bootstrap over volumes) | +0.7 points (−9.4 to +10.2) | −7.2 (−9.0 to −5.5), i.e. −31% | +22.8 points (+14.3 to +31.3) |

<div class="figs"><img src="../figures/budget.png" style="width:44%"><img src="../figures/physics.png" style="width:55%"></div>

*Left: success against image budget on held-out volumes (a run counts only if it has stopped on the label within the budget). Right: log-ratio of the spectrum at focus +2 steps to the current spectrum, plotted against direction, for stigmator errors of −2, 0 and +2 steps, averaged over the 40 volumes.*

### What the label maximises

I cut each image's power spectrum into 8 radial bands, numbered 0 (coarsest) to 7 (finest), and for every volume looked for the setting with the highest mean log power in bands 3 to 5. Those bands hold structure with periods of 7 to 26 pixels. That setting is the label in 38 volumes and one step away from it in the other two. A ratio of high to low frequency power peaks at the label in only 18, and a hill climb on it succeeded in 11% of runs on fold 0.

I think the reason is that the middle bands are where blur changes the image most. Across the settings of one volume, bands 2 to 4 swing by 3.0 to 3.4 natural-log units, against 1.3 for the lowest band and 0.6 for the highest (medians over volumes). One caution: the peak can be very flat. In 4 of the 38 volumes the label beats the next-best setting by less than 0.03, and with one image per setting I have no noise estimate to compare that with.

Astigmatism has its own signature. Take the log-ratio of a defocused image's spectrum to the current one and plot it against direction: it is a cos 2θ wave, and it changes sign when the stigmator error changes sign (figure, right). The stigY wave is the stigX wave turned by about 45°, which is what two quadrupole stigmators should give.

### The controller, and a baseline that has not seen the test volumes

The controller takes two extra images, at focus +2 and −2 steps. Three gradient-boosted classifiers read the spectra and estimate the error in focus, stigX and stigY, and the controller jumps to where they point. After that it moves one step at a time, uphill in mid-frequency power, and stops when no neighbour is higher. There is no reinforcement learning in it. The two-image idea is not mine: it is the defocus pair of MAPFoSt (Binding, Mikula & Denk, 2013), with classifiers in place of their fitted model. I checked that the classifiers really use the cos 2θ wave. With direction averaged out of their inputs, held-out stigmator accuracy drops from 41–42% to 14–15%, and a constant guess already gets 11.5%.

The PPO agent shipped with the benchmark was trained on all 40 volumes, so it has seen every test volume. I retrained it on each fold with the repository's own script, with three seeds. On a 64-start sample the retrained seed-0 agent is 7.7 points below the shipped one (95% CI 4.4 to 11.6), so the shipped agent's numbers are not a fair target.

On success rate there is no winner. The interval on the difference runs from 9 points against me to 10 in my favour, because the volumes differ so much from one another. The saving in images is clear, but part of it is only that my failed runs end sooner. On runs where both controllers succeed the saving is 20%. PPO was also trained to use 50 images, and an agent trained for 20 might beat the 45.8% in the table.

### Where it breaks

Per volume my controller is close to all or nothing: 100% on 20 volumes, 25% or less on 7. Of the 5,857 failed runs (23.1%), 60.4% end on a local maximum whose mid-frequency power is lower than the label's, so the controller has simply climbed the wrong peak. Another 30.7% end one step from the label, on a setting whose power is higher than the label's by 0.004 to 0.03. A gap that small may be frame noise. The classifiers matter too: the climb alone, without the jump, gets 64.7%.

### What I could not test, and what I am less sure of

- The dataset covers 10 materials but does not say which volume shows which, so I could not hold out a material. The nearest test I could run was to hold out one acquisition date at a time (there are 7). The overall rate does not move (78.7% against 78.1% on the same starts), but for 10 volumes the band choice changes too, and that shifts results both ways. On the 30 volumes where the band stays the same, success is 2.6 points lower (95% CI 1.0 to 4.5). I did not retrain PPO under this split.
- For 46% of starts one of the two probe images lies outside the recorded lattice and is synthesized by the simulator, which a classifier might exploit. On the starts where both probes are recorded images the result is 77.4% against 77.5%.
- The simulator charges one image for a jump of any length. A real column needs time to settle and the objective lens has hysteresis. Neither is counted.
- PPO is better on near misses: 88.1% of its runs end within one step of the label, against 84.0% of mine.
- I found the mid-frequency result by looking at all 40 volumes, and I settled the design of the jump on fold 0. Folds 1 to 4 were not used for any choice. There (64 starts per volume) I get 76.4% and the seed-0 PPO gets 79.2%.
- A complete rerun from the raw images on the same laptop reproduced all 27 of 27 episode files byte for byte. I have not tried another machine.

<p class="foot">Code and every run: https://github.com/nivas0006/sem-midband-autofocus. Everything ran on a laptop CPU. Dataset, simulator and PPO agent: SEM-FASTGym V1.0 (Zhang et al., 2026), CC BY 4.0, DOI 10.5281/zenodo.25042491.</p>
