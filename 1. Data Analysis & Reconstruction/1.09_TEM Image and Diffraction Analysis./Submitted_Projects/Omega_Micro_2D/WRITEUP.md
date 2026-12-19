# Ω-MICRO 2D: Defocus and Astigmatism from Simulated TEM Images

**MicHack3 · Problem 1.9, Part A only**  
Antonio Orozco Ávila · Independent researcher · Mexico City, Mexico · Online

## Question
Can an estimator recover mean defocus and two-fold astigmatism from a single simulated TEM image without access to the true settings? Part A provides 60 gold-on-amorphous-carbon images at 200 kV, with known pixel scale and spherical aberration, across four dose conditions. This submission does not attempt Part B or claim validation on a physical microscope.

## Method
Ω-MICRO 2D computes a windowed Fourier power spectrum, divides it into 12 angular sectors, and normalizes the radial signal within each sector. It compares the sectors with contrast-transfer-function templates with spherical aberration, then fits a mean defocus plus a two-fold angular modulation. The modulation amplitude represents half the difference between the two principal defoci; the axis is reported modulo 180°. A weak-signal flag is a diagnostic, not calibrated uncertainty.

## What the pilot showed
In a separate 120-image simulated pilot (eight defocus settings, five astigmatism settings and three noise conditions), the 2D fit recovered mean defocus within 5 nm in all 48 high-astigmatism cases at 27 and 36 nm. The circular fit did not meet that tolerance in those 48 cases. Conversely, at zero astigmatism the circular fit met the tolerance in 24/24 cases versus 21/24 for the 2D fit. Some noise variants share an underlying simulated image, so these are not 120 independent physical acquisitions. These are pilot defocus results, not official challenge scores.

## Official blind run and limitations
All 60 official images were processed, 15 per dose condition. There were 54 unflagged estimates, three weak-signal flags (all at 50 electrons per pixel) and three otherwise unflagged fits with no resolved axis. Four axes are blank in total because one weak fit also lacked an axis. Three fits reached the upper grid boundary. These counts describe model behavior, not correctness. The organizers retain the reference answers; no official accuracy or score is claimed. The original frozen mean-defocus grid ends at −44.5 nm, so the method cannot represent the full near-focus range in the competition, which extends to −20 nm. A fitted boundary is a warning, not evidence that the true focus is there. No material or lattice-spacing predictions are submitted.

## Reproducibility and disclosure
The code package contains the standalone estimator, runner, instructions and predictions CSV, and does not include private research engines. The sector-fit prototype and pilot preceded this submission; the competition wrapper, blind inference and presentation were prepared for this entry. ChatGPT assisted with coding, analysis and editing. The data are credited to Roberto dos Reis / Advanced-EM, TEM-view Hackathon 2026. Official challenge: https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/main/challenges/03-analysis-ground-truth
