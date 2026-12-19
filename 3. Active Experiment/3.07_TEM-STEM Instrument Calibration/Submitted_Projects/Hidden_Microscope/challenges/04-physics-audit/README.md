# Challenge 4: physics audit

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Advanced-EM/TEM-view-hackathon-2026/blob/main/notebooks/04_physics_audit.ipynb)

TEM-view computes its data from physics, with approximations chosen so it runs live in a browser. Find where the
physics is wrong or the approximations break, and prove it.

## A good finding

1. **Reproduces** in a few lines with `temview_kit` (settings, acquisition, the number that is wrong).
2. **Shows what should happen:** an equation, a textbook or paper reference, a converged reference calculation
   (abTEM, Prismatic, py4DSTEM, a multislice code of your own), or real data.
3. **Says how much it matters:** is the error visible to a user, does it bias a measurement, does it change what
   a student would learn?
4. **Suggests a fix**, if you can.

Use `REPORT_TEMPLATE.md`. Each finding becomes a TEM-view issue ("Physics bug" template) after the event.

## Where to look

**Optics:**
- Does the information limit follow the focal spread (Cc, dE, HT and lens stability) at each voltage?
- Do Thon-ring positions match the CTF for given Cs and defocus?
- Is the partial spatial coherence envelope right?

**Contrast:**
- Is HAADF intensity about Z^1.7?
- Do diffraction intensities follow structure factors, thickness (dynamical effects) and Debye–Waller damping?
  Are kinematical approximations used where they fail?

**Probe and Ronchigram:**
- Does the Ronchigram's flat region match the aberration function?
- Do probe sizes match theory for each convergence angle?

**Detectors and dose:**
- Are shot-noise statistics and detector response (DQE, MTF) realistic?
- Is beam damage plausible, with the right dose dependence?

**Spectroscopy:**
- Are EELS edge shapes and plural scattering right?
- Are EDS peak ratios and resolution right?

**Scripting and challenges:**
- Do the knob readings and the true state ever disagree in ways a user can't see?

Leaks of hidden values count here too.

## Judged on

- physical significance;
- quality of the evidence;
- clarity and reproducibility.

Local site organizers are encouraged to join the jury.
