# HoloTrust: 2-minute video script

About 300 spoken words, roughly 2:00. Screen cues are in brackets.

**0:00–0:15 Paradox** [Title: "Should we acquire another hologram, or a better reference?"; fig4 overlay]
"A smooth, precise phase map can still be wrong. Taking more holograms beats down random noise. It can't fix drift, a changing specimen, or a reference that's wrong in the same way every time. So for challenge 3.20 we ask two questions: is my error random, and is my reference right?"

**0:15–0:45 Precision from one pair** [Notebook section 1; fig1]
"Each hologram carries its own noise level in the empty parts of its Fourier spectrum. HoloTrust reads it there, with no supplied detector gain, and pushes it through the exact reconstruction. One pair gives a phase-noise map, a gradient-noise map and a forecast of how many frames we'll need. On 38 real vacuum holograms, across a hundred-fold exposure range and two detector modes, predicted noise matches observed noise. Assuming unit-gain Poisson noise is four times too optimistic on the linear detector."

**0:45–1:10 Decisions** [fig5 replay]
"Then it decides. Noise-limited: accept after four pairs. Low dose: the forecast says 21 pairs, so stop after four frames. Drift: the repeats disagree with the budget in a consistent direction, so averaging won't help, and it says so."

**1:10–1:35 Evidence, honestly** [fig2 bars]
"On 350 held-out stress-test scenes, HoloTrust needs 3.8 times fewer frames per correct result than the starter's quality gate. Against a stronger gate that also stops early, the gain is 1.4 times. Wrong-accept rates are similar. At the stopping point the intervals under-cover slightly, and we report that."

**1:35–1:55 The reference** [Notebook reference-bias cell; fig3 last row]
"Most remaining wrong answers come from a biased reference, which repeats can never reveal. So before accepting, HoloTrust compares the reference with a few fresh independent ones; the object cancels exactly. That cuts wrong accepts from 14 to 5, loses no correct result, and costs under one frame per scene. The check helps any policy, and with every policy checked, HoloTrust still needs 1.4 times fewer frames."

**1:55–2:05 Close** [CLI output of `holotrust.assess`]
"HoloTrust: before you take another hologram, know whether you need more frames or a better reference."
