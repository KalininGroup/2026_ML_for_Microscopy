# Narration for `ff22_summary.mp4`

Text written with AI assistance (Claude). Short version: the main point of each slide and a transition to the next,
about 225 words. `make_video.py` reads the eight paragraphs below, one per slide, and sets the length of each slide
from its audio (own recording, ElevenLabs clips or the Piper voice `en_US-ljspeech-high`). A few words are spelled
the way the synthetic voice should say them ("mace", "D F T", "x T B").

**1. Title.** We start from a STEM movie of silicon-doped graphene and ask two things: how long is the
silicon–carbon bond, and how much energy breaks it?

**2. The data.** First, the data. Only the silicon sites move. Each frame averages 33 seconds and the atom finder is
biased near silicon, so we fit the images, not the detected positions.

**3. Force field.** That gives the bond length: 1.62 angstrom seen from above, from 38 averaged image patches.

**4. Bond breaking.** Next, the energy. The beam knocks a carbon next to silicon out of place, and the silicon
jumps: 0.16 times per frame. With McKinley–Feshbach knock-on theory, that means a threshold of 16 to 17 electron
volts, 4 less than in pristine graphene.

**5. Which model.** Which model gets this right? Plain mace is too soft. D F T, x T B and a mace model fine-tuned on
D F T match the movie.

**6. Simulated movie.** So we let the fine-tuned model simulate the movie, with no rate fitted. The holes grow at a
similar rate, and silicon at hole edges jumps nearly as often as observed. In intact lattice it jumps half as often.

**7. Other voltages.** What about other voltages? The model reproduces the measured ratio between 55 and 60
kilovolts, though its absolute rate is too low, and it forecasts 5 times fewer jumps at 80 kilovolts.

**8. Results and limits.** To close: the dose is nominal and the jump mechanism is still open. Code, data and every
number are public.
