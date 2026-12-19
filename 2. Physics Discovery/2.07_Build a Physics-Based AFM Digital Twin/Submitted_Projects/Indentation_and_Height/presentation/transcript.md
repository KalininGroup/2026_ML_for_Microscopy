# A pit or a soft patch: reading a dip with an AFM digital twin

Gabe Graves, Trained Matter  
Microscopy Hackathon 3, Project 2.7

[Film](afm.mp4) · [Captions](captions.vtt)

Everything shown is simulation from the Python digital twin; no instrument data appear. Plots and numbers are the supplied scans in [data/scans.csv](../data/scans.csv); the third-scan prediction error comes from the verifier's additional simulation ([verify.py](../verify.py)). The cantilever cross sections (0:00–0:16.8 and 0:30.7–0:43.2) and the closing force–distance curve (1:43.0–1:56.0) are schematics.

Times mark where each passage starts.

**0:00.4**  Hi, I'm Gabe Graves from Trained Matter. An atomic force microscope maps the surface by dragging a sharp tip across it and recording the height. But when that height trace dips, there are two explanations. The surface is lower there, or it's only softer.

**0:16.8**  Here's a scan with both. It comes from a digital twin written in Python, so this is simulation, not instrument data. At one nanonewton of load, the line shows two dips, each about a nanometre deep. But the sample I gave it has only one pit.

**0:30.7**  Here's why. The tip sits on a cantilever, and feedback moves the scanner to hold its bend constant. Over a soft region the tip sinks in further, the scanner follows it down, and that indentation gets recorded as height.

**0:43.2**  Indentation depends on load, so that's the test. I change one argument in the Python call, the load, from one nanonewton down to an eighth, and scan the same line again.

**0:54.2**  The first dip shrinks, from about a nanometre to a quarter of a nanometre.

**0:58.8**  The second doesn't move at all. Both loads give the same depth, because that one is the real pit.

**1:04.4**  And here's the sample that produced them. The left patch is perfectly flat, but ten times softer than the rim around it.

**1:10.6**  With two loads, I can extrapolate to zero load using a Hertz contact model. That brings the soft patch back level with the rim, to within two picometres.

**1:19.4**  Now the failure. I add a little adhesion between tip and sample, which the Hertz model ignores. At half a nanonewton, the fit predicts the third scan with a maximum error of twenty-three point four picometres.

**1:33.5**  That's small, and the answer is still wrong. The patch comes out three hundred and seventy-eight picometres too low, which leaves a false dip of about three hundred picometres.

**1:43.0**  So on a real instrument, the first experiment is to measure the pull-off force, and put adhesion into the model. In the twin, load and adhesion are Python arguments, so you can find where a test like this breaks before you spend the scan time.
