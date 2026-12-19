# Two-minute video

Shot list in brackets. About 300 spoken words, two minutes at a brisk pace. The figures are in `docs/`; the last shot is the "Calibration (3.7)" tab of the Referee Court page (<https://tammy357.github.io/microscopy-challenge-3.9/court/>, or `cd docs && python3 -m http.server 8000` in the 3.9 repository, then <http://localhost:8000/court/>).

---

**[Screen: the top row of `docs/fit.png`, the three mystery images]**

Here is half a megabyte of images from a mystery microscope: a focal series of gold, a diffraction pattern, and a dark-field image of strontium titanate. The job: recover eleven hidden settings.

**[Screen: all of `docs/fit.png`]**

I fit every image pixel by pixel against TEM-view, using the data's own counting noise. What is left over is pure noise in all three.

**[Screen: left panel of `docs/identifiability.png`]**

Before fitting, I predicted from the twin's code that chromatic aberration and energy spread can't be separated: TEM-view only uses them through the focal spread. It held. Along this curve the images are identical, so we report the focal spread and submit the point with the best expected score.

**[Screen: `docs/cache.png`]**

Then my own synthetic test caught a trap. TEM-view caches its atomic potentials with the pixel size rounded, so in one session the same settings can give a different image, depending on what came before. That's the red staircase. With a fresh twin for every value, the minimum sits right on the truth.

**[Screen: `docs/synthetic.png`]**

With that fixed, the magnification comes back to a few parts per million, and the uncertainties match the real errors.

**[Screen: `docs/trackb.png`]**

For real data, I used the organisers' graphene video, with carbon bonds as the ruler. The frames cover 8.1 nanometres, not the 16 they're labelled with. The scan distortion changes from frame to frame, and TEM-view can't match this microscope's sharpness or its silicon contrast at any setting.

**[Screen: `docs/crossexam.png`]**

Last, my repaired twin from the other entry stood in for a microscope with the missing physics. Calibrated with TEM-view as shipped, the geometry comes back right, but the focal spread comes out two and a half times too large, and the misfit gives it away.

**[Screen: the Referee Court page, Calibration tab, moving the slider along the curve]**

So with this twin, trust the geometry and check the coherence. Every value comes with an uncertainty in a calibration certificate, and you can walk along that curve yourself.
