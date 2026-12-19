# Digital twins (microscope simulators)

A digital twin is software that behaves like a real microscope. Your code moves the probe or beam, changes settings, and gets realistic images back, so you can build and test automated workflows without a lab.

Overview: https://kaliningroup.github.io/mic_hackathon_3/digital_twins/

| Simulator | Who | Microscopes | Links |
|---|---|---|---|
| **DTMicroscope** | UTK | SPM (AFM etc.), STEM | Repo: https://github.com/pycroscopy/DTMicroscope · Notebooks: https://github.com/pycroscopy/DTMicroscope/tree/main/notebooks |
| **TEM-view: "Seeing with Electrons"** | Northwestern | TEM/STEM | App: https://advanced-em.github.io/TEM-view/ · Guides: https://advanced-em.github.io/TEM-view/docs/guides/ |
| **EDMORE playground** | Humboldt Univ. Berlin | Made only for this hackathon | Site: https://ben-mengz.github.io/EDMORE/ · Release v0.4.0: https://github.com/ben-mengz/EDMORE/releases/tag/v0.4.0 |
| **Virtual SEM Simulator** | IINL | SEM | https://virtual-sem-hackathon.bracara-photonics.com/ |

## Notes

- **DTMicroscope** is a Python library with example notebooks and is the easiest to script. It covers SPM, which fits the AFM/SPM prizes.
- **Virtual SEM** runs challenges through its API and **scores them automatically against a hidden ground truth**. That gives a direct, honest measure of how robust a method is.
- **EDMORE** exists only for this event, so fewer teams will know it well.
