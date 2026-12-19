# Same AFM Image, Different Interaction Depths
Andrea Galesso · ML for Microscopy Hackathon 3 · Challenge 3.5

Two constructed conservative interaction fields have the same nominal 4.00 Å FM-AFM image but peak in different depth bands. This archive rechecks the deposited TipVoxel recordings, the continuous work-contrast certificate and the simulator command clock.

## Reproduce the reported comparison
Use CPython 3.11 or later with assertions enabled. These commands require no third-party packages, network access, instrument SDK or external data.

```sh
(cd TwoDepth && python3 -BIS replay.py)
(cd Transfer && python3 -BIS verify_opening.py && python3 -BIS replay_transfer.py && python3 -BIS forcecheck.py)
```

On the two constructed fields, the two-height and five-height schedules agree at 5.70 and 10.02 simulated seconds per field, including HOME. Both report four correct bands and one abstention on five additional synthetic fields. The work is a chord-relative contrast from energies weighted by the finite-amplitude FM tip kernel, under the curvature and calibration assumptions in the paper. These are simulator recordings, not a laboratory timing or chemical-identification result.

Acquisition scripts are supplied for inspection. Running a fresh acquisition is optional and needs a separately obtained TipVoxel 1.1.0 release by Yunus Emre Dogan; the simulator and its source are not included. No raw experimental data are needed or included. The paper's separate experimental example cites Dogan, Zahl, Altman and Schwarz, DOI 10.5281/zenodo.25105350.

See [PROJECT-NOTES.md](PROJECT-NOTES.md) for prior work and contributions, and the two subdirectory READMEs for settings, checks and limitations.
