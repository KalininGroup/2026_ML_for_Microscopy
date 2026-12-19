# Engineering decision for the original developer

Adopt E2 height control, median six-setting C2 centering and adaptive 13–14 frame autofocus together for simulator review. In four fresh integrated runs the selected five files passed 60/60 checks with no exceptions. The mean of the four official scores was 0.979848. These are reused development scenes.

The historical height failure was reproduced. Near focus, weak image structure made the initial tilt pair ambiguous. Increasing tilt alone did not fix it. A controlled repeat at fixed Z isolated the benefit of changing defocus. In the combined run, E2 moved the seed 6 residual from +0.54285 to +0.01094 µm. Replacing only C2 or only focus left the baseline failure intact.

In isolated locked regression the new controls passed 60/60 cleanly versus 58/60 cleanly for the originals. Both sets received 60 official passes. Two baseline height exceptions earned credit. The new controls required 191 fewer camera calls and 42.0 fewer timed seconds across the 60 trials. Most savings came from C2, with a measurable but small increase in its mean residual. Focus used fewer frames and reduced the worst observed error from 39.89 to 7.78 nm. E2 can take extra verification images on difficult cases.

Use integrated_skills/ unchanged and retain original/ as rollback. The next priority is the particle detector's narrow margin on seed 10 and the effect of changed stage history on downstream scenes. No final-set or hardware performance is claimed.
