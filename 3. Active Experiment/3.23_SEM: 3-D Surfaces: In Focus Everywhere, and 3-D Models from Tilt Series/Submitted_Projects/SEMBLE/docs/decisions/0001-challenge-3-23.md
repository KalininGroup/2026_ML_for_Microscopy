# 0001: We take challenge 3.23

Date: 2026-12-15. Decided by: Nemanja and the team leader.

## Decision

We work on challenge 3.23 (SEM 3D surfaces): S2 focus stacking with a height map, S3 3D model from tilt series, plus a web app.

## Why

- The data comes from the virtual microscope, so there is no small-dataset problem (challenge 1.22 had one).
- It splits cleanly into three pairs: acquisition, reconstruction, web app.
- The result is visual, which makes a good demo and a good paper figure.
- Earlier option, challenge 2.5, stays as the fallback.

## Known risks

- Instrument time lowers the score, so frame count matters.
- Setup needs EDMORE, and S3 needs an EDMORE branch until its pull request is merged.
- Frames take 5 to 15 seconds each on a 2-core machine.
- The web app and the paper are not scored. They come after S2 works.

## Check at kickoff

Confirm the Miro card still matches the spec linked in `CONTEXT.md`. If the card or the submission rules change, post `HOLD` and tell Nemanja.
