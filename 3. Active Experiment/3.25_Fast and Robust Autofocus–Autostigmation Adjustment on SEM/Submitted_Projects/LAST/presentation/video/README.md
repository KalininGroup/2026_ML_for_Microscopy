# LAST Explainer Video

The [two-minute video](https://drive.google.com/file/d/1UFBDfG2O_1BD1HSa-jAKj0SMd0ytODR0/view) is a narrated ManimGL animation (1920 × 1080, 30 fps). This folder holds its source. The rendered video is hosted on Google Drive and is not stored in the repository.

This is the post-submission cut from December 18, 2026. The silent cut and cue sheet submitted on December 17 are preserved in the original submission commit, `a28160b`.

## Scenes

| Scene | Content | Data |
| --- | --- | --- |
| `Focus` | A recorded micrograph, a focus sweep through the lattice, and the stigmators | `presentation/assets/cases.json` and frames |
| `SameStart` | Start 231 on `vol_20`: both policies share five scans, then Learned + Reserve stops at scan 5 and LAST stops at the expert setting at scan 24 | case-a events in `cases.json` |
| `Results` | The paired-volume chart and the cap-25 comparison | `presentation/figures/figure-data.json` |
| `DigitalTwin` | Captures of the Digital Twin in Manual and Compare, followed by the credits | `twin-stills/` |

Every episode image and scan count comes from the frozen traces. Frames rendered by the simulator in the two-step margin are labelled as such in `cases.json`.

## Narration

`narration.srt` holds the narration as timed captions. The recording follows the picture cues in the scenes above.

## Rebuild

Use ManimGL 1.7.2 with FFmpeg on the path. The text uses Segoe UI and needs no LaTeX. `LAST_PRESENTATION` defaults to this repository's `presentation/` folder.

```sh
cd presentation/video
manimgl last_video.py Focus SameStart Results DigitalTwin -w -r 1920x1080 --video_dir scenes
printf "file '%s.mp4'\n" Focus SameStart Results DigitalTwin > scenes/concat.txt
ffmpeg -f concat -safe 0 -i scenes/concat.txt -c copy last-silent.mp4
ffmpeg -i last-silent.mp4 -i narration.wav -c:v copy -c:a aac -b:a 192k last.mp4
```

Rendered media stay outside the repository.

## Credits

The SEM images are from [SEM-FASTGym v1.0](https://doi.org/10.5281/zenodo.25042491) under CC BY 4.0. The music is "Trinkets" by Vincent Rubinetti. The animation was written with [ManimGL](https://github.com/3b1b/manim).
