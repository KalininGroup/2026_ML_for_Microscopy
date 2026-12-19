# The tool

To use Grounded, read [the user docs](mask_inbox/docs/README.md). This page is for developers working on the codebase.

```sh
uv run shared/app/run.py demo              the same as grounded demo, from this copy of the code
uv run shared/app/test_app.py              all checks, about two minutes. Needs no data
uv run shared/app/test_app.py docs         only the checks with "docs" in their name
uv run shared/app/test_browser.py chrome shots     opens the sample in your Chrome and answers a question
uv run shared/app/loop/run.py              a lab's whole loop on one screen. The microscope and the models are replayed, the tool in the middle is real
```

## Architecture

| File | Responsibility |
|---|---|
| `run.py`, `mask_inbox/cli.py` | Command-line interface |
| `mask_inbox/readers.py` | Loads TIFF, MRC, and PNG folders plus the challenge dataset layouts |
| `mask_inbox/judge/v7/` | Default judge, with `lamella.py` for 2D images, `volumes.py` for vesicles and placenta, and `general.py` for other objects |
| `mask_inbox/judge/v5/` | Previous judge, whose thresholds and shared checks v7 reuses |
| `../interface/judgement.py` | Judge output schema and validator |
| `mask_inbox/judging.py` | Reads one image, runs the judge, validates output, finds review spots, and saves results |
| `mask_inbox/results.py`, `approved.py`, `exports.py` | Manages the results directory, approved masks, and exports |
| `mask_inbox/upnext.py` | Orders waiting images for human review |
| `mask_inbox/models.py` | Summarises recurring mistakes per model |
| `mask_inbox/correct.py` | Applies human corrections to a mask |
| `mask_inbox/server.py`, `web/` | Local HTTP server and plain JavaScript interface with no build step |
| `mask_inbox/lab.py` | Receives images from external lab software and sends decisions back |
| `mask_inbox/docs/` | Documentation pages whose code blocks are executed by the test suite |
| `judge_numbers.py` | Benchmarks a judge on the challenge datasets and updates `card.json` |
| `demo/` | Builds the static browser demo |
| `examples/`, `server/` | Snakemake and Nextflow pipelines plus a Docker setup for a lab server |

## Guarantees

Each guarantee below has an automated test in `test_app.py`.

- **Failures never auto-accept.** Damaged files, mismatched shapes, empty masks, and judge crashes always route to human review.
- **Human decisions override the judge.** A person's decision stays locked as long as the image and its masks remain unchanged.
- **Unapproved masks stay out of `approved/`.** While any image still awaits review, `approved/` keeps `NOT-COMPLETE.txt` in place.
- **The judge is blind to model names.** It receives mask arrays without model identifiers.
- **Input files stay read-only.** The tool never modifies source images or masks.
- **Data stays local by default.** Nothing leaves the machine unless you configure a lab webhook or remote server.

To plug in a custom judge, see [Writing a judge](mask_inbox/docs/writing-a-judge.md).
