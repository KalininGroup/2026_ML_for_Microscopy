# Pipelines

Use the tool as one step in Snakemake, Nextflow or another workflow program: masks go in, the accepted ones go on, the rest waits for a person.

Two small [examples](https://github.com/will700/mic-hackathon/tree/main/shared/app/examples) run on the sample images, one for Snakemake and one for Nextflow.

## The step

```sh
grounded run my-images --object lamella || [ $? -eq 3 ]
```

It opens no page, and ends with one of these numbers. The last part of the line is for bash: with it, a damaged image (3) does not stop your workflow.

| Exit code | Means |
|---|---|
| 0 | Every image has a result. Some may wait for a person |
| 3 | The same, but some images could not be read or judged in full. They wait for a person too |
| 1 | The tool could not do its work. The message says why |
| 2 | The command is written wrong |
| 130 | It was stopped. The same command goes on from there |

## What goes on

Only the folder `my-images/results/approved`: one mask for each accepted image, listed in [`approved.csv`](reading-the-results.md#the-approved-masks). `NOT-COMPLETE.txt` is in it as long as an image waits for a person. If your next step needs every image, let it wait until that file is gone.

## When a person decides

```text
grounded view my-images/results
```

Then run the pipeline again. Nothing is judged twice, so this step takes seconds.

- **Read `approved.csv` again each time.** A person can turn down what the tool accepted.
- **Let the step run again** even if no image changed, as a decision is not a new input file. The Nextflow example shows how.

## Rules that save trouble

- **One step for the whole folder,** not one for each image. Only one run at a time can work in a results folder.
- **Keep the results folder,** as it holds what people said. Put it where the workflow program does not clean up, and name only `approved/approved.csv` as output.
- **Leave images and masks where they are** between runs.
