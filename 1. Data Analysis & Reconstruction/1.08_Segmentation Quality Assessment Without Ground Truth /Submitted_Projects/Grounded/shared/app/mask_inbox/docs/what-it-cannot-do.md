# What it cannot do

What Grounded measures, where its limits are, and how it handles your data.

## It does not know the right answer

Grounded looks for disagreements and structural issues across candidate masks. If every model makes the same mistake, the tool cannot see it.

An **Accept** means the top mask passed the threshold for the chosen mode and no clear error stood out. It does not guarantee pixel-perfect accuracy, and it is not a substitute for human review unless `decided_by` says `person`.

## How good it is

On the labelled hackathon datasets, in **Balanced** mode:

[How good the judge is](https://github.com/will700/mic-hackathon/tree/main/shared/app/mask_inbox/judge): the tool shows the numbers here, from the file `card.json` of the judge.

Keep in mind on new data:

- **Small validation sets for volumes.** Only 5 vesicle volumes and 2 placenta volumes have published ground truth.
- **Shared model mistakes.** If every candidate mask makes the same error, agreement-based checks cannot catch it.
- **Image resolution.** Lamella checks were calibrated on images around 1,500 pixels wide; heavily downscaled images can behave differently.
- **Different models.** Auto-accept thresholds calibrated on the challenge models do not automatically transfer to new models. See [the next section](what-it-cannot-do.md#with-your-own-models).

Spot-check a small set of images with known answers before relying on auto-accept on a new dataset.

## With your own models

Auto-accept thresholds were calibrated on the hackathon masks. When we ran them on masks from models we trained ourselves:

[The judge with other models](https://github.com/will700/mic-hackathon/tree/main/shared/app/mask_inbox/judge): the tool shows the numbers here, from the same file.

For lamellae, a mask counts as bad if more than 0.4% of its pixels are wrong (worse than three quarters of the challenge masks). For volumes, a mask counts as bad if overlap with the consensus falls below the reference threshold.

When using your own models, review a sample of accepted images before trusting auto-accept on the rest.

## When you accept several at once

In simulations of the [images that look the same](checking-images.md#images-that-look-the-same) screen with one mask per lamella image:

| | Checking one by one | With this screen |
|---|---|---|
| **Images checked one by one** | 100 in 100 | 54 to 58 in 100 |
| **Bad masks among all accepted** | 4 in 100 | 5 in 100 (up to 9 on harder sets) |

This assumes the reviewer spots 7 of 10 bad masks in the strip, measured on 132 lamella images across 42 scenes using v5 scores. Spotting fewer lets more bad masks through.

## When it says that images get worse

Tested on real mask score streams with and without quality drops for [this warning](checking-images.md#when-the-images-get-worse):

| | Lamella | Vesicles in nerve cells |
|---|---|---|
| **False alarm in a steady stream** | 8 in 100 | 2 in 100 |
| **Finds a drop that lasts** | 80 in 100 | 73 in 100 |
| **Finds eight bad images in a row** | 72 in 100 | 82 in 100 |

This applies to single-mask runs with scores (not `--object vesicle` or `placenta`) and typically takes 5 to 14 images to trigger. No warning does not guarantee nothing has shifted.

## One or two masks

Comparing masks requires at least three candidates. With one or two masks, Grounded routes every image to a person, and shows no error map or marked places for lamellae, vesicles, or placenta.

- **Lamellae.** Single and paired masks still receive an order. Scored one mask at a time across the 132 development images, the judge separated the worst quarter of masks at 0.90 AUC (0.5 is chance, 1 is perfect), and ranked the better mask first in 80% of pairs.
- **Vesicles and placenta.** One or two masks receive no order, because reliable ranking for these volumes depends on comparing three or more masks.

## Another object

For an [object other than lamella, vesicle, or placenta](your-folder.md#another-object), a person decides every image. Measured on v5 (AUC for spotting the worst quarter of masks, where 0.5 is chance and 1 is perfect):

| | One mask | All 8 or 10 masks |
|---|---|---|
| **Vesicles in nerve cells,** 55 volumes | 0.91 | 0.97 |
| **Mitochondria,** 21 volumes | 0.75 | 0.83 |
| **Cell nuclei,** 120 flat images | 0.86 | 0.88 |

With three or more masks, the order reflects mask agreement. With one or two masks, it checks for disconnected fragments and borders that miss image edges, which works best on clear boundaries and can miss a clean mask placed in the wrong region.

## What it leaves to other tools

- **Fine drawing on masks.** It can [fill a place with another material](checking-images.md#the-corrected-mask). There is no brush, and volumes cannot be corrected.
- **Making masks,** or choosing a model for you.
- **Saying why an image failed.** It cannot tell whether the image or the masks are to blame.
- **Other file types.** It reads [TIFF, MRC and PNG](your-folder.md#file-types). For OME-Zarr, save each image as one file first.

## One person at a time

There are no accounts, and the files say `person`, not who. Two windows on the same results work, but the tool is not made for a team.

## A judge that hangs

A judge has no time limit. After a minute without news, the page and the terminal name the image it is on. Stop the tool and start it again to resume from that image.

## Who can see what

- **Your images and masks** stay on your computer. The tool sends them nowhere.
- **Nothing is downloaded.** After the install, the tool works without the internet.
- **The page** opens only on the same computer, or [through SSH](on-a-lab-computer.md#open-the-page-from-your-desk). Everyone who is logged in there while the tool runs can see it, decide, and change the lab's address.
- **Decisions leave the computer only if you ask for it,** [with `--notify` or on the page "Connect your lab"](receiving-decisions.md). A message holds the image's name and the decision, and no picture.
- **Other computers can send images only after you let them in,** on the page "Connect your lab" or with [`--listen`](sending-images.md#from-another-computer) and a password. They see no picture and no page.
- **The connection to that second address is not encrypted.** [Tailscale or an HTTPS server](sending-images.md#from-somewhere-else) solves that.
- **The address after `--notify`** is visible to other users of the same computer, in the list of running programs. To avoid this, set it on the page, or in `GROUNDED_NOTIFY`.

## What differs between computers

Everything else works the same on a Mac, Windows and Linux, with the same scores for the sample.

- **Windows and Excel.** An open CSV file in Excel does not update until you close it, though your answers are still saved.
- **Windows path limits.** Keep your folder path under about 200 characters so the tool can save files.
- **Linux without a desktop.** Without a graphical desktop or Tk support, **Choose a folder** cannot open a file dialog, so type the path directly.
- **Non-UTF-8 filenames on Linux.** The tool skips those files and lists them in the inbox.
- **Python 3.15.** A required dependency does not support Python 3.15 yet, so `uv` selects an older Python version automatically.

## Without a mouse or without seeing the image

- **Drawing needs a mouse, a pen or a finger.** Everything else works with the keyboard.
- **Visual inspection.** Questions require inspecting microscopy images directly; keyboard navigation works throughout, except for freehand drawing.
