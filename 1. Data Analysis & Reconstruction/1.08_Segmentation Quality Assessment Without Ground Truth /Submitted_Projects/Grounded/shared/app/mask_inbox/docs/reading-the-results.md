# Reading the results

There are two ways to take results out:

- **The live folder, for software.** The `results` folder inside your opened directory updates after every decision, with accepted masks in `results/approved`.
- **[An export](reading-the-results.md#exports), for sharing.** An export saves a frozen copy of the images and decisions you choose.

| File | Holds |
|---|---|
| `approved/` | One mask for each accepted image, [ready to use](reading-the-results.md#the-approved-masks) |
| `exports/` | Your [exports](reading-the-results.md#exports) |
| `decisions.csv` | One row for each image: what was decided, and which mask to use |
| `scores.csv` | One row for each mask: rank, score and reasons |
| `answers.jsonl` | Every human answer and decision. Keep this file because it is the only copy |
| `run.json` | Everything the page displays, formatted for scripts |
| `seen.jsonl` | Records which image each mask belonged to. Keep this file so the tool detects reused masks on a new image |
| `corrected/` | Copies of accepted masks [with a person's corrections](checking-images.md#the-corrected-mask) |
| `cases/` | Files for the page |
| `exports.jsonl` | What each export held, so that the next one knows what is new. Do not delete it |
| `messages.jsonl` | Only in a lab: every [message](receiving-decisions.md), and which ones arrived |

A **case** is one image together with its masks. The examples on this page come from the sample:

```sh
grounded sample my-images
grounded run my-images --object lamella
```

## The approved masks

Give `results/approved` to your next program. It holds one mask for each accepted image, with the name of the image: `images/img_0159.tif` becomes `approved/img_0159.tif`. If a person corrected the mask, it is the corrected one. An MRC or PNG mask keeps its own ending.

- **It follows every decision,** a moment later.
- **`NOT-COMPLETE.txt`** is there as long as something is missing, and says what. When it is gone, every image has an outcome.
- **`approved.csv`** says where each mask comes from.

```csv my-images/results/approved/approved.csv
file,case,source,accepted_by,corrected
img_0159.tif,img_0159,model_1,tool,False
```

| Column | Meaning |
|---|---|
| `file` | The mask in this folder |
| `case` | The image's file name without its ending |
| `source` | The folder name of the model that drew it |
| `accepted_by` | `tool` or `person` |
| `corrected` | `True` if a person corrected it |

The files are copies, so your own masks stay as they are. If a program changes a file here, the tool moves it to `results/not-approved` and puts the accepted mask back.

If you changed your own files since the last run, run the tool again first. It then checks which decisions still hold.

## Exports

On the page, click **Export**, choose which images and what, and press **Export**. Or type:

```sh
grounded export my-images --to my-export
```

Without `--to`, it goes to `my-images/results/exports`, in a folder named after the day and time.

**Which images**

| On the page | In a terminal | Holds |
|---|---|---|
| **New since the last export** | nothing to add | Every image whose decision is new, changed or taken back |
| **All** | `--all` | Every image with a decision |
| **From a day to a day** | `--since 2026-12-16 --until 2026-12-17` | What was decided on these days |

- **If images keep coming,** always export what is new. The exports together then hold every decision once, also if somebody decides while you export.
- **The last export** is the last one that held the same things. If you took only pictures yesterday, masks count as not exported yet.
- **The tool cannot know whether you still have an export.** If you lost one, export all.
- **Images that still need you** are left out. Only a ranking of all images holds them too.

**What**

| On the page | After `--what` | Holds |
|---|---|---|
| **Approved masks** | `masks` | `masks/approved`: the accepted masks, in your file type and with your class numbers |
| **Decisions** | `decisions` | `decisions.csv`, and `answers.csv` if a person answered about places |
| **Ranking and scores** | `ranking` | `ranking.csv`: one column, `file`, with the best mask first for each image. Also without an export: `grounded run my-images --ranking` saves it in `results`. `scores.csv`: [the numbers](reading-the-results.md#scorescsv) |
| **Error maps** | `error-maps` | `error-maps`: [where each mask may be wrong](reading-the-results.md#error-maps) |
| **Pictures** | `pictures` | `pictures`: [each mask in colour](reading-the-results.md#pictures-to-look-at) |
| **Images** | `images` | `images`: your own images, for the accepted masks |

Without `--what` you get masks and decisions. Put a comma between several: `--what masks,images`.

Each export also has a `README.txt` that says in words what it holds and what not, and `export.json` with the same for programs. An export with masks and images [opens in this tool](your-folder.md) like any folder. To train a model only on masks that a person accepted, choose **Only those a person checked**, or add `--checked`.

### What changed

`decisions.csv` in an export has the columns of [the live one](reading-the-results.md#decisionscsv) without `looks_like`, and three more:

| Column | Meaning |
|---|---|
| `change` | `new`, `changed`, or `taken back`: an earlier export held a mask of this image. Do not use it any more. Empty if nothing changed |
| `decided_at` | When the decision was made |
| `file` | The mask in this export |

`corrected` is `True` or `False` there. The list of earlier exports on the page says how many of their decisions changed since.

To ingest sequential exports, read each row, copy `file` when present, and delete your copy when `change` is `taken back`.

## Error maps

An export can hold them. To make them in a run, type:

```sh
grounded run my-images --error-maps best
```

In `results/error-maps` you find the doubt of the page in three forms:

| Form | Use it to | File |
|---|---|---|
| **Places** | Read what may be wrong, in a spreadsheet | `places.csv`, for all images together |
| **Pixels** | Work with positions and values | `img_0022.csv.gz`, one for each image |
| **TIFF** | Open it in Fiji or napari, or compare it with a mask | `img_0022.tif`, with the size of the image |

`error-maps.csv` lists the files.

**The doubt goes from 0 to 1, and high is bad.** Nothing lies between 0 and 0.5, as the tool marks a pixel only from 0.5 on. The number puts pixels in order. It is not a chance in percent.

### Places

One line for each place, with the number it has on the page:

```csv my-images/results/error-maps/places.csv
case,mask,source,place,slice,x0,y0,x1,y1,size,value,mask_says,others_say
img_0022,2,model_2,1,1,352,346,441,372,1022,0.98,Lamella,Platinum
```

`x0` to `y1` is the box around the place, in pixels of the original image. `size` is its area in pixels, and `value` the mean doubt in it. `others_say` is empty if the other masks do not agree.

### Pixels

One line for each pixel in doubt. Python, R and many other programs read the compressed files as they are:

```text
case,source,slice,y,x,value
img_0022,model_2,1,0,498,1.00
```

`x` and `y` count from 0, and slices from 1. For a volume there is one line for each small block of the map, with its first pixel.

### TIFF

0 means no doubt, and 130 to 255 represents the 0 to 1 doubt value multiplied by 255. Run this script with `uv run --with tifffile --with imagecodecs map.py`.

```python map.py
import tifffile

doubt = tifffile.imread("my-images/results/error-maps/img_0022.tif") / 255  # from 0 to 1, and high is bad
print(doubt.shape, f"{(doubt > 0).mean():.1%} of the pixels are in doubt")
```

### Good to know

- **Which mask gets a map.** By default, the tool writes a map for the accepted mask or the top-ranked mask. Pass `--error-maps all` to save one for every mask.
- **Updated after review.** Any place you already reviewed drops to 0 doubt.
- **Generated on demand.** Saved error maps do not update after later decisions.

## Pictures to look at

The masks in `approved` look black in most programs, as their pixels hold the numbers 1 to 4. To look at them, export **Pictures**, or make them in a run:

```sh
grounded run my-images --pictures best
```

This makes one PNG for each image in `results/pictures`: the mask in colour beside the error map. Of a volume it shows three slices. `--pictures all` makes one for every mask.

## decisions.csv

```csv my-images/results/decisions.csv
case,outcome,decided_by,mask,next_step,tool_said,mode,placeholder_scores,source,corrected,looks_like
img_0022,review,,,,review,balanced,False,,,
img_0159,accept,tool,1,,accept,balanced,False,model_1,,
```

| Column | Meaning |
|---|---|
| `case` | The image's file name without its ending |
| `outcome` | `accept`, `review` (waits for a person) or `reject` (sent back) |
| `decided_by` | `tool` or `person`. Empty while it waits for a person |
| `mask` | The number of the accepted mask, as the page shows it |
| `next_step` | After `reject` by a person: `image again` or `segment again`. The tool cannot tell which, so it leaves this empty |
| `tool_said` | What the tool alone would do: `accept`, `review` or `reject` |
| `mode` | How often the tool asks: `cautious`, `balanced` or `lenient` |
| `placeholder_scores` | `True` only with a [judge of your own](writing-a-judge.md#mark-it-as-real) that is not marked as real: do not use its scores |
| `source` | The folder name of the accepted mask, for example `model_3` |
| `corrected` | The corrected copy inside the results folder, if a person corrected the mask |
| `looks_like` | The image it was accepted beside, as [they look the same](checking-images.md#images-that-look-the-same) |

An image that is not judged yet has no row.

## scores.csv

The best mask of each image comes first.

```csv my-images/results/scores.csv
case,rank,mask,source,rank_score,quality,places_to_check,placeholder_scores,image_fit,physics,disagreement
img_0127,1,2,model_2,100.0,89.1,2,False,75.0,98.6,99.7
img_0127,2,1,model_1,50.0,98.8,2,False,50.0,100.0,99.8
img_0127,3,3,model_3,25.0,96.5,2,False,25.0,100.0,99.7
```

| Column | Meaning |
|---|---|
| `case` | The image |
| `rank` | 1 is the best mask of this image, for the tool alone. Your answers do not change it. Equal masks share a rank, and [where there is no order](your-folder.md#one-or-two-masks) all have 1 |
| `mask`, `source` | The mask's number on the page, and its folder name |
| `rank_score` | 0 to 100. It only puts the masks of **one** image in order |
| `quality` | 0 to 100. It means the same for every image. Empty if the tool cannot tell. This is the score on the page. A volume is accepted by how much its masks overlap, so one that needs you can have 100 here, and the page then names that limit |
| `places_to_check` | How many places in this mask the tool doubts, at most 24 |
| `placeholder_scores` | As in `decisions.csv` |
| All columns after that | One for each reason, 0 to 100, higher is better. Empty if it could not be worked out |

**Take care which number you sort by:**

- **Picking the best mask for one image.** Sort by `rank`. The top-ranked mask can have a lower `quality` than the second mask, as in the example above.
- **Finding the worst images.** Filter to rank 1 rows and sort by `quality`, lowest first.

The two numbers come from different checks. Quality reflects agreement, where 80 means 80 in 100 tested masks with that agreement level were good. See [how the judge ranks masks](what-it-cannot-do.md#how-good-it-is).

The names of the reasons come from the judge and can change, so let your software read the columns by name. Today they are `image_fit` (fits the image), `physics` (right shape) and `disagreement`. A **high** `disagreement` means that the mask agrees with the others.

## What a person answered

An export with decisions also holds `answers.csv`, if a person answered about places. It has one row for each place: the slice, the box around it in pixels of the original image, what the mask says there and what the person says.

## For programs

- **What happened, as JSON:** `grounded run my-images --json` prints one JSON object at the end, and everything else on stderr:

| Field | Holds |
|---|---|
| `status` | Read this first: `finished`, `stopped`, `timeout` or `failed` |
| `accept`, `accepted` | How many files are in `approved`, and their names |
| `held_back` | How many images were accepted, but their mask is not in `approved`, for example as its file changed |
| `sent_back` | Each image with its `next_step`: `image again`, `segment again`, or `null` if the tool sent it back. With `"unchanged": true`, it was sent back already when this command started, and its files are still the same |
| `waiting`, `open` | The images that need a person, and the command that opens them |
| `problems` | Why a file could not be judged, why a mask is held back, and each `file` in `approved` that did not come from this tool |
| `mode` | How often the tool asks, as you last set it |
| `error_maps`, `pictures` | The folders with those files, if you asked for them |

- **Wait for human review.** Running `grounded my-images --object lamella --wait` opens the browser if any image needs review, exits 10 seconds after the last decision, and prints the JSON summary. Pass `--timeout 2h` to cap the wait at two hours. Closing the browser tab does not stop the process, while clicking **Hand back now** exits early with `status` set to `stopped`.
- **Next round.** Write new masks or images for rejected cases under the same filenames and run the same command again. Only changed cases are judged and reviewed.
- **Exit codes.** See [Pipelines](pipelines.md#the-step). With `--exit-code`, the command also returns 3 when images await review.
- **During a run,** a program sees the old table or the new one, never half of one.
- **A name that starts with `=`, `+`, `-` or `@`** gets a `'` in front in the tables, or a spreadsheet would run it as a formula.
- **On Windows,** close the tables in Excel while the tool runs, or it cannot update them.
