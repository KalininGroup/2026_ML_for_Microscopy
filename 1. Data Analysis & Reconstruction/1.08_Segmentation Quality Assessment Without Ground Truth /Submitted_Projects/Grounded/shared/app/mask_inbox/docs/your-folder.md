# Your folder

Put your images and masks in one folder like this. The tool only reads them, and never changes them.

## The layout

```text
my-images/
  images/
    grid1.tif
    grid2.tif
  masks/
    model_1/
      grid1.tif
      grid2.tif
    model_2/
      grid1.tif
```

- **One folder in `masks` for each model,** with a name you choose. Three or more are best: [with one or two](your-folder.md#one-or-two-masks), a person decides about every image.
- **A mask has the name of its image.** The types can differ: `grid1.mrc` and `grid1.tif` match.

The result files call an image with its masks a **case**. Its name is the file name without the ending.

## The files

| | Image | Mask |
|---|---|---|
| Size | One flat image for lamellae, one volume for vesicles and placenta. Either for another object | The same as its image |
| Content | One grey value for each pixel. Whole or decimal numbers | One class number for each pixel |

## File types

- **TIFF** (`.tif`, `.tiff`), also compressed, and OME-TIFF with one channel in one file.
- **MRC** (`.mrc`, `.rec`, `.map`). The size of a voxel is read too.
- **PNG** (`.png`), for flat images and masks. An image must be grey. In a mask that stores its colours in a list, the place in the list is the class number.

> **MRC images with TIFF or PNG masks: check that the mask is the right way up.** MRC counts rows from the bottom, most other types from the top, and not every program turns the picture. The tool turns nothing, and shows you the first image before you start. If the mask is upside down, save it as MRC, or turn it with `mask[..., ::-1, :]` in Python.

## Class numbers

You say once for each folder what is in the images. That sets what the numbers in the masks mean.

| Object | What the numbers mean |
|---|---|
| Lamella, `--object lamella` | 0 background, 1 platinum, 2 lamella, 3 crack, 4 vacuum |
| Vesicles, `--object vesicle` | 0 background, 1 vesicle |
| Placenta, `--object placenta` | 0 background, 1 tissue |
| Another object, `--object other:Nucleus` | What you say: see [Another object](your-folder.md#another-object) |

For vesicles and placenta, every number above 0 counts as 1. So 0 and 255 works, and a number for each vesicle too.

## If your numbers are different

Keep your files as they are. When you open the folder, the tool asks what each number means and shows an image in colour.

> **Look at the colours before you start.** The tool cannot know that two numbers are swapped. If a colour is in the wrong place, click **Not right?**

In the terminal, also with `grounded serve`:

```sh
grounded run my-images --object lamella --numbers "1=platinum,2=lamella,3=crack,4=vacuum"
```

- **0 is background,** unless you say something else.
- **Several numbers can mean the same.** Give them the same name, or call them `background`.
- **A number you did not explain** sends the image to you. Open the folder again to explain it.
- **If you change the meaning or the object later,** every image is judged again, and you are asked again about those you decided. Change it back, and your decisions hold again.
- **[Approved](reading-the-results.md#the-approved-masks) and [corrected masks](checking-images.md#the-corrected-mask) keep your numbers.**

## Another object

For anything that is not in the table. Give it a name, and name each number in the masks. Leave a number empty if it is the same thing.

```sh
grounded run my-images --object other:Mitochondrion --numbers "1=Outer membrane,2=Cristae,3=background,4=background"
```

If the masks mark only one thing, leave out `--numbers`. At most 7 names are possible, as more colours are hard to tell apart.

> **You decide about every image,** as nobody has tested how much agreement is enough for your object. The tool puts the masks in order and marks places to look at. [How far to trust the order](what-it-cannot-do.md#another-object)

## One or two masks

The tool finds mistakes by comparing masks, so with one or two it cannot help you much. You decide about each of these images:

| | What the tool still does |
|---|---|
| **One lamella mask** | Puts the images in order, the worst first |
| **Two lamella masks** | Says which one looks better |
| **Vesicles and placenta** | Nothing. No mask comes first, and the images come as they arrived |
| **[Another object](your-folder.md#another-object)** | Puts masks in order, and marks places to look at |

In the first three cases it shows no error map and no places, and says "Look for yourself". **A third mask changes that.** It can come from another model, or from the same model with other settings. [How good the order is](what-it-cannot-do.md#one-or-two-masks)

## If your masks look different

For example, if a file holds probabilities. Adapt the names, and run it with `uv run --with numpy --with tifffile convert.py`.

```python convert.py
import numpy as np, tifffile

chance = np.load("from-my-program.npy")      # a number from 0 to 1 for each pixel
mask = (chance >= 0.5).astype(np.uint8)      # 1 where it is more likely than not
tifffile.imwrite("my-images/masks/model_1/grid1.tif", mask)  # the same name as the image
```

## Check it before you start

Did every image find its masks, and can the tool read them? This judges nothing:

```sh
grounded check-folder my-images --object lamella --picture check.png
```

Then open `check.png`. **If a colour lies on the wrong thing, your numbers mean something else.** No program can find that out for you.

## What goes wrong, and what happens

An image that cannot be judged is never accepted. It waits under **Needs you** with the reason. Correct the file and run the tool again.

| What is wrong | What the tool says |
|---|---|
| No mask has the image's name | There is no mask for this image. |
| The file is damaged, or of another type | The image could not be read. It may be damaged, or not a TIFF, MRC or PNG file. |
| A colour image, or several channels | The image is in colour or has several channels. The tool needs one grey image. |
| Every pixel is the same | The image is blank. Every pixel has the same value. |
| The mask has another size | The mask from model_1 is 80 x 50 and the image is 80 x 60. |
| The mask holds probabilities such as 0.3 | The mask from model_1 does not hold whole class numbers. |
| A number the object does not have | The mask from model_1 uses class number 8. This kind of object has classes 0 to 4, unless you say what your numbers mean. |
| Nothing is marked | The mask from model_1 is empty. Nothing is marked in it. |

If one of several masks is bad, the others are still judged, but a person decides. The inbox names files it left out, such as other types and masks without an image.

## Where results go

Into `results` inside your folder. To choose another place, open **Results go into** before you start, or use `--results`:

```sh
grounded run my-images --object lamella --results elsewhere
```

The tool remembers that place for the next time. You can rename, move or copy your folder, and your decisions stay: a copy opens with all of them, and from then on the two are apart.

## New and changed files

- **While the page is open,** new and changed files are judged by themselves, a few seconds after the last one is saved.
- **Later, run again:** only what is new or changed is judged.
- **You changed a file after your decision:** the image comes back to you, with the reason.
- **A mask you turned down** is never accepted by the tool.
- **A new image needs new masks.** If you replace only the image, a person decides.
- **Judge images as they arrive:** `grounded run --watch`. It waits until the files of an image have stopped changing, and half a minute for missing masks.

## Big volumes

512 × 512 × 512 pixels with 10 masks need about 5 GB of memory and a minute. If a volume is too big for the computer, the tool says so.

The page shows a smaller copy: 768 pixels wide, or 64 slices of 256 pixels. The judge gets the full size.

## The three data sets of the hackathon

These open as they were downloaded, and so do new images in the same layout:

| Data | Folder to open holds |
|---|---|
| Lamella | `data.csv`, and the unpacked images and masks beside it |
| Vesicles and placenta | `image` and `segmentations` |

One command judges all images and ranks all their masks:

```text
grounded run FOLDER --ranking
```

In `FOLDER/results` you find:

| File | Holds |
|---|---|
| `picks.csv` | One row for each image: the mask that comes first, the order of all, and what was wrong with its files |
| `ranking.csv` | One column, `file`: the masks of each image, the best one first. For lamellae with the paths of `data.csv` |
| [`scores.csv`](reading-the-results.md#scorescsv) | The numbers behind it |

For lamellae, `pred_A` to `pred_D` are the masks of the columns `label_A` to `label_D`.

- **A damaged or missing file stops nothing.** The other masks and images are ranked, and the command names each image with a problem at the end.
- **No answer is needed or read.** `key.csv`, which says which mask a person corrected, can be missing. If it is there, the tool does not open it.
- **An empty cell in `data.csv`** means one mask fewer for that image.
- **Other names?** If the images are not called `CryoET001` or `WL001`, add `--object vesicle` or `--object placenta`.
