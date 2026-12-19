# Checking images

Answer the questions about the images that need you, then accept a mask or send the image back. To try it first: `grounded demo`, and click **Tour**.

> Pictures: [Zenodo 24786597](https://doi.org/10.5281/zenodo.24786597), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), made smaller.

## The inbox

![The inbox, with three lists and one row for each image](inbox.webp)

| List | Means | In the result files |
|---|---|---|
| **Needs you** | The tool is not sure, or a file could not be read | `review` |
| **Accepted** | The best mask is used | `accept` |
| **Sent back** | The image or its masks must be made again | `reject` |

The blue button opens the next image. You can start while others are still being judged.

### What comes next

The worst of all waiting images comes first, and a few words beside its name say why. Every fifth one is the image that has **waited longest**. **3 more like it** counts the waiting images of the same scene.

New images never move the list while you look at it: press **Update the list**.

## The error map

![The result of one image: the error map, and what is wrong in words](result.webp)

**Error map,** under the image, shows where the best mask is likely wrong. Grey lines are the borders of the mask.

| You see | Means |
|---|---|
| Red | The other masks disagree there. Light red is half of them, dark red is all of them |
| A white outline with a number | Likely wrong, as most of the others disagree |

Beside the image it says what is wrong. Point at a line to light up its place, or click to go there. With one or two masks the tool [cannot tell](your-folder.md#one-or-two-masks), except for [another object](your-folder.md#another-object).

## Answering a question

![The same place twice, as A and as B, with the buttons beside them](question.webp)

**Which one fits the image better?** One is the mask you are checking, the other is what the other masks have there. Which is which stays secret. They differ only between the white corners.

- **See the image without colour:** hold `P`.
- **Neither fits, name the material:** choose from all materials. **A mix** is for a place with more than one.
- **Neither fits, draw the edge:** for when the edge should be somewhere else.
- **Not sure** is a good answer. The place stays open, and you can come back to it.

**"What is inside the outline?"** comes instead if you have one or two masks, or if the others do not agree.

In a volume, a place that breaks up into very many small pieces is asked last. The less clear places wait behind a button. If none is clear, look for yourself as well: all masks can share a mistake.

**One answer counts for every mask.** The mask that fits your answers best moves to first place.

## The corrected mask

Where a mask does not match your answer, the tool fills that place with your material. Changed places are brighter, with a pencil. **Put back** undoes one, and **Before** shows the mask as it was.

**Accept with my corrections** saves a copy. Your own file is never changed.

- **The whole place gets one material.** For a place with two, choose **A mix**: that changes nothing, like **Not sure**.
- **Flat images only.** Volumes cannot be corrected yet.

## A mistake the tool missed

1. Choose **Mark a mistake it missed** beside the result.
2. Press, hold and follow its edge. Zoom in first if it is small.
3. Say what is inside.

This counts for every mask, like an answer. Click its mark in the image to change or remove it.

## Deciding

| Button | Use it when | Next step in the result files |
|---|---|---|
| **Accept with my corrections** | It is right with your corrections | |
| **Accept mask,** or **Accept without my corrections** | The mask is good enough as it is | |
| **Retake the image** | The image is bad | `image again` |
| **Redo the masks** | The image is fine, the masks are bad | `segment again` |

Your decision always wins, also over an image that the tool accepted or sent back. If you find a mistake in a mask that the tool accepted, the image moves to **Needs you**.

**After a decision your answers are locked.** **Undo decision** opens them again, at any time.

### When the images get worse

While your lab sends images, the inbox can say **New images look worse**. Perhaps the microscope lost its focus. Once closed, it only comes back for a new drop.

It needs one mask for each image, no volumes of vesicles or placenta, and ten images before the drop. [How often it is right](what-it-cannot-do.md#when-it-says-that-images-get-worse).

## Images that look the same

When you accept an image, others of the same scene can open on one screen.

![Six images of one series side by side. Five of them have a tick](same.webp)

1. Look at each mask. Click one to see it large. Hold `P` to see the images without masks.
2. Untick what looks wrong. You check it by itself later.
3. Press the blue button. It accepts the ticked ones.

**Not now** (`N`) skips this scene. The inbox keeps a link to it until your next decision.

- **Nothing is accepted that was not on your screen.** At most five come at once.
- **Each one is a decision of its own,** which you can undo. The result files name the image that led to it.
- **It only comes after you accept the tool's first mask** without corrections. Images you have begun with are not in it, and volumes never are.
- **Look properly.** In our test this halved the work, but only if a person sees most of the bad masks: [What we measured](what-it-cannot-do.md#when-you-accept-several-at-once).

## How often it asks

The menu at the top of the inbox shows how many images each mode would ask you about.

| Mode | The tool |
|---|---|
| **Cautious** | Asks about anything it doubts |
| **Balanced** | Asks when it is not sure |
| **Lenient** | Asks only about the hardest. More mistakes can slip through |

Your own decisions never change with the mode. For volumes with three or more masks, all modes give the same result.

**The limits for lamellae and vesicles are no promise for your own models.** Look through some accepted images before you trust the rest. [The numbers](what-it-cannot-do.md#with-your-own-models)

## Keys

| Where | Key | Does |
|---|---|---|
| Question | `A`, `B` | That one fits better |
| Question | `P` | Hold it to see the plain image |
| Question | `E`, `D`, `U` | Neither and name the material, draw it, not sure |
| "What is inside" | `0` to `4` | The class with that number, as beside each answer |
| "What is inside" | `E`, `X`, `U` | Something else or back, a mix, not sure |
| Result | `C` | Check the places, or look at an open one again |
| Result | `Y` | Accept the mask, corrected if you changed something |
| Result | `D` | Draw around a mistake. `Esc` stops |
| Result | `I`, `M` | Retake the image, redo the masks |
| Image | `+`, `-` | Zoom |
| Image, zoomed in | `←`, `→`, `↑`, `↓` | Move it. Dragging does the same |
| Images that look the same | `P`, `N` | Hold it to see the plain images, not now. No key accepts them |
| Volume | `←`, `→` | One slice back or on. With `Shift`, the arrows move the image |

Everything is saved at once. The files: [Reading the results](reading-the-results.md).
