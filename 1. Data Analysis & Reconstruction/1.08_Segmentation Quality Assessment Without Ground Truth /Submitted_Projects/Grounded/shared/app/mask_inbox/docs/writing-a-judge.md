# Writing a judge

Try your own mask-scoring function here. **You do not need this page to use the tool**, because a built-in judge is included.

A judge is one Python function. It gets an image and its masks, and returns the scores. The tool does the rest.

## The smallest one

Save this as `my_judge.py`, in a folder of its own. It shows the format. Its rule is silly on purpose.

```python my_judge.py
def my_judge(image, masks, object, spacing=None):
    """The mask that marks the most is the best."""
    results = []
    for mask in masks:
        marked = float((mask > 0).mean())
        results.append({
            "rank_score": marked,
            "quality": None,
            "pillars": {
                "image_fit": None,
                "physics": {"score": marked, "reason": f"{100 * marked:.0f}% is marked."},
                "disagreement": None,
            },
            "map": None,
        })
    return {
        "masks": results,
        "verdict": {"cautious": "review", "balanced": "review", "lenient": "review"},
        "why": "This judge cannot tell good masks from bad ones.",
    }
```

Check it on a small image that comes with the tool:

```sh
grounded check-judge my_judge.py:my_judge
```

```text output
With 3 masks: ok
With 1 mask: ok
my_judge fits. Its scores count as placeholders
```

Then use it on real files:

```sh
grounded sample my-images
grounded run my-images --object lamella --judge my_judge.py:my_judge
```

`--judge` also works with `grounded`, `grounded serve`, and `grounded view`, but not with `grounded demo`. It accepts built-in judge names as well, which `grounded --help` lists.

## What it gets

| Argument | Is |
|---|---|
| `image` | A NumPy array of grey values, in the type the file has. Two dimensions (height, width), or three for a volume (slices, height, width) |
| `masks` | A list with at least one NumPy array of class numbers, type `uint8`, each with the shape of the image |
| `object` | `"lamella"`, `"vesicle"`, `"placenta"` or `"other"`. It says what the [class numbers](your-folder.md#class-numbers) mean, also if the person's files have others. For `"other"` they are 1, 2 and so on, in the order the person named them |
| `spacing` | The size of a pixel in nanometres, as (height, width), or (slices, height, width) for a volume. `None` if the file does not say, as most do not |

The function never learns the file name or which model drew a mask.

## What it returns

Exactly these three keys:

| Key | Is |
|---|---|
| `masks` | A list with one dictionary for each mask, in the order you got them |
| `verdict` | `accept`, `review` or `reject`, for each of the modes `cautious`, `balanced` and `lenient` |
| `why` | One sentence: why the tool asks a person, or sends the image back |

And for each mask exactly these four:

| Key | Is |
|---|---|
| `rank_score` | A number from 0 to 1 that puts the masks of this one image in order. The highest is the best |
| `quality` | A number from 0 to 1 that means the same for every image, or `None` if you cannot promise that |
| `pillars` | The reasons behind the score, see below |
| `map` | An array with the shape of the mask. A pixel with 0.5 or more is likely wrong. Or `None` |

**The reasons** are `image_fit`, `physics` and `disagreement`. All three must be there, each with a `score` from 0 to 1 and a `reason`, a sentence that a person can check in the image. Or `None`. High is always good, so a high `disagreement` means that the mask agrees with the others.

**The map** says where a person is asked. The tool joins pixels of 0.5 or more into places, and drops the very small ones. With three masks or more, it asks first where over 75% of the other masks say something else. It counts that itself. With one or two masks it asks about the largest places, and without a map about none.

## Rules that are easy to miss

- **Without `quality`, every verdict must be `review`.** This is about the mask with the highest `rank_score`.
- **With one mask, `disagreement` must be `None`.**
- **The modes must fit together.** What `cautious` settles, `balanced` and `lenient` must settle in the same way. What `balanced` settles, `lenient` too.
- **No missing values (NaN),** and no score outside 0 to 1.

`check-judge` checks all of this on one image, with the same code as the tool ([`judgement.py`](https://github.com/will700/mic-hackathon/blob/main/shared/interface/judgement.py)). Run your judge on the sample folder too.

## One that decides

This judge accepts and sends back by itself. Its rule and its limits are invented.

```python deciding_judge.py
import numpy as np

# For each mode: accept from this quality, send back below that one
LIMITS = {"cautious": (0.95, 0.10), "balanced": (0.80, 0.20), "lenient": (0.60, 0.30)}

def deciding_judge(image, masks, object, spacing=None):
    """A pixel is doubtful if the first mask says something else there."""
    results = []
    for mask in masks:
        doubtful = mask != masks[0]
        quality = float(1 - doubtful.mean())
        agree = {"score": quality, "reason": f"{100 * doubtful.mean():.1f}% differs from the first mask."}
        results.append({
            "rank_score": quality,
            "quality": quality,
            "pillars": {
                "image_fit": None,
                "physics": None,
                "disagreement": agree if len(masks) > 1 else None,
            },
            "map": doubtful.astype(np.float32),
        })
    best = max(result["quality"] for result in results)
    verdict = {}
    for mode, (accept, back) in LIMITS.items():
        verdict[mode] = "accept" if best >= accept else "reject" if best < back else "review"
    return {"masks": results, "verdict": verdict, "why": "Compared with the first mask."}

deciding_judge.cuts = LIMITS
```

```sh
grounded check-judge deciding_judge.py:deciding_judge
```

**`cuts`** is optional. When present, the interface draws each mode's threshold beside the score, so match the numbers used in your function. A stricter mode must accept at the same or higher score and reject at the same or higher score. If thresholds vary by image, `cuts` can be a function taking the object name and mask count and returning the limits or `None`.

## Mark it as real

Until you add this line, the page, the tables and the messages call the scores placeholders. Add it when your judge is tested:

```python at the end of my_judge.py
my_judge.placeholder = False
```

From then on, pass `--judge` on every run so the tool does not mix results from two different judges.

## When it goes wrong

- **Errors or invalid return values.** That image routes to human review with the error message, and the rest of the run continues. Run `check-judge` to see the full traceback.
- **Crashes or out-of-memory failures.** Handled the same way as an exception.
- **Hangs.** See [What it cannot do](what-it-cannot-do.md#a-judge-that-hangs).

What your function prints is shown in the terminal.

## Bigger judges

- **Extra packages.** Install them alongside the tool with `uv tool install --with torch "git+https://github.com/will700/mic-hackathon#subdirectory=shared/app"`. NumPy, SciPy, scikit-image, Pillow, and tifffile are bundled.
- **Local imports.** Your judge file can import helper Python files in the same folder.
- **Model loading.** The tool spawns up to 4 worker processes, so load weights lazily on the first call and cache them in a module global. If 4 copies exceed RAM, pass `--workers 1`.
- **Code changes trigger re-judging.** The tool hashes `.py` and `.json` files in your judge folder, but not external weight files, so bump a version constant in your code when weights change.
- **3D volumes.** Test your judge on a small synthetic volume by running `grounded check-judge my_judge.py:my_judge --object vesicle`.
