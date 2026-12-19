"""Make the briefing section "What each option does" from the training code (Task 11, C3).

    python scripts/menu_facts.py --platform split_v2            # print the section
    python scripts/menu_facts.py --platform split_v2 --write    # put it into docs/briefing/briefing.md

Numbers are read from code; the prose is checked by the source hash. The augmentation limits and probabilities are read
from the transform objects that mh3.train.build_augment builds, the loss constants from
mh3.train (FERRITE_WEIGHT, FOCAL_GAMMA, DICE_WEIGHT), the closing kernel from the default
of mh3.train.closing, the parameter counts from the nine smp models (built without a
download), the learning rates and the optimizer from mh3.config, and the epochs per
8 minutes from results/<platform>/speed_table.json when that file exists. The prose is typed: the
section carries a sha256 of the source of train.build_loss, build_augment, closing and train, so
any edit of those functions makes the section stale (tests/test_briefing.py fails) until someone
rereads the prose and reruns --write.

The section states what an option does, never its effect on a score (leakage rule).
--write replaces the text between the two markers in briefing.md; without the markers it
inserts them at the end of section 4, before the next "## " heading after the menu table.

After results/<platform>/speed_table.json is made, tests/test_briefing.py fails until this script is rerun with --write; that is intended.
"""

import argparse
import functools
import hashlib
import inspect
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from mh3 import train  # noqa: E402
from mh3._deps import IGNORE, load_split  # noqa: E402
from mh3.config import FIXED, SEARCH_SPACE  # noqa: E402

BRIEFING = os.path.join(REPO, "docs", "briefing", "briefing.md")
SPLIT = os.path.join(REPO, "data", "splits", "split_v2.json")
START = "<!-- menu-facts:start -->"
END = "<!-- menu-facts:end -->"
HEADING = "### What each option does"
NOT_MEASURED = "The epochs each option trains in the time budget are not measured on this platform yet."

CROP_OPS = ("PadIfNeeded", "RandomCrop")
INTERPOLATION = {0: "nearest neighbour", 1: "linear", 2: "cubic", 3: "area", 4: "Lanczos"}
OPTIMIZER = {"adamw": "AdamW"}


def num(x):
    """A number as the briefing writes it: 2.0 -> '2', 1e-4 -> '0.0001', -0.2 -> '−0.2'."""
    x = float(x)
    text = str(int(x)) if x.is_integer() else f"{x:g}"
    return text.replace("-", "−")


def _range(pair):
    lo, hi = pair
    return f"{num(lo)} to {num(hi)}"


# ---------------------------------------------------------------- augment

def _step_name(t):
    names = {"HorizontalFlip": "horizontal flip", "VerticalFlip": "vertical flip",
             "RandomBrightnessContrast": "brightness and contrast", "Affine": "zoom"}
    name = type(t).__name__
    if name not in names:
        raise ValueError(f"menu_facts.py does not describe the transform {name}: add it")
    return names[name]


def _step_text(t):
    """One plain sentence on what the transform object does, with its own parameters."""
    name, p = type(t).__name__, num(t.p)
    if name == "HorizontalFlip":
        return f"mirrors the field left to right, with probability {p}."
    if name == "VerticalFlip":
        return f"mirrors the field top to bottom, with probability {p}."
    if name == "RandomBrightnessContrast":
        lo, hi = t.contrast_limit
        scale = (f"{np.iinfo(np.uint8).max}, the largest 8-bit pixel value" if t.brightness_by_max
                 else "the mean pixel value of the field")
        return (f"with probability {p}, multiplies every pixel value by one factor from {num(1 + lo)} to "
                f"{num(1 + hi)} (contrast) and adds one shift from {num(t.brightness_limit[0])} to "
                f"{num(t.brightness_limit[1])} times {scale} (brightness). The result is clipped to the 8-bit "
                "range. The label does not change.")
    if name == "Affine":
        if (tuple(t.rotate) != (0.0, 0.0) or any(tuple(v) != (0.0, 0.0) for v in t.shear.values())
                or t.translate_percent is not None or any(tuple(v) != (0, 0) for v in t.translate_px.values())):
            raise ValueError("menu_facts.py describes Affine as a zoom only: describe the rotation, shear or shift too")
        if t.scale["x"] == t.scale["y"]:
            factor = f"a factor from {_range(t.scale['x'])}"
        else:
            factor = f"a width factor from {_range(t.scale['x'])} and a height factor from {_range(t.scale['y'])}"
        drawn = "one factor for both width and height" if t.keep_ratio else "drawn separately for width and height"
        empty = f"the image gets value {num(t.fill)} and the label {num(t.fill_mask)}"
        if float(t.fill_mask) == IGNORE:
            empty += ", so those pixels are ignored"
        return (f"with probability {p}, zooms the field about its centre by {factor}, {drawn}. "
                f"The image is resampled by {INTERPOLATION.get(t.interpolation, t.interpolation)} interpolation, "
                f"the label by {INTERPOLATION.get(t.mask_interpolation, t.mask_interpolation)}. "
                f"Where the zoomed field does not cover the frame, {empty}.")
    raise ValueError(f"menu_facts.py does not describe the transform {name}: add it")


def _augment_lines():
    crop = max(SEARCH_SPACE["crop"])
    per_option, steps = [], {}
    for option in SEARCH_SPACE["augment"]:
        ops = [t for t in train.build_augment({"crop": crop, "augment": option}).transforms
               if type(t).__name__ not in CROP_OPS]
        for t in ops:
            steps.setdefault(_step_name(t), _step_text(t))
        names = ", then ".join(_step_name(t) for t in ops) or "no change"
        per_option.append(f"- `{option}`: {names}.")
    lines = ["**`augment`** changes each training field at random every time it is loaded. "
             "Validation fields are never changed. The steps of an option run in the order given.",
             *per_option, "", "The steps:"]
    lines += [f"- {name}: {text}" for name, text in steps.items()]
    return lines


# ---------------------------------------------------------------- crop

def _crop_lines(split_path):
    lines = ["**`crop`** sets the size of the training window."]
    for c in SEARCH_SPACE["crop"]:
        ops = {type(t).__name__: t for t in train.build_augment({"crop": c, "augment": "none"}).transforms}
        if "RandomCrop" in ops:
            rc = ops["RandomCrop"]
            full = [type(t).__name__ for t in train.build_augment(
                {"crop": c, "augment": SEARCH_SPACE["augment"][-1]}).transforms]
            aug = [i for i, name in enumerate(full) if name not in CROP_OPS]
            order = "before" if not aug or full.index("RandomCrop") < aug[0] else "after"
            lines.append(f"- `{c}`: each time a field is loaded, one random {rc.height} × {rc.width} pixel window "
                         "is cut from it (image and label). Each epoch draws new windows. "
                         f"The cut comes {order} the augment steps.")
        else:
            lines.append(f"- `{c}`: the whole field, no cut.")
    n = len(load_split(split_path)["train"])
    batch = min(FIXED["batch_size"], n)
    drop = n >= batch  # train.py: DataLoader(drop_last=len(train_ds) >= batch)
    steps = n // batch if drop else -(-n // batch)
    text = f"With either crop, each epoch shuffles the {n} training fields and loads {steps} batches of {batch}." 
    if drop and n % batch:
        text += f" The last {n % batch} fields of the shuffled order are left out of that epoch."
    lines += ["", text, "Prediction on the validation fields always uses the whole field."]
    return lines


# ---------------------------------------------------------------- loss

def _loss_lines():
    fw, gamma, dw = num(train.FERRITE_WEIGHT), num(train.FOCAL_GAMMA), num(train.DICE_WEIGHT)
    weights = ", ".join(num(w) for w in SEARCH_SPACE["martensite_weight"])
    return [
        f"**`loss`** is the training loss. Pixels with label {IGNORE} are left out of every term.",
        f"- `ce`: cross entropy per pixel. Each pixel's term is multiplied by the weight of its true class: "
        f"{fw} for ferrite, `martensite_weight` for martensite. The sum is divided by the sum of these weights.",
        f"- `ce+dice`: the `ce` term plus {dw} × the Dice loss.",
        f"- `focal+dice`: the focal term plus {dw} × the Dice loss. The focal term multiplies each pixel's "
        f"weighted cross entropy by (1 − p)^{gamma}, where p is the predicted probability of the true class, "
        "and takes the plain mean over the pixels. There is no separate alpha factor.",
        "- The Dice loss is the multiclass soft Dice loss of smp: for each class, 1 minus the Dice score of the "
        "predicted probabilities over all pixels of the batch, then the mean over ferrite and martensite. "
        "A class with no true pixel in the batch adds 0. It uses no class weights.",
        "",
        f"**`martensite_weight`** ({weights}) is the class weight of martensite pixels in the cross entropy and "
        "focal terms. It does not enter the Dice loss.",
    ]


# ---------------------------------------------------------------- model

@functools.lru_cache(maxsize=None)
def _model_facts():
    """{(arch, encoder): (total params, encoder params, smp class, in channels, classes)}, no download."""
    import torch.nn as nn

    out = {}
    for arch in SEARCH_SPACE["arch"]:
        for enc in SEARCH_SPACE["encoder"]:
            m = train.build_model({"arch": arch, "encoder": enc}, False)
            convs_in = [c for c in m.encoder.modules() if isinstance(c, nn.Conv2d)]
            convs_out = [c for c in m.segmentation_head.modules() if isinstance(c, nn.Conv2d)]
            out[(arch, enc)] = (sum(p.numel() for p in m.parameters()), sum(p.numel() for p in m.encoder.parameters()),
                                type(m).__name__, convs_in[0].in_channels, convs_out[-1].out_channels)
    return out


def _model_lines():
    facts = _model_facts()
    classes = ", ".join(f"`{a}` is smp `{facts[(a, SEARCH_SPACE['encoder'][0])][2]}`" for a in SEARCH_SPACE["arch"])
    ins = {f[3] for f in facts.values()}
    outs = {f[4] for f in facts.values()}
    encs = SEARCH_SPACE["encoder"]
    lines = [
        f"**`arch`** and **`encoder`** pick the network from segmentation_models_pytorch (smp): {classes}. "
        f"Every model has {'/'.join(map(str, sorted(ins)))} input channel and {'/'.join(map(str, sorted(outs)))} "
        f"output classes. The encoder starts from `{FIXED['encoder_weights']}` weights, the rest from random weights.",
        "",
        "Parameters in millions: the whole model (in brackets: the encoder alone).",
        "",
        "| arch | " + " | ".join(f"`{e}`" for e in encs) + " |",
        "|---|" + "---|" * len(encs),
    ]
    for a in SEARCH_SPACE["arch"]:
        cells = [f"{facts[(a, e)][0] / 1e6:.1f} ({facts[(a, e)][1] / 1e6:.1f})" for e in encs]
        lines.append(f"| `{a}` | " + " | ".join(cells) + " |")
    return lines


# ---------------------------------------------------------------- lr

def _lr_lines():
    lrs = ", ".join(num(v) for v in SEARCH_SPACE["lr"])
    opt = OPTIMIZER.get(FIXED["optimizer"], FIXED["optimizer"])
    return [
        f"**`lr`** ({lrs}) is the start learning rate of the {opt} optimizer (weight decay "
        f"{num(FIXED['weight_decay'])}, batch size {FIXED['batch_size']}). Before every step the rate is set to "
        f"lr × 0.5 × (1 + cos(π × t)), where t is the elapsed share of the {num(FIXED['budget_s'])} s training "
        "budget. It starts at lr and falls to near 0 at the end of the budget. There is no warm up.",
    ]


# ---------------------------------------------------------------- postprocess

def _postprocess_lines():
    k = inspect.signature(train.closing).parameters["k"].default
    return [
        "**`postprocess`** changes the predicted labels after prediction. Training is the same for both options.",
        "- `none`: the predicted labels are scored as they are.",
        f"- `closing`: a morphological closing of the predicted martensite: a dilation, then an erosion, "
        f"both with a square {k} × {k} window. A ferrite pixel turns into martensite when the {k} × {k} window "
        f"centred on it and the window centred on each of its {k * k - 1} neighbours all contain martensite. "
        "At the edge of the field a window holds only the pixels inside the field. Martensite pixels stay martensite.",
    ]


# ---------------------------------------------------------------- epochs

def _epoch_lines(platform, speed_table):
    path = speed_table or os.path.join(REPO, "results", platform, "speed_table.json")
    minutes = num(FIXED["budget_s"] / 60)
    if not os.path.isfile(path):
        return ["**Epochs in the time budget.** " + NOT_MEASURED + " Section 5 gives the B0 count."]
    with open(path, encoding="utf-8") as fh:
        table = json.load(fh)
    epochs = table["epochs_per_budget"]
    shown = os.path.relpath(path, REPO).replace(os.sep, "/") if os.path.abspath(path).startswith(REPO) else path
    crops = SEARCH_SPACE["crop"]
    lines = [f"**Epochs in the {minutes} minutes**, measured on {table['device']} (`{shown}`). "
             "Training stops at the time limit, so the epoch count depends on the option.",
             "",
             "| arch | encoder | " + " | ".join(f"crop {c}" for c in crops) + " |",
             "|---|---|" + "---|" * len(crops)]
    for a in SEARCH_SPACE["arch"]:
        for e in SEARCH_SPACE["encoder"]:
            cells = [str(epochs[f"{a}|{e}|{c}"]) if f"{a}|{e}|{c}" in epochs else "not measured" for c in crops]
            lines.append(f"| `{a}` | `{e}` | " + " | ".join(cells) + " |")
    return lines


# ---------------------------------------------------------------- section

def source_hash():
    """sha256 of the code the prose describes: an edit there makes the section stale."""
    src = "".join(inspect.getsource(f) for f in (train.build_loss, train.build_augment, train.closing, train.train))
    return hashlib.sha256(src.encode("utf-8")).hexdigest()


def main(platform: str = "split_v2", speed_table: str | None = None, split_path: str | None = None,
         write: bool = False) -> str:
    """Return the section "What each option does" as Markdown; with write=True also put it into briefing.md."""
    parts = [
        [HEADING, "", "These facts are read from the training code. They say what each option does."],
        _model_lines(), _loss_lines(), _augment_lines(), _crop_lines(split_path or SPLIT), _lr_lines(),
        _postprocess_lines(), _epoch_lines(platform, speed_table), [f"<!-- menu-facts source sha256: {source_hash()} -->"],
    ]
    section = "\n\n".join("\n".join(p) for p in parts) + "\n"
    if write:
        write_briefing(section)
    return section


def write_briefing(section, path=BRIEFING):
    with open(path, encoding="utf-8", newline="") as fh:
        text = fh.read()
    nl = "\r\n" if "\r\n" in text else "\n"
    block = START + nl + section.replace("\n", nl) + END
    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        text = head + block + tail
    else:
        anchor = text.index("| `postprocess` |")
        nxt = text.find(nl + "## ", anchor)
        if nxt < 0:
            text = text.rstrip() + nl + nl + block + nl
        else:
            text = text[:nxt].rstrip() + nl + nl + block + nl + text[nxt:]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)


def cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--platform", default="split_v2", help="results/<platform>/ holds speed_table.json")
    ap.add_argument("--speed-table", default=None, help="path of the speed table (default: results/<platform>/speed_table.json)")
    ap.add_argument("--split", default=None, help=f"split file for the epoch size (default: {os.path.relpath(SPLIT, REPO)})")
    ap.add_argument("--write", action="store_true", help="replace the section in docs/briefing/briefing.md")
    args = ap.parse_args(argv)
    section = main(platform=args.platform, speed_table=args.speed_table, split_path=args.split, write=args.write)
    sys.stdout.reconfigure(encoding="utf-8")
    print(section, end="")


if __name__ == "__main__":
    cli()
