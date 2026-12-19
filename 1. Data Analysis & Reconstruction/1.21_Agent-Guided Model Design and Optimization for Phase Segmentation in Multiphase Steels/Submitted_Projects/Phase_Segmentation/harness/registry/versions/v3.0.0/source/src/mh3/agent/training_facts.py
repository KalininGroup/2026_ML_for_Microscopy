"""Training facts for the agent (plan Task 7, C1): epochs, training curve, expected epochs.

    from mh3.agent.training_facts import training_curve, expected_epochs, load_speed_table
    training_curve("results/runs/<run_id>")
    # {"epochs": 148, "loss_at": {"25%": 0.1744, "50%": 0.1127, "75%": 0.0759, "end": 0.0693}}
    expected_epochs(config, load_speed_table("results/split_v2/speed_table.json"))  # 148 or None

train.py writes one line per epoch into train.log (stdout of the training subprocess):

    epoch 37 steps 629 loss 0.1744 t 121/480s

loss is the mean of the last 50 step losses, t the training seconds so far (rounded to whole
seconds) over the time budget. After the last epoch line scripts/train.py prints train_meta.json
into the same log; those lines and any warning are skipped. Nothing here ever raises on a bad log.

The speed table (scripts/speed_table.py) holds the epochs each arch|encoder|crop combination trains
in the 8 minute budget on one platform: {"device": str, "epochs_per_budget": {key: int or null}}.
"""

import json
import math
import os
import re

from mh3.config import validate_config

LOG_LINE = re.compile(r"^epoch (\d+) steps (\d+) loss (\S+) t (\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)s$")
CURVE_POINTS = (("25%", 0.25), ("50%", 0.50), ("75%", 0.75))


def parse_train_log(path):
    """Epoch lines of a train.log as dicts {epoch, steps, loss, t, budget}. [] if the file is missing."""
    rows = []
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return rows
    for line in lines:
        m = LOG_LINE.match(line.strip())
        if not m:
            continue
        try:
            row = {"epoch": int(m.group(1)), "steps": int(m.group(2)), "loss": float(m.group(3)),
                   "t": float(m.group(4)), "budget": float(m.group(5))}
        except ValueError:
            continue
        rows.append(row)
    return rows


def training_curve(run_dir):
    """Epochs and the loss at 25, 50 and 75 % of the training time and at the end. None without a curve.

    epochs is the last epoch number in the log (the same number train_meta.json records; the last
    epoch is usually cut short by the time budget). Each loss_at value is the loss of the logged line
    whose time is nearest to that share of the budget.
    """
    rows = parse_train_log(os.path.join(run_dir, "train.log"))
    if not rows:
        return None
    budget = rows[-1]["budget"] or rows[-1]["t"] or 1.0
    loss_at = {}
    for name, share in CURVE_POINTS:
        nearest = min(rows, key=lambda r: abs(r["t"] - share * budget))
        loss_at[name] = nearest["loss"]
    loss_at["end"] = rows[-1]["loss"]
    return {"epochs": rows[-1]["epoch"], "loss_at": loss_at}


def speed_key(config):
    """'arch|encoder|crop' of a config; missing settings come from B0. Raises ValueError for a bad config."""
    cfg = validate_config(config)
    return f"{cfg['arch']}|{cfg['encoder']}|{cfg['crop']}"


def expected_epochs(config, table):
    """Epochs in the 8 minute budget for this config's arch, encoder and crop, from the speed table.

    None when there is no table, the table has no such key, or that combination failed.
    """
    if not isinstance(table, dict) or not isinstance(table.get("epochs_per_budget"), dict):
        return None
    try:
        key = speed_key(config)
    except (ValueError, TypeError):
        return None
    value = table["epochs_per_budget"].get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return int(value)


def load_speed_table(path):
    """The platform's speed_table.json as a dict, or None when it is missing or unreadable."""
    try:
        with open(path, encoding="utf-8") as fh:
            table = json.load(fh)
    except (OSError, ValueError):
        return None
    return table if isinstance(table, dict) else None
