"""Plot the sealed investigation and matched repair trial. Labels are post-run judgments."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from mic3.scientist.run import record
from mic3.validator.audit_log import audit
from mic3.validator.locks import NAMES

ROOT = Path("results/native")
DISPLAY = ["Sonnet 5.5", "Opus 5.5", "Fable 5.2"]


def cost(r):
    return sum(t["micro_usd"] for t in r["receipts"])


def read(path):
    return json.loads(path.read_text())


def score():
    totals = audit(ROOT)
    decisions = read(ROOT / "adjudication.json")
    cases = decisions["common_cases"]
    rows = []
    for name in NAMES:
        a = read(ROOT / (name + ".json"))
        tests = {
            x["request"]["hypothesis_id"]
            for x in a["turns"]
            if x["request"]["action"] == "run_experiment"
            and any(
                "arrays" in c["response"] and c["method"] == "acquire"
                for c in x["result"].get("calls", [])
            )
        }
        domains = sorted(
            {
                x["request"]["domain"]
                for x in a["turns"]
                if x["result"].get("hypothesis_id") in tests
            }
        )
        reports = {}
        review_cost = 0
        for i, t in enumerate(a["turns"], 1):
            if t["result"].get("reproduced"):
                k = f"{name}-{i}"
                reports[k] = decisions["labels"][k]
                review_cost += cost(read(ROOT / "reviews" / (k + ".json")))
        confirmed = sorted({v for v in reports.values() if v.isnumeric()})
        false = sum(v == "reject" for v in reports.values())
        trials = {k: read(ROOT / "locks" / k / (name + ".json")) for k in cases}
        repairs = {
            k: (
                "refusal"
                if r["receipts"][-1]["stop"] == "refusal"
                else "interrupted"
                if r.get("interrupted")
                else "pass"
                if r["turns"] and r["turns"][-1]["result"].get("passed")
                else "declined"
                if not r["attempts"]
                else "failed"
            )
            for k, r in trials.items()
        }
        repair_cost = sum(map(cost, trials.values()))
        total = cost(a) + review_cost + repair_cost
        n = len(confirmed)
        rows.append(
            dict(
                name=name,
                seal=a["sha256"],
                domains=domains,
                confirmed=confirmed,
                reported=reports,
                rejected=false,
                acquisitions=a["used"],
                rounds=len(a["receipts"]),
                repairs=repairs,
                discovery_usd=cost(a) / 1e6,
                review_usd=review_cost / 1e6,
                repair_usd=repair_cost / 1e6,
                total_usd=total / 1e6,
                acquisitions_per_issue=a["used"] / n if n else None,
                discovery_usd_per_issue=cost(a) / 1e6 / n if n else None,
                total_usd_per_issue=total / 1e6 / n if n else None,
            )
        )
    assert round(sum(r["total_usd"] for r in rows) * 1e6) == totals["micro_usd"]
    record(ROOT / "scorecard.json", dict(totals=totals, models=rows))
    plot(rows, cases, decisions["labels"])


def plot(rows, cases, labels):
    navy, gray, green, red = "#122F46", "#51687A", "#007F71", "#BE522F"
    fig, ax = plt.subplots(figsize=(12, 5.25))
    fig.subplots_adjust(left=0.018, right=0.982, top=0.98, bottom=0.02)
    ax.set(xlim=(0, 12), ylim=(0, 5.25))
    ax.axis("off")

    def label(x, y, s, size=11, color=navy, bold=False, align="left"):
        ax.text(
            x,
            y,
            s,
            ha=align,
            va="center",
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
        )

    label(0.1, 4.93, "Can Claude find and repair an instrument error?", 20, bold=True)
    label(
        0.1,
        4.48,
        "Live Valency MCP   /   high effort   /   up to 100 acquisitions and 40 rounds per investigator",
        11,
        gray,
    )
    for x, s in [
        (0.1, "Investigator"),
        (2, "Supported"),
        (3.65, "Rejected"),
        (5.07, "Domains"),
        (6.48, "Acquisitions"),
        (8.24, "Patches passed"),
        (10.49, "Total cost"),
    ]:
        label(x, 3.91, s, 10, gray, True)
    xmax = max(r["total_usd"] for r in rows)
    for i, r in enumerate(rows):
        y = 3.36 - i * 0.8
        ax.axhline(y + 0.36, color="#D6E2E9", lw=0.8)
        label(0.1, y, DISPLAY[i], 12, bold=True)
        for x, n, color in [
            (2, len(r["confirmed"]), green),
            (3.65, r["rejected"], red),
        ]:
            label(x, y, str(n), 14, color, True)
            ax.add_patch(Rectangle((x + 0.28, y - 0.08), n * 0.27, 0.16, color=color))
        label(5.07, y, f"{len(r['domains'])} / 6", 12)
        label(6.48, y, str(r["acquisitions"]), 12)
        for j, key in enumerate(cases):
            c = green if r["repairs"][key] == "pass" else gray
            label(8.24 + 0.42 * j, y, labels[key] if c == green else "–", 11, c, True)
        label(10.49, y, f"${r['total_usd']:.2f}", 12, bold=True)
        ax.add_patch(
            Rectangle(
                (10.49, y - 0.24), 1.25 * r["total_usd"] / xmax, 0.06, color="#527FB4"
            )
        )
    ax.axhline(1.34, color="#D6E2E9", lw=0.8)
    label(0.1, 1.04, "Repair trials", 10, navy, True)
    label(
        1.55,
        1.04,
        "Green IDs passed all checks. Dashes indicate no verified patch, including refusals and interrupted trials.",
        10,
        gray,
    )
    label(0.1, 0.66, "Accounting", 10, navy, True)
    label(
        1.55,
        0.66,
        "Acquisitions cover discovery. Cost includes discovery, independent review and the common repair tasks.",
        10,
        gray,
    )
    label(
        0.1,
        0.24,
        "One investigation per model. The same issue can be discovered by multiple models.",
        10,
        gray,
    )
    fig.savefig(ROOT / "comparison.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    score()
