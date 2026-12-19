"""An HTML page of the 60 unlabelled recordings: the five frames, each model's answer, and the majority vote.

    uv run python -m scripts.submission_page        writes reports/submission.html

Rows are ordered by how much the five models agree, the most contested first.
"""
import base64
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from origin.data import RESULTS, ROOT, challenge  # noqa: E402
from origin.model import Ensemble, vote  # noqa: E402

COLOUR = {"sample": "#3d95f5", "instrument": "#ff8038", "beam": "#00a987"}
WORD = {"sample": "real sample", "instrument": "instrument", "beam": "beam damage"}


def strip(frames) -> str:
    """The five frames side by side, as an inline PNG."""
    lo, hi = np.percentile(frames, [1, 99])
    fig, axes = plt.subplots(1, len(frames), figsize=(len(frames) * 0.9, 0.95), dpi=90)
    for k, (ax, f) in enumerate(zip(axes, frames)):
        ax.imshow(f, cmap="gray", vmin=lo, vmax=hi)
        ax.set_title(str(k + 1), fontsize=7, pad=1)
        ax.axis("off")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode()


def chip(origin: str, sure: bool = True) -> str:
    style = f"background:{COLOUR[origin]};color:white" if sure else f"border:2px solid {COLOUR[origin]};color:#222"
    return f'<span class="chip" style="{style}">{WORD[origin]}</span>'


def main():
    models = Ensemble.load(ROOT / "config" / "cv")
    data = challenge()
    hidden = data.subset(lambda c: c not in data.labels)
    rows = []
    for e in hidden.evidence:
        case = hidden.cases[e["case"]]
        answers = [m.decide(e, case) for m in models.models]
        final = vote(answers)
        agree = sum(a["origin"] == final["origin"] for a in answers)
        rows.append((agree, e["case"], case, answers, final))
    rows.sort(key=lambda r: (r[0], r[1]))
    counts = {o: sum(r[4]["origin"] == o for r in rows) for o in WORD}
    body = []
    for agree, name, case, answers, final in rows:
        cells = "".join(f"<td>{chip(a['origin'], a['sure'] == 'sure')}<div class='why'>{a['decided_by'] or '–'}"
                        f"</div></td>" for a in answers)
        start = f"frame {int(final['onset']) + 1}" if str(final["onset"]).strip() not in ("", "nan") else ""
        body.append(
            f"<tr><td><b>{name}</b><div class='why'>{case['specimen']}, {case['kV']} kV, "
            f"{float(case['dose_e_per_A2_per_s']) * float(case['frame_interval_s']) * 5:.3g} e/Å² in total</div></td>"
            f"<td><img src='data:image/png;base64,{strip(hidden.frames(name)['frames'])}'></td>{cells}"
            f"<td class='vote'>{chip(final['origin'], final['sure'] == 'sure')}"
            f"<div class='why'>{agree} of 5 agree · {final['sure']}</div>"
            f"<div class='why'>{final['kind']} {start}</div></td></tr>"
        )
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Our answers for the 60 unlabelled recordings</title>
<style>
body{{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:24px;color:#222}}
table{{border-collapse:collapse;font-size:13px}}
td,th{{border-bottom:1px solid #e5e5e5;padding:6px 8px;vertical-align:middle}}
th{{background:#f5f5f5;position:sticky;top:0}}
.chip{{display:inline-block;border-radius:10px;padding:2px 8px;font-size:12px;white-space:nowrap}}
.why{{color:#777;font-size:11px;margin-top:2px}} .vote{{background:#fafafa}} img{{height:72px}}
</style></head><body>
<h1>Our answers for the 60 unlabelled recordings</h1>
<p>Each of the 5 cross-validated models answers; the submitted answer is the majority vote
(<code>reports/predictions.csv</code>). Filled = sure, outlined = not sure. The vote is sure when the models
that chose it score at least 3.5 of 5, counting a sure model as 1 and a not-sure model as ½.
Under each model's answer: the rule that decided (empty = no rule fired: real sample). Rows: most contested first.</p>
<p><b>Submitted:</b> {chip('sample')} {counts['sample']} &nbsp; {chip('instrument')} {counts['instrument']} &nbsp;
{chip('beam')} {counts['beam']} &nbsp;·&nbsp; unanimous in {sum(r[0] == 5 for r in rows)} of {len(rows)}</p>
<table><tr><th>recording</th><th>frames 1–5 (stage move not undone)</th>
{''.join(f'<th>model {k + 1}</th>' for k in range(len(models.models)))}<th>majority vote</th></tr>
{''.join(body)}</table></body></html>"""
    out = RESULTS / "submission.html"
    out.write_text(html)
    print("written", out, f"{out.stat().st_size // 1024} kB")


if __name__ == "__main__":
    main()
